"""Admission for prepared, device-pinned H20 comparisons. Never dispatch a kernel here."""
from __future__ import annotations

from dataclasses import dataclass
import os
import subprocess
import time

from .. import gpu_lease
from . import FINAL_SECONDS, REPORT_SECONDS, VERIFY_SECONDS
from ..task_clock import monotonic

H20 = 'NVIDIA H20'
PAIR_SAMPLES = 6
VERIFY_SAMPLES = 3
WAIT_SECONDS = 60
QUERY = ('nvidia-smi --query-gpu=index,memory.free,utilization.gpu,uuid,name '
         '--format=csv,noheader,nounits')


class Unavailable(RuntimeError):
    def __init__(self, reason, **facts):
        super().__init__(reason)
        self.reason = reason
        self.facts = facts


@dataclass(frozen=True)
class Card:
    index: int
    uuid: str
    name: str = H20

    def environment(self):
        return dict(OPERATOR_AGENT_REQUIRED_GPU=str(self.index),
                    OPERATOR_AGENT_REQUIRED_GPU_UUID=self.uuid,
                    OPERATOR_AGENT_REQUIRED_GPU_NAME=self.name)


def minimum_mib(operator):
    return (12 if operator == 'rmsnorm' else 8) * 1024


def enabled(snapshot, backend):
    # Do not impose P4's 480+600 s reserve on short, unrelated host tasks.
    return (backend == 'ssh' and snapshot.get('stop_after') == 'L3'
            and snapshot.get('seed') is not None
            and snapshot['limits']['wall_clock_s'] >= VERIFY_SECONDS + FINAL_SECONDS
            and os.environ.get('OPERATOR_AGENT_REQUIRED_GPU_NAME', '').strip() == H20
            and snapshot.get('noise_band', {}).get('created_epoch') is not None)


def pinned(snapshot):
    band = snapshot['noise_band']
    index, uuid = band['gpu_index'], band['gpu_uuid']
    if type(index) is not int or index < 0 or not gpu_lease.full_uuid(uuid):
        raise Unavailable('gpu_pin_invalid')
    card = Card(index, uuid)
    if any(os.environ.get(key, '').strip() != value for key, value in card.environment().items()):
        raise Unavailable('gpu_identity_mismatch')
    return card


def scan(ssh, timeout):
    """Require a successful process exit even if SSH produced partial stdout."""
    try:
        raw = subprocess.run(ssh._build_ssh_base() + [QUERY], capture_output=True, text=True,
                             timeout=timeout, check=True).stdout
    except subprocess.TimeoutExpired as exc:
        raise Unavailable('gpu_probe_timeout') from exc
    except (OSError, subprocess.CalledProcessError, UnicodeError) as exc:
        raise Unavailable('gpu_probe_error') from exc
    result, seen = {}, set()
    for line in raw.splitlines():
        fields = [field.strip() for field in line.split(',')]
        if len(fields) != 5 or not all(v.isdecimal() and len(v) <= 9 for v in fields[:3]):
            raise Unavailable('gpu_probe_invalid')
        index, free, util = map(int, fields[:3])
        uuid, name = fields[3:]
        key = gpu_lease.full_uuid(uuid)
        if index in result or not key or key in seen or not name or util > 100:
            raise Unavailable('gpu_probe_invalid')
        result[index] = (Card(index, uuid, name), free, util)
        seen.add(key)
    if not result:
        raise Unavailable('gpu_probe_invalid')
    return result


def pressure(free, util, floor):
    if type(free) is not int or type(util) is not int or free < 0 or not 0 <= util <= 100:
        return 'gpu_probe_invalid'
    if free < floor:
        return 'gpu_memory_low'
    if util > 5:
        return 'gpu_busy'
    return None


def rank(samples, floor, exclude=()):
    """Rank complete recent windows. Identity, minimum memory and peak load all matter."""
    if len(samples) != PAIR_SAMPLES:
        return []
    eligible = []
    for index in samples[-1]:
        if index in exclude or any(index not in s for s in samples):
            continue
        rows = [s[index] for s in samples]
        card = rows[-1][0]
        if (card.index != index or card.name != H20
                or any(c != card or pressure(f, u, floor) for c, f, u in rows)):
            continue
        eligible.append((-min(f for _, f, _ in rows), max(u for _, _, u in rows),
                         sum(u for _, _, u in rows), index, card))
    return [row[-1] for row in sorted(eligible)]


def select_pair(ssh, operator, *, exclude=(), timeout=120):
    """Called once before both arms. Pass the same Card.environment() to both."""
    deadline = monotonic() + min(timeout, 120)
    window = []
    while (left := deadline - monotonic()) > 0:
        window = (window + [scan(ssh, min(5, left))])[-PAIR_SAMPLES:]
        for card in rank(window, minimum_mib(operator), exclude):
            key = gpu_lease.machine_key(host=ssh.host, gpu_uuid=card.uuid)
            if not gpu_lease.machine_status(key) and monotonic() < deadline:
                return card, [(s[card.index][1], s[card.index][2]) for s in window]
        if deadline - monotonic() <= 5:
            break
        time.sleep(5)
    raise Unavailable('gpu_no_window')


def remaining(snapshot, final):
    """Preserve both the verification allowance and the subsequent final/report."""
    from ..host_task_budget import WINDOW_SPAN_S
    seconds = min(snapshot['remaining_s'],
                  snapshot['noise_band']['created_epoch'] + WINDOW_SPAN_S - time.time())
    if snapshot.get('search'):
        seconds = min(seconds, snapshot['search']['seconds_left'])
    return seconds - (REPORT_SECONDS if final else FINAL_SECONDS)


def check(ssh, card, floor, timeout):
    row = scan(ssh, timeout).get(card.index)
    if row is None:
        raise Unavailable('gpu_missing')
    actual, free, util = row
    if actual != card:
        raise Unavailable('gpu_identity_mismatch')
    return pressure(free, util, floor), free, util


def wait(ssh, card, floor, allowance):
    """Wait only on transient pressure. No lease, worker session or ledger lock held."""
    start = monotonic()
    deadline = start + min(allowance, WAIT_SECONDS)
    consecutive = attempts = 0
    reason = None
    facts = {}
    while (left := deadline - monotonic()) > 0:
        attempts += 1
        issue, free, util = check(ssh, card, floor, min(5, left))
        consecutive = 0 if issue else consecutive + 1
        reason = issue or reason
        facts = dict(samples=attempts, free_mib=free, util_pct=util, minimum_mib=floor,
                     elapsed_s=round(monotonic() - start, 3))
        if monotonic() >= deadline:
            break
        if consecutive == VERIFY_SAMPLES:
            return facts
        if deadline - monotonic() <= 2:
            break
        time.sleep(2)
    raise Unavailable(reason or 'gpu_wait_budget', **facts)


def diagnostic(result, execution):
    """Supplement the verdict with transport evidence. Never infer a refund or a gain."""
    if execution == 'unknown' or result.get('cache_hit'):
        return 'execution_unknown'
    if execution == 'not_started':
        return 'runner_not_started'
    if execution != 'quiescent':
        return 'execution_unknown'
    return measurement_fault(result.get('verdicts', []))


def measurement_fault(verdicts):
    # Use the full suite before the tool response truncates it to ten cases.
    for verdict in verdicts:
        metrics = verdict.get('metrics') or {}
        if verdict.get('level') == 'L3' and metrics.get('benchmark_contaminated') is True:
            return 'timing_contaminated'
        if verdict.get('level') == 'L2' and verdict.get('passed') is False:
            cases = (metrics.get('correctness') or {}).get('cases', [])
            if any(c.get('verdict') == 'failed' and str(c.get('reason')).startswith(
                    '远程执行失败: Remote verification error: OutOfMemoryError: CUDA out of memory')
                    for c in cases):
                return 'cuda_oom'
    return None


def admit(budget, snapshot, operator, options, final, owner):
    """Optimistic check, then wait outside locks. reserve() remains authoritative."""
    from ..remote_executor import SSHExecutor

    def validate(state):
        if state.get('stop_reason') == 'remote_cleanup_unknown':
            raise Unavailable('remote_cleanup_unknown')
        if state['unfinished'] or state['final_verification'] is not None:
            raise Unavailable('gpu_dispatch_closed')
        if not state['can_reserve_final' if final else 'can_reserve_exploration']:
            raise Unavailable('gpu_dispatch_closed')
        return pinned(state)

    card = validate(snapshot)
    if snapshot.get('search') and options.get('timeout', 300) > VERIFY_SECONDS:
        from ..host_task_budget import HostTaskBudgetError
        raise HostTaskBudgetError('search_verify', 'SSH timeout must be <= 480.')
    host = options.get('host')
    if not host:
        raise Unavailable('host_required')
    key = gpu_lease.machine_key(host=host, gpu_uuid=card.uuid)
    if any(r.get('gpu_lease_key') != key for r in snapshot['records']):
        raise Unavailable('gpu_identity_mismatch')
    if gpu_lease.machine_status(key):
        raise Unavailable('host_gpu_busy')
    ssh = SSHExecutor(**{k: options.get(k) for k in ('host', 'port', 'user', 'key_path')})
    allowance = min(remaining(snapshot, final) - VERIFY_SECONDS, options.get('timeout', 300))
    if owner:
        allowance = min(allowance, owner['deadline'] - monotonic() - REPORT_SECONDS)
    floor = minimum_mib(operator)
    facts = wait(ssh, card, floor, allowance)
    current = budget.snapshot(readonly=True)
    if (current['reserved'] != snapshot['reserved'] or validate(current) != card
            or remaining(current, final) < VERIFY_SECONDS
            or (owner and owner['deadline'] - monotonic() <= REPORT_SECONDS)):
        raise Unavailable('gpu_admission_changed', **facts)
    return card, facts
