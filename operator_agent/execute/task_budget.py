"""Finite production task policy and read-only audit snapshots.

Limits concern local worker lifetime, model dispatches and verification-case
reservations. They are not a provider invoice or a GPU-time measurement.
"""
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import time
from ..execute.task_clock import monotonic


@dataclass(frozen=True)
class TaskBudgetConfig:
    wall_clock_s: float = 1800.0
    max_llm_calls: int = 24
    oracle_total: int = 20

    def __post_init__(self):
        if (type(self.wall_clock_s) not in (int, float)
                or not math.isfinite(self.wall_clock_s) or self.wall_clock_s <= 0):
            raise ValueError('wall_clock_s must be finite and positive')
        for name in ('max_llm_calls', 'oracle_total'):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(name + ' must be a positive integer')

    def as_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, value=None):
        if value is None:
            return cls()
        if type(value) is not dict or set(value) - set(cls.__dataclass_fields__):
            raise ValueError('invalid task_budget fields')
        return cls(**value)

    def llm_limits(self, call_seconds=120.):
        from ..execute.llm_budget import LLMCallLimits
        return LLMCallLimits(max_calls=self.max_llm_calls, max_output_tokens=40960,
            total_output_token_reservations=self.max_llm_calls * 40960,
            max_request_bytes=1048576, max_response_bytes=1048576,
            call_seconds=call_seconds, campaign_seconds=self.wall_clock_s,
            allowed_callers=('Designer', 'Coder', 'Fixer', 'Search', 'Planner',
                             'Fixer.Reflexion', 'CoderPipeline.Coder',
                             'CoderPipeline.Repair'))


def _read(path):
    try:
        value = json.loads(Path(path).read_text())
        return value if isinstance(value, dict) else None
    except (OSError, ValueError):
        return None


def _same_reservation(indexed, record):
    """索引里的一笔与盘上的一笔是不是**同一次预约**。

    只比预留时写下的、之后不再变的那两格（调用号 + 请求摘要）。结局（status /
    completed_at / usage）在 worker 写完记录、还没刷新索引之间本就会落后一格 ——
    把它算进身份会让「worker 死在两次写之间」被读成账本被改。
    老产物没有 `request_sha256`：退回整行相等，宁可判 unknown 也不猜。
    """
    if not isinstance(indexed, dict) or not isinstance(record, dict):
        return False
    if indexed.get('call') != record.get('call'):
        return False
    left, right = indexed.get('request_sha256'), record.get('request_sha256')
    if left is not None or right is not None:
        return left == right
    return indexed == record


def snapshot(run, config, started_monotonic, *, verification=None, now=None):
    """Report durable reservations, including failures and unfinished calls."""
    run = Path(run)
    elapsed = max(0., (monotonic() if now is None else now) - started_monotonic)
    journal = run / 'model-journal'
    files = sorted(journal.glob('call-*.json'))
    records = [_read(path) for path in files]
    refusal = _read(journal / 'refusal.json') or {}
    summary = _read(journal / 'summary.json') or {}
    limits, identity = _read(journal/'limits.json'), _read(journal/'identity.json')
    # 记录（`call-00N.json`）是**可证的**：编号连续、每格原子写、自带请求摘要。
    # `summary.json` 是派生索引，worker 每变一次就整份重写 —— 两次写之间没有跨文件原子性。
    base_ok = (summary.get('policy') == 'production_task' and not summary.get('aborted')
        and limits is not None and identity is not None
        and summary.get('limits') == limits and summary.get('identity') == identity
        and all(record is not None for record in records)
        and [record.get('call') for record in records] == list(range(1, len(records)+1)))
    attempts = summary.get('attempts')
    counted = summary.get('reserved_calls')
    counted = counted if type(counted) is int else None
    # 「索引落后」与「记录缺了」方向相反，处置也必须相反：
    #   · 索引**落后** = worker 死在 `finish()` 的「写记录 → 刷新索引」两次写之间。两种形状：
    #     索引**少一笔**（记录多了），或索引里那一笔还停在 `reserved` 而记录已写成
    #     failed/timeout（2026-12-06 实测的就是后者）。记录只增、编号单调、每格原子写，
    #     所以这条路径**只能让计数不变或变大** ⇒ 信任记录是安全的。
    #   · 索引**领先**（`attempts` 比 records 长）或身份对不上 = 有记录被删/被换 ⇒ 不许算账。
    #     这是**防退款**的唯一判据：删掉 `call-002.json` 之后编号仍然连续，只有索引记得它。
    #   · 判「同一笔」只认 `_same_reservation`（调用号 + 请求摘要）：结局字段可以落后。
    index = 'unknown'
    if (base_ok and isinstance(attempts, list) and counted is not None
            and counted == len(attempts) and len(attempts) <= len(records)
            and all(_same_reservation(indexed, record)
                    for indexed, record in zip(attempts, records))):
        index = 'equal' if attempts == records else 'behind'
    known = index in ('equal', 'behind')
    reserved = len(records) if known else None
    reason = (refusal.get('reason') or summary.get('stop_reason')) if known else None
    if verification is None:
        verification = _read(run / 'verification-budget.json')
    return dict(schema='operator-task-budget-v1', limits=config.as_dict(),
        wall_clock=dict(limit_s=config.wall_clock_s, elapsed_s=round(elapsed, 3),
            remaining_s=round(max(0., config.wall_clock_s-elapsed), 3),
            expired=elapsed >= config.wall_clock_s,
            scope='supervised_local_worker_lifetime'),
        model_calls=dict(limit=config.max_llm_calls, reserved=reserved,
            remaining=max(0, config.max_llm_calls-reserved) if known else None,
            failed=sum(record.get('status') not in ('reserved', 'answered')
                       for record in records) if known else None,
            in_flight=sum(record.get('status') == 'reserved' for record in records) if known else None,
            journal_state='known' if known else 'unknown_or_inconsistent',
            # 「索引落后」不是一项独立结论，是**可读的成因**：读者要知道这份账是
            # 「记录全、索引少一格」还是「两者一致」，否则下次还得从头查。
            journal_index=index,
            journal_aborted=summary.get('aborted'),
            exhausted_reason=reason, unit='pre_dispatch_reservations_no_refund'),
        verification=verification, provider_billing_cap=False,
        gpu_seconds=None, remote_cancellation_proven=False)


def stopped_reason(budget):
    if budget['wall_clock']['expired']:
        return 'budget_wall_clock'
    return {'llm_call_budget': 'budget_llm_calls',
            'llm_output_budget': 'budget_llm_output',
            'task_wall_clock': 'budget_wall_clock'}.get(
                budget['model_calls'].get('exhausted_reason'))
