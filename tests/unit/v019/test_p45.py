"""P4.5 policy, ownership and ledger regressions. All SSH readings are simulated."""
from collections import Counter
import subprocess
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from benchmarks.experiments.v018.p1 import read, sha
from benchmarks.experiments.v019 import p44, p44_audit, p45, p45_devices
from operator_agent.app import hitl_tools as ht, tool_calls
from operator_agent.core.run_contract import digest
from operator_agent.execute import gpu_lease, shared_gpu as gpu, search_policy
from operator_agent.execute.remote_executor import SSHExecutor
from tests.unit.test_host_task_budget import model_receipt, rewrite_budget_state
from tests.unit.v019.test_search import GPU, K, SEED, open_task, register, simulate  # noqa: F401

CARD = gpu.Card(3, GPU)
OTHER = gpu.Card(1, GPU.replace('12345678-', '22345678-'))
IDLE = (CARD, 12288, 5)
BUSY = (CARD, 90000, 6)
LOW = (CARD, 8191, 0)
PEER = (OTHER, 40000, 0)


@pytest.fixture
def clock(monkeypatch):
    elapsed = []
    monkeypatch.setattr(gpu, 'monotonic', lambda: sum(elapsed))
    monkeypatch.setattr(gpu, 'time', SimpleNamespace(sleep=elapsed.append, time=gpu.time.time))
    return elapsed


@pytest.fixture
def pin(tmp_path, monkeypatch, clock, simulate):
    for k, v in CARD.environment().items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv(gpu_lease.MACHINE_DIR_ENV, str(tmp_path/'leases'))
    scan = Mock(return_value={3:IDLE, 1:PEER})
    monkeypatch.setattr(gpu, 'scan', scan)
    return scan


def test_frozen_replay():
    summary = read(p45.TARGET)
    assert summary['history'] == digest(read(p44_audit.TARGET))
    plan = read(p44.TARGET)
    assert search_policy.VERSION == plan['policy_version'] == 3
    # P4.10 changed the launch-failure branch after P4.5. Verify both hashes.
    from benchmarks.experiments.v019 import p410
    delta = read(p410.TARGET)
    for path, value in plan['treatment'].items():
        assert delta['old'].get(path,value)==value
        assert sha(p410.current_path(path))==delta['new'].get(path,value)
    assert summary['actual'] == dict(A=dict(V=1, E=1, G=1, calls=69, tokens=5197701),
                                     B=dict(V=4, E=4, G=2, calls=67, tokens=4325675))
    assert summary['sessions'] == dict(clean_timing=32, runner_not_started=3, timing_contaminated=4)
    assert summary['startup'] == dict(runner_not_started=3, cuda_oom=1)
    rows = summary['reservations']
    assert summary['refusal_windows'] == 3 and len(rows) == 43
    assert Counter(r['event'] for r in rows) == Counter(summary['sessions'])+Counter(summary['startup'])
    assert sum(r['purpose']=='final' for r in rows) == 5 and min(r['slack_s'] for r in rows) > 60
    assert [r['event'] for r in rows if r.get('missing_in_short_reply')] == ['cuda_oom']
    assert summary['observations'] == dict(pressure=5,quiet=2,unobserved=36)
    assert summary['selection'][0]['eligible'] == []
    assert [x['eligible'][0] for x in summary['selection'][2:]] == [5,5,3,3,3]


def test_no_lookahead_or_stale_period():
    logs = [[[t,3,20000,0] for t in (10,15,20)] + [[25,3,1,100]]]
    assert p45.prior_pressure(logs,3,25.8,8192) == 'quiet'
    assert p45.prior_pressure(logs,3,26,8192) == 'pressure'
    assert p45.prior_pressure(logs,3,33,8192) == 'unobserved'
    assert p45.prior_pressure(logs,3,20,8192) == 'unobserved'
    assert p45.prior_pressure(logs,4,26,8192) == 'unobserved'


@pytest.mark.parametrize('bad', [None, BUSY, LOW, (CARD,12287,0), (gpu.Card(3, OTHER.uuid),20000,0)])
def test_select_requires_continuity_and_stable_identity(bad):
    windows = [{3:IDLE,1:PEER} for _ in range(6)]
    assert gpu.rank(windows,12288)==[OTHER,CARD]
    assert gpu.rank(windows[:-1],12288)==[]
    assert gpu.rank(windows,12288,[1])==[CARD]
    windows[2] = {1:PEER} if bad is None else {1:PEER,3:bad}
    assert gpu.rank(windows,12288)==[OTHER]


def test_pair_pin_survives_change_in_load_and_excludes_leases(tmp_path, pin, clock):
    folder = tmp_path/'rmsnorm'
    key = gpu_lease.machine_key(host='other-alias', gpu_uuid=OTHER.uuid)
    gpu_lease.acquire_machine(key, owner='other', tool='profile')
    assert p45_devices.bind_pair(folder)==3 and sum(clock)==25
    gpu_lease.release_machine(key,'other')
    pin.return_value = {3:BUSY,1:PEER}
    assert p45_devices.bind_pair(folder)==3 and pin.call_count==6
    with pytest.raises(ValueError):
        p45_devices.bind_pair(folder, exclude=[3])
    assert read(folder/'pin.json') == dict(index=3,gpu=GPU)


def test_pair_busy_bounded(tmp_path, pin, clock):
    pin.return_value = {3:BUSY}
    with pytest.raises(gpu.Unavailable, match='gpu_no_window'):
        gpu.select_pair(SSHExecutor(host='fixture'), 'attention', timeout=31)
    assert sum(clock)==30 and pin.call_count==7


@pytest.mark.parametrize('line', ['', '0', '0, 9000, NaN', '1, -1, 0', '1, 300, 101',
                                  '1, 1, 0, no-id, H20'])
def test_probe_fails_closed(monkeypatch, line):
    run = Mock(return_value=SimpleNamespace(stdout=line+', '+GPU+', NVIDIA H20'))
    monkeypatch.setattr(subprocess,'run',run)
    with pytest.raises(gpu.Unavailable, match='gpu_probe_invalid'):
        gpu.scan(SSHExecutor(host='fixture'), 1)
    assert run.call_args.kwargs['check'] is True and run.call_args.kwargs['timeout']==1


def test_probe_transport_and_conflicting_results(monkeypatch):
    line = f'3, 12288, 5, {GPU}, NVIDIA H20'
    run = Mock(side_effect=[SimpleNamespace(stdout=line),SimpleNamespace(stdout=line+'\n'+line),
                            subprocess.TimeoutExpired([],1),subprocess.CalledProcessError(255,[])])
    monkeypatch.setattr(subprocess,'run',run)
    ssh = SSHExecutor(host='fixture')
    assert gpu.scan(ssh, 2) == {3:IDLE}
    for reason in ('gpu_probe_invalid','gpu_probe_timeout','gpu_probe_error'):
        with pytest.raises(gpu.Unavailable, match=reason):
            gpu.scan(ssh,2)


def test_wait_only_before_reservation_same_device(tmp_path, pin, clock, simulate):
    budget = open_task(tmp_path)
    series = iter([IDLE,BUSY,IDLE,LOW,IDLE,IDLE,IDLE])
    def sample(ssh, timeout):
        assert not gpu_lease.machine_status() and not (tmp_path/'gpu-lease.json').exists()
        assert budget.snapshot()['reserved']==0 and ssh.host=='fixture' and timeout<=5
        return {3:next(series),1:PEER}
    pin.side_effect = sample
    assert simulate(SEED)['reserved']==1
    assert sum(clock)==12 and pin.call_count==7


@pytest.mark.parametrize('row,reason', [(BUSY,'gpu_busy'),(LOW,'gpu_memory_low'),
    (None,'gpu_missing'), ((gpu.Card(3,OTHER.uuid),20000,0),'gpu_identity_mismatch')])
def test_reject_before_credit(tmp_path, pin, simulate, clock, row, reason):
    budget = open_task(tmp_path)
    pin.return_value = {1:PEER, **({3:row} if row else {})}
    with pytest.raises(ht.ToolError,match=reason) as exc:
        simulate(SEED)
    assert exc.value.extra['verification_reserved'] is False
    assert sum(clock)<60 and budget.snapshot()['reserved']==0 and not gpu_lease.machine_status()
    assert not list(tmp_path.glob('verify-*'))


def test_calls_exhausted_while_waiting_protects_final(tmp_path, pin, simulate):
    budget = open_task(tmp_path, max_model_calls=4, max_output_tokens_per_call=100)
    simulate(SEED)
    exp = register(tmp_path)
    def sample(*args):
        pin.side_effect = None
        model_receipt(tmp_path, budget)
        return {3:IDLE}
    pin.side_effect = sample
    with pytest.raises(ht.ToolError, match='gpu_dispatch_closed'):
        simulate(K,exp=exp)
    assert budget.snapshot()['reserved']==1 and budget.snapshot()['final_recommended']
    assert simulate(final=True)['search']['result']=='confirmed'


def test_protect_final_even_during_quiet_window(tmp_path, pin, simulate, clock):
    budget = open_task(tmp_path, wall_clock_s=2000)
    simulate(SEED)
    exp = register(tmp_path)
    rewrite_budget_state(tmp_path,lambda state: state.update(max_elapsed_s=917.))
    with pytest.raises(ht.ToolError, match='gpu_wait_budget'):
        simulate(K,exp=exp)
    assert sum(clock)==6 and budget.snapshot()['reserved']==1
    rewrite_budget_state(tmp_path,lambda state: state.update(max_elapsed_s=1000.))
    pin.return_value = {3:BUSY}
    with pytest.raises(ht.ToolError, match='gpu_busy'):
        simulate(final=True)
    assert budget.snapshot()['remaining_final']==1
    pin.return_value = {3:IDLE}
    assert simulate(final=True)['search']['result']=='confirmed'
    assert budget.snapshot()['remaining_final']==0


def test_unknown_and_candidate_resource_stay_separate():
    result = dict(verdicts=[dict(level='L1',passed=False,metrics={},
                                   message='OutOfMemoryError: CUDA out of memory')])
    assert gpu.diagnostic(result,'not_started')=='runner_not_started'
    assert gpu.diagnostic(result,'unknown')=='execution_unknown'
    assert gpu.diagnostic(result,'quiescent') is None
    cases = [dict(verdict='passed') for _ in range(16)]
    result['verdicts'] = [dict(level='L2',passed=False,metrics=dict(correctness=dict(cases=cases)))]
    cases.append(dict(verdict='failed',reason='OutOfResources: shared memory'))
    assert gpu.diagnostic(result,'quiescent') is None
    cases[-1]['reason']='远程执行失败: Remote verification error: OutOfMemoryError: CUDA out of memory.'
    assert gpu.diagnostic(result,'quiescent')=='cuda_oom'
    assert gpu.diagnostic(result,'unknown')=='execution_unknown'
    assert gpu.measurement_fault([dict(level='L3', metrics=dict(benchmark_contaminated=True))])=='timing_contaminated'


@pytest.mark.parametrize('change', ['missing','wrong','launch'])
def test_worker_ownership_and_credit(tmp_path, monkeypatch, change):
    """Supervise a real worker. PATH contains only our fake SSH and no GPU tools."""
    budget = open_task(tmp_path)
    for k,v in CARD.environment().items():
        monkeypatch.setenv(k,v)
    monkeypatch.setenv(gpu_lease.MACHINE_DIR_ENV,str(tmp_path/'leases'))
    binary = tmp_path/'bin'
    binary.mkdir()
    fake = binary/'ssh'
    fake.write_text(f"""#!/bin/sh
case "$*" in
  *"echo ok"*) echo ok ;;
  *"nvidia-smi"*)
    if [ -e '{tmp_path}/gpu-lease.json' ]; then
      echo '3, 25000, 80, {GPU}, NVIDIA H20'
    else
      echo '3, 25000, 0, {GPU}, NVIDIA H20'
    fi ;;
  *) exit 97 ;;
esac
""")
    fake.chmod(0o700)
    monkeypatch.setenv('PATH',str(binary))
    if change=='missing':
        monkeypatch.delenv('OPERATOR_AGENT_REQUIRED_GPU')
    elif change=='wrong':
        monkeypatch.setenv('OPERATOR_AGENT_REQUIRED_GPU_UUID', OTHER.uuid)
    body = tool_calls.run_tool_call('operator_verify',dict(run_dir=str(tmp_path),code=SEED,
        stop_after='L3',backend='ssh',host='fixture.invalid',timeout=480,persistent=True))
    charged = change=='launch'
    assert body['error']==('gpu_busy' if charged else 'gpu_identity_mismatch'), body
    assert body['verification_reserved'] is charged
    assert body['device_event']['stage']==('launch' if charged else 'admission')
    assert budget.snapshot()['reserved']==int(charged) and not gpu_lease.machine_status()
    if charged:
        assert body['device_event']['execution']=='not_started'
        assert budget.snapshot()['records'][0]['status']=='failed'
        assert budget.snapshot()['records'][0]['launch_refusal']=='gpu_busy'
        assert body['host_task']['search']['result']=='device_unavailable'


def test_scope_and_time_window(tmp_path, pin, monkeypatch):
    state = open_task(tmp_path).snapshot()
    assert gpu.enabled(state,'ssh') and not gpu.enabled(state,'mock')
    assert not gpu.enabled(dict(state, limits=dict(wall_clock_s=600)), 'ssh')
    assert not gpu.enabled(dict(state, stop_after='L2'), 'ssh')
    monkeypatch.setattr(gpu.time, 'time', lambda: state['noise_band']['created_epoch']+6600)
    assert gpu.remaining(state, True)==480 and gpu.remaining(state, False)==0
    monkeypatch.setenv('OPERATOR_AGENT_REQUIRED_GPU_NAME','NVIDIA A100')
    assert not gpu.enabled(state,'ssh')


def test_changed_host_cannot_redirect_exploration(tmp_path,pin,simulate):
    budget = open_task(tmp_path)
    simulate(SEED)
    pin.reset_mock()
    with pytest.raises(ht.ToolError,match='gpu_identity_mismatch'):
        ht.verify(tmp_path,K,backend='ssh',host='other.invalid',experiment_id=register(tmp_path))
    pin.assert_not_called()
    assert budget.snapshot()['reserved']==1


def test_no_poll_when_dispatch_is_already_blocked(tmp_path,pin):
    budget = open_task(tmp_path)
    with pytest.raises(ht.ToolError,match='search_verify'):
        ht.verify(tmp_path,SEED,backend='ssh',host='fixture',timeout=481)
    gpu_lease.acquire_machine('fixture|*',owner='other',tool='profile')
    with pytest.raises(ht.ToolError,match='host_gpu_busy'):
        ht.verify(tmp_path,SEED,backend='ssh',host='fixture')
    pin.assert_not_called()
    assert budget.snapshot()['reserved']==0


def test_tool_deadline_also_bounds_wait(tmp_path,pin,clock):
    budget = open_task(tmp_path)
    with pytest.raises(gpu.Unavailable,match='gpu_wait_budget'):
        gpu.admit(budget,budget.snapshot(),'matmul',dict(host='fixture'),False,dict(deadline=123))
    assert sum(clock)<=3 and budget.snapshot()['reserved']==0


def test_confirmation_pins_without_second_selection(pin):
    ssh = SSHExecutor(host='fixture')
    ssh.confirm_shared_gpu(CARD,12288)
    assert ssh.selected_gpu_uuid==GPU and ssh._pinned_gpu()==3
    pin.assert_called_once()
    with pytest.raises(gpu.Unavailable,match='gpu_identity_mismatch'):
        ssh.confirm_shared_gpu(OTHER,8192)
