"""P2 local dispatch tests. Only device execution is replaced with synthetic receipts."""
import hashlib
import json
import time

import pytest

from benchmarks.experiments.v018 import p4, sweep
from operator_agent.app import hitl_tools as ht, host_workflow as workflow
from operator_agent.decide.cuda_calibration import CHANNEL
from operator_agent.decide.noise_preflight import run_preflight
from operator_agent.execute import host_task_budget as hb
from tests.unit.test_host_task_budget import model_receipt, rewrite_budget_state

GPU = 'GPU-12345678-1234-1234-1234-123456789012'
DECL, SEED = p4.fixture('matmul')
TILE = sweep.variant(64, 128, 64, 3, 4)
K = sweep.variant(128, 128, 32, 3, 4)
STAGES = sweep.variant(128, 128, 64, 4, 4)
WARPS = sweep.variant(128, 128, 64, 3, 8)
IMPROVE = dict(mode='improve_seed')


def preflight():
    return run_preflight(lambda: 1., reps=5, planned_effect_pct=5., channel=CHANNEL,
                         identity=dict(backend='ssh', source_hash=ht.code_hash(SEED),
                                       shape=DECL['shapes'][0], device=dict(index=3, uuid=GPU)))


def open_task(run, policy=IMPROVE, **limits):
    result = ht.prepare(DECL, run, host_budget=limits, seed_source=SEED,
                        preflight_receipt=preflight(), search_policy=policy)
    assert result['host_task']['stop_after'] == 'L3'
    return hb.HostTaskBudget(run, result['contract_hash'])


@pytest.fixture
def simulate(tmp_path, monkeypatch):
    """Exercise real selection, receipt checks, context, experiment and final source binding."""
    monkeypatch.delenv('OPERATOR_AGENT_REQUIRED_GPU_UUID', raising=False)
    facts = {}

    def device(run, code, **options):
        assert options['stop_after'] == 'L3'
        policy = json.loads((run/hb.POLICY).read_text())
        idx = len(list(run.glob('verify-*'))) + 1
        directory = run/f'verify-{idx}'
        directory.mkdir()
        failure = facts.get('failure')
        status = facts.get('validity', 'valid')
        binding = dict(source_hash=ht.code_hash(code), contract_hash=policy['contract_hash'])
        cases = [dict(case_id=name, verdict='passed') for name in policy['required_case_ids']]
        if failure:
            cases[-1]['verdict'] = 'failed'
        l2 = dict(correctness=dict(cases=cases, cases_total=len(cases),
                       verdict='failed' if failure else 'passed'), candidate_compile_failure=failure == 'compile')
        levels = dict(L1=True, L2=not failure)
        verdicts = [dict(level='L1', passed=True, metrics={}),
                    dict(level='L2', passed=not failure, metrics=l2)]
        if not failure:
            identity = dict(runtime=dict(gpu_uuid=facts.get('gpu', GPU), torch='torch',
                                triton='triton', cuda='cuda'), protocol='timing', channel=CHANNEL,
                            config=dict(l2_flush_bytes=1024, pair_repeat=2))
            metrics = dict(median_time_ms=facts['ms'], reference_identity_unknown=facts.get('no_ref', False), speedup_vs_baseline=facts.get('speedup', 1.5),
                           measurement_validity=status, measurement_can_persist=status == 'valid',
                           sm_clock_mhz_before=1980, sm_clock_mhz_after=1980, selected_gpu=3,
                           benchmark_contaminated=facts.get('dirty', False),
                           execution_timing=dict(started_at=time.time(), completed_at=time.time()),
                           timing_receipt=dict(calibration_identity=identity, identity_hash='id'))
            levels['L3'] = metrics['speedup_vs_baseline'] >= 1.2 and status == 'valid'
            verdicts.append(dict(level='L3', passed=levels['L3'], metrics=metrics))
        full = dict(ok=True, schema='operator-tool-evidence-v1', **binding, binding=binding, backend='ssh',
                    environment=dict(device='cuda'), created_at=time.time(), evidence_complete=True,
                    stop_after='L3', round=idx,
                    report=str(directory/'report.md'), source=str(directory/'candidate.py'),
                    evidence=str(directory/'result.json'), levels=levels, verdicts=verdicts,
                    passed=all(levels.values()), validity=status, cache_hit=facts.get('cache', False),
                    route=dict(kind='numeric' if failure else 'performance', route='fix' if failure else 'search'))
        if failure == 'resource':
            binding.update(pinned_target=dict(host='fixture',gpu=facts.get('gpu',GPU)),
                           environment=full['environment'])
            full['implementation_stable'] = True
            l2.update(input_fidelity_verified=True,correctness_primary_verdict='failed')
            for case in cases:
                case['verdict'] = 'not_run'
            verdicts[-1]['error_log'] = facts.get('error_log',
                'Remote verification error: OutOfResources: out of resource: shared memory, '
                'Required: 262144, Hardware limit: 131072.')
        if 'ptx' in facts:
            full['ptx_fingerprint'] = dict(sha256=facts['ptx']*64, target=dict(sm=90))
        (directory/'candidate.py').write_text(code)
        (directory/'report.md').write_text('Simulated evidence only')
        (directory/'result.json').write_text(json.dumps(full))
        members = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in directory.iterdir()}
        (directory/'complete.json').write_text(json.dumps(dict(schema='operator-tool-evidence-complete-v1',
            evidence_complete=True, binding=binding, files_sha256=members)))
        return full

    monkeypatch.setattr(ht, '_verify_candidate', device)

    def submit(code=None, ms=1., *, exp=None, final=False, **kwargs):
        facts.clear()
        facts.update(ms=ms, **kwargs)
        return ht.verify(tmp_path, code, verification_purpose='final' if final else 'explore',
                         backend='ssh', host='fixture', experiment_id=exp)['host_task']
    return submit


def register(run, parent=1):
    result = workflow.context(run, backend='ssh', phase='optimize', verification_round=parent,
        hypothesis='Occupancy is limited by the current tile', change_description='Change a single launch axis',
        expected_metric_change='Median should fall outside the noise band')
    opt = result['context']['optimization']
    assert opt['decision']['action'] == 'design_experiment'
    return opt['experiment']['id']


def test_rollback_redirect_and_final_only_from_best(tmp_path, simulate):
    budget = open_task(tmp_path, max_verifications=5)
    first = simulate(SEED)
    assert not first['final_recommended'] and first['search']['action'] == 'explore'
    assert first['best_candidate']['round'] == 1
    exp = register(tmp_path)
    regressed = simulate(TILE, 1.5, exp=exp)
    assert regressed['search']['action'] == 'redirect'
    assert regressed['search']['avoid_direction'] == 'output_tile'
    resumed = workflow.resume(tmp_path)
    assert resumed['next_context']['verification_round'] == resumed['selected_verification'] == 1
    with pytest.raises(ht.ToolError, match='search_parent'):
        register(tmp_path, 2)
    with pytest.raises(ht.ToolError, match='search_direction'):
        simulate(sweep.variant(64, 64, 64, 3, 4), exp=register(tmp_path))
    with pytest.raises(ht.ToolError, match='search_experiment'):
        simulate(K, exp=exp)
    assert budget.snapshot()['reserved'] == 2
    improved = simulate(K, .9, exp=register(tmp_path))
    assert improved['search']['reason'] == 'target_and_gain'
    assert improved['best_candidate']['round'] == 3
    assert not improved['formal_delivery']['gain']
    with pytest.raises(ht.ToolError, match='search_final'):
        ht.verify(tmp_path, SEED, backend='ssh', host='fixture',
                  verification_purpose='final', override_reason='use previous seed')
    assert workflow.resume(tmp_path)['next_action'] == 'final_verify'
    final = simulate(final=True, ms=.92)
    assert final['formal_delivery']['gain'] and final['search']['action'] == 'report'
    assert final['final_selection']['recommended_round'] == 3
    assert final['reserved'] == 4 and final['remaining_final'] == 0
    assert (tmp_path/'verify-4/candidate.py').read_text() == K


def test_coverage_rejects_duplicates_before_credit_and_ignores_early_target(tmp_path, simulate):
    budget = open_task(tmp_path, dict(mode='coverage', count=3))
    simulate(SEED)
    exp = register(tmp_path)
    for code in (SEED, '# another name\n'+SEED.replace('accumulator', 'total'),
                 sweep.variant(128, 128, 64, 3, 4), SEED.replace('grid', 'launch_grid')):
        with pytest.raises(ht.ToolError, match='search_duplicate'):
            simulate(code, exp=exp)
    with pytest.raises(ht.ToolError, match='search_configuration'):
        simulate(TILE.replace('M, 64)', 'M, 128)'), exp=exp)
    with pytest.raises(ht.ToolError, match='search_change'):
        simulate(sweep.variant(64, 128, 32, 3, 4), exp=exp)
    with pytest.raises(ht.ToolError, match='search_experiment'):
        simulate(TILE)
    assert budget.snapshot()['reserved'] == 1
    assert simulate(TILE, .9, exp=exp)['search']['gap'] == 2
    with pytest.raises(ht.ToolError, match='search_final'):
        simulate(final=True)
    assert simulate(sweep.variant(64, 128, 32, 3, 4), .9, exp=register(tmp_path, 2))['search']['gap'] == 1
    done = simulate(sweep.variant(64, 128, 64, 4, 4), .92, exp=register(tmp_path, 2))
    assert done['search']['reason'] == 'coverage_met' and done['final_recommended']
    assert simulate(final=True)['search']['distinct'] == 3


@pytest.mark.parametrize('policy', [dict(mode='unknown'), dict(mode='coverage'),
    dict(mode='coverage', count=True), dict(mode='coverage', count=5),
    dict(mode='improve_seed', count=2), dict(mode='improve_seed', final_calls=0)])
def test_invalid_goals_leave_no_task(tmp_path, policy):
    with pytest.raises(ht.ToolError, match='search_policy'):
        open_task(tmp_path, policy)
    assert not (tmp_path/'declaration.json').exists()


@pytest.mark.parametrize('limits', [dict(max_verifications=2), dict(max_model_calls=3),
    dict(wall_clock_s=1500), dict(total_output_token_reservations=30000)])
def test_require_initial_reserve(tmp_path, limits):
    with pytest.raises(ht.ToolError, match='search_policy'):
        open_task(tmp_path, **limits)
    assert not (tmp_path/hb.POLICY).exists()


@pytest.mark.parametrize('fault', ['no_seed', 'no_receipt', 'wrong_source', 'old_window',
                                    'samples', 'level', 'channel', 'mixed', 'other_op'])
def test_preparation_gates_before_freeze(tmp_path, fault):
    pre = preflight()
    options = dict(host_budget={}, seed_source=SEED, preflight_receipt=pre, search_policy=IMPROVE)
    decl = DECL
    if fault == 'wrong_source':
        pre['identity']['source_hash'] = '0'*64
    elif fault == 'old_window':
        pre['created_at'] = time.time()-7200
    elif fault == 'samples':
        pre['costs_ms'][-1] = 3.
    elif fault == 'channel':
        pre['channel'] = 'mock'
    elif fault == 'no_receipt':
        options.pop('preflight_receipt')
    elif fault == 'no_seed':
        options.pop('seed_source')
    elif fault == 'level':
        options['stop_after'] = 'L2'
    elif fault == 'mixed':
        f = tmp_path/'variant.py'
        f.write_text(K)
        options['candidate_plan'] = dict(level='L3', files=[str(f)])
    else:
        decl, seed = p4.fixture('attention')
        options.update(seed_source=seed, search_policy=dict(mode='coverage', count=1))
        pre['identity'].update(shape=decl['shapes'][0], source_hash=ht.code_hash(seed))
    with pytest.raises(ht.ToolError, match='search_'):
        ht.prepare(decl, tmp_path, **options)
    assert not (tmp_path/'run.json').exists()


def test_frozen_binding_resume_and_tamper(tmp_path, simulate):
    budget = open_task(tmp_path)
    simulate(SEED)
    initial = budget.snapshot()
    again = ht.prepare(DECL, tmp_path, host_budget={}, search_policy=IMPROVE)['host_task']
    assert again['task_id'] == initial['task_id'] and again['reserved'] == 1
    with pytest.raises(ht.ToolError, match='host_task_binding'):
        ht.prepare(DECL, tmp_path, host_budget={}, search_policy=dict(mode='coverage', count=2))
    path = tmp_path/hb.PREFLIGHT
    path.chmod(0o600)
    path.write_text(json.dumps(dict(preflight(), effective_band_pct=.0001)))
    with pytest.raises(hb.HostTaskBudgetError, match='preflight'):
        budget.snapshot()


@pytest.mark.parametrize('failure', ['numeric', 'compile'])
def test_failure_repair_once_then_abandon_branch(tmp_path, simulate, failure):
    budget = open_task(tmp_path)
    simulate(SEED)
    branch = simulate(TILE, failure=failure, exp=register(tmp_path))
    assert branch['search']['result'] == failure and branch['search']['action'] == 'repair'
    resume = workflow.resume(tmp_path)
    assert resume['next_action'] == 'repair' and resume['next_context']['verification_round'] == 2
    failed_again = simulate(sweep.variant(64, 64, 64, 3, 4), failure=failure, exp=register(tmp_path))
    assert failed_again['search']['reason'] == 'repair_exhausted'
    assert failed_again['best_candidate']['round'] == 1
    assert budget.snapshot()['records'][-1]['search']['repair_of'] == 2
    assert simulate(K, exp=register(tmp_path))['search']['result'] == 'inside_band'


def test_seed_retest_once_no_new_source_no_false_best(tmp_path, simulate):
    open_task(tmp_path)
    assert simulate(SEED, validity='degraded')['search']['action'] == 'retest'
    with pytest.raises(ht.ToolError, match='search_retest'):
        simulate(K)
    assert workflow.resume(tmp_path)['next_context']['code_file'].endswith('verify-1/candidate.py')
    failed = simulate(SEED, validity='degraded')
    assert failed['terminal'] and failed['best_candidate'] is None and failed['reserved'] == 2
    assert failed['search']['reason'] == 'retest_exhausted'
    with pytest.raises(ht.ToolError, match='search_final'):
        simulate(final=True)


def test_degraded_child_retest_counts_once(tmp_path, simulate):
    open_task(tmp_path, dict(mode='coverage', count=1))
    simulate(SEED)
    assert simulate(K, .5, exp=register(tmp_path), validity='degraded')['search']['gap'] == 1
    state = simulate(K, .95)
    assert state['reserved'] == 3 and state['search']['gap'] == 0
    assert state['best_candidate']['round'] == 3 and state['final_recommended']


@pytest.mark.parametrize('facts', [dict(gpu='GPU-other'), dict(dirty=True), dict(cache=True),
                                   dict(no_ref=True), dict(dirty=None), dict(validity='unknown')])
def test_dirty_or_unknown_never_promoted(tmp_path, simulate, facts):
    open_task(tmp_path)
    simulate(SEED)
    bad = simulate(TILE, .1, exp=register(tmp_path), **facts)
    assert bad['search']['action'] == 'pause'
    assert bad['best_candidate']['round'] == 1 and bad['search']['distinct'] == 0
    assert not bad['can_reserve_final'] and not bad['selection']['gain']


def test_compiled_duplicate_spends_credit_and_preserves_coverage_gap(tmp_path, simulate):
    open_task(tmp_path, dict(mode='coverage', count=2), max_verifications=4)
    simulate(SEED, ptx='a')
    state = simulate(K, .7, exp=register(tmp_path), ptx='a')
    assert state['search']['result'] == 'duplicate' and state['best_candidate']['round'] == 1
    assert state['search']['gap'] == 2 and state['search']['reason'] == 'coverage_unreachable'
    assert state['final_recommended'] and state['reserved'] == 2
    assert simulate(final=True)['search']['gap'] == 2


@pytest.mark.parametrize('limit', [dict(max_model_calls=4),
    dict(total_output_token_reservations=400), dict(wall_clock_s=2000)])
def test_dispatch_rechecks_calls_output_and_wall_without_spending(tmp_path, simulate, limit):
    budget = open_task(tmp_path, max_output_tokens_per_call=100, **limit)
    simulate(SEED)
    exp = register(tmp_path)
    if 'wall_clock_s' in limit:
        rewrite_budget_state(tmp_path, lambda state: state.update(max_elapsed_s=1000.))
    else:
        model_receipt(tmp_path, budget)
    remaining = budget.snapshot()
    assert remaining['search']['reason'] == 'protect_final'
    assert remaining['final_recommended'] and not remaining['can_reserve_exploration']
    with pytest.raises(ht.ToolError, match='search_closed'):
        simulate(K, exp=exp)
    assert budget.snapshot()['reserved'] == 1
    assert simulate(final=True)['reserved'] == 2


def test_unknown_bound_credit_no_exploration(tmp_path, simulate):
    budget = open_task(tmp_path)
    simulate(SEED)
    (tmp_path/hb.MODEL_STATE).write_text('{}')
    assert budget.snapshot()['search']['reason'] == 'budget_unknown'


def test_pending_then_failed_dispatch_has_no_refund(tmp_path):
    budget = open_task(tmp_path)
    args = dict(source_hash=ht.code_hash(SEED), code=SEED, backend='ssh')
    for override in (dict(backend='mock'), dict(stop_after='L2'), dict(timeout=481),
                     dict(source_hash=ht.code_hash(K))):
        with pytest.raises(hb.HostTaskBudgetError):
            budget.reserve(**dict(args, **override))
    budget.reserve(**args)
    assert budget.snapshot()['search']['action'] == 'wait'
    with pytest.raises(hb.HostTaskBudgetError, match='in_flight'):
        budget.reserve(**args)
    state = budget.finish(1, outcome='failed')
    assert state['reserved'] == 1 and state['search']['action'] == 'verify_seed'


@pytest.mark.parametrize('ms,result,action,parent', [
    (.999, 'inside_band', 'redirect', 1), (1., 'inside_band', 'redirect', 1),
    (.975, 'improved', 'refine', 2), (.9, 'improved', 'refine', 2),
    (1.1, 'slower', 'redirect', 1)])
def test_feedback_boundaries_below_target(tmp_path, simulate, ms, result, action, parent):
    open_task(tmp_path)
    simulate(SEED)
    decision = simulate(K, ms, exp=register(tmp_path), speedup=1.1)
    assert decision['search']['result'] == result
    assert decision['search']['action'] == action
    assert decision['selection']['gain'] == (ms < .975)
    assert workflow.resume(tmp_path)['next_context']['verification_round'] == parent


@pytest.mark.parametrize('facts', [dict(ms=.975), dict(ms=.9, cache=True),
    dict(ms=.9, no_ref=True), dict(ms=1.1), dict(ms=.9, speedup=1.1),
    dict(ms=.9, validity='degraded'), dict(ms=.9, failure='numeric')])
def test_explore_gain_cannot_substitute_for_final(tmp_path, simulate, facts):
    open_task(tmp_path)
    simulate(SEED)
    assert simulate(K, .9, exp=register(tmp_path))['selection']['gain']
    result = simulate(final=True, **facts)
    assert not result['formal_delivery']['gain'] and result['terminal']
    if facts.get('cache') or facts.get('no_ref') or facts.get('failure'):
        assert result['phase'] == 'final_failed'


def test_settled_before_projection_failure_repeated_resume_and_stale_plan(tmp_path, simulate, monkeypatch):
    budget = open_task(tmp_path, dict(mode='coverage', count=2))
    simulate(SEED)
    planned, stale = register(tmp_path), register(tmp_path)
    with monkeypatch.context() as patch:
        def crash(*args, **kwargs):
            raise RuntimeError('lost response after settlement')
        patch.setattr(workflow, '_record_experiment_verification', crash)
        with pytest.raises(RuntimeError, match='lost response'):
            simulate(K, .98, exp=planned)
    for _ in range(2):
        snap = workflow.resume(tmp_path)['host_task']
        assert snap['search']['best'] == 2 and snap['search']['gap'] == 1
        assert snap['reserved'] == 2
    for exp in (planned, stale):
        with pytest.raises(ht.ToolError, match='search_experiment'):
            simulate(sweep.variant(128, 128, 32, 4, 4), exp=exp)
    with pytest.raises(hb.HostTaskBudgetError, match='already completed'):
        budget.finish(2, outcome='failed')


def test_tampered_experiment_and_recovery_before_dispatch(tmp_path, simulate):
    budget = open_task(tmp_path)
    simulate(SEED)
    exp = register(tmp_path)
    path = tmp_path/'experiments'/(exp+'.json')
    path.write_text(json.dumps(dict(json.loads(path.read_text()), change_description='different')))
    with pytest.raises(ht.ToolError, match='search_experiment'):
        simulate(TILE, exp=exp)
    assert budget.snapshot()['reserved'] == 1
    owner = 'f'*32
    budget.reserve(ht.code_hash(TILE), code=TILE, backend='ssh', experiment_id=register(tmp_path),
                   owner_invocation_id=owner)
    for _ in range(2):
        assert workflow.resume(tmp_path)['next_action'] == 'inspect_in_flight'
        assert budget.snapshot()['reserved'] == 2
    budget.settle_owner(owner, outcome='failed')
    assert workflow.resume(tmp_path)['next_action'] == 'check_arguments'
    assert simulate(TILE, exp=register(tmp_path))['reserved'] == 3


def test_mcp_search_status_and_resume_use_same_selection(tmp_path, simulate):
    from tests.unit.v018.test_candidate_plan import call
    first = call('prepare', tmp_path, **DECL, seed_source=SEED,
                 search_policy=IMPROVE, preflight_receipt=preflight())
    assert first['host_task']['search']['action'] == 'verify_seed'
    simulate(SEED)
    simulate(K, 1.1, exp=register(tmp_path))
    for tool in ('status', 'resume'):
        result = call(tool, tmp_path)
        assert result['host_task']['search']['action'] == 'redirect'
        assert result['host_task']['search']['best'] == 1


def test_preserve_legacy_policy_bytes_and_task(tmp_path, monkeypatch):
    from tests.unit.v018.test_candidate_plan import call
    with monkeypatch.context() as old:
        old.setattr(ht, 'TOOL_VERSION', 37)
        first = call('prepare', tmp_path, **DECL)
    before = (tmp_path/hb.POLICY).read_bytes()
    assert call('resume', tmp_path)['task_id'] == first['host_task']['task_id']
    assert 'search' not in call('prepare', tmp_path, **DECL)['host_task']
    assert (tmp_path/hb.POLICY).read_bytes() == before
    with pytest.raises(ht.ToolError, match='host_task_binding'):
        call('prepare', tmp_path, **DECL, search_policy=IMPROVE)


def test_attention_and_rmsnorm_single_axes_without_historical_parameters():
    from operator_agent.execute.search_policy.search_identity import identity, direction
    attention = p4.fixture('attention')[1]
    rmsnorm = p4.fixture('rmsnorm')[1]
    first = attention.replace('BLOCK_M = 128', 'BLOCK_M = 64')
    assert direction(identity(attention), identity(first)) == 'BLOCK_M'
    with pytest.raises(ValueError):
        direction(identity(attention), identity(first.replace('BLOCK_N = 128', 'BLOCK_N = 64')))
    assert direction(identity(rmsnorm), identity(rmsnorm.replace('num_warps=4', 'num_warps=8'))) == 'num_warps'
    assert identity(rmsnorm) == identity(rmsnorm.replace(', num_warps=4', ''))


def test_final_dispatch_after_model_has_paid_for_tool_call(tmp_path, simulate):
    budget = open_task(tmp_path, max_model_calls=4, max_output_tokens_per_call=100)
    simulate(SEED)
    receipt = model_receipt(tmp_path, budget)
    assert budget.snapshot()['search']['reason'] == 'protect_final'
    receipt['records'].append(dict(receipt['records'][-1], id=3, request_id='third',
                                    reserved_at=1005, finished_at=1006))
    receipt.pop('state_hash')
    hb.atomic_json(tmp_path/hb.MODEL_STATE, dict(receipt, state_hash=hb.digest(receipt)))
    assert budget.snapshot()['search']['reason'] == 'report_reserved'
    assert simulate(final=True)['search']['result'] == 'confirmed'


def test_ten_effective_configs_survive_restart_even_without_improvement(tmp_path, simulate):
    """Scripted proposals, no accelerator. Keep the seed best and force coverage."""
    budget = open_task(tmp_path, dict(mode='coverage', count=10), max_verifications=12,
                       max_model_calls=48, total_output_token_reservations=48*8192)
    simulate(SEED)
    proposals = [(64, 128, 64, 3, 4), (128, 128, 64, 4, 4),
                 (128, 128, 32, 3, 4), (128, 128, 64, 3, 8),
                 (128, 64, 64, 3, 4), (128, 128, 64, 5, 4),
                 (128, 128, 16, 3, 4), (128, 128, 64, 3, 2),
                 (64, 64, 64, 3, 4), (128, 128, 64, 2, 4)]
    for n, proposal in enumerate(proposals, 1):
        step = simulate(sweep.variant(*proposal), exp=register(tmp_path))
        assert step['search']['gap'] == 10-n
        assert step['search']['best'] == 1
        assert step['can_reserve_final'] == (n == 10)
        if n == 5:
            resumed = workflow.resume(tmp_path)
            assert resumed['next_context']['verification_round'] == 1
            assert resumed['host_task']['search']['distinct'] == 5
            with pytest.raises(ht.ToolError, match='search_duplicate'):
                simulate(TILE, exp=register(tmp_path))
    final = simulate(final=True)
    assert final['search']['distinct'] == 10 and final['search']['gap'] == 0
    assert not final['formal_delivery']['gain']
    assert budget.snapshot()['reserved'] == 12


def test_v2_ignores_docstrings_but_keeps_runtime_string_literals_and_v1():
    from operator_agent.execute.search_policy.search_identity import identity, direction
    def documented(source):
        return '"""module"""\n' + source.replace('):\n', '):\n    """description"""\n', 1)

    assert identity(SEED) == identity(documented(SEED))
    assert identity(SEED, version=1) != identity(documented(SEED), version=1)
    assert direction(identity(SEED), identity(documented(K))) == 'BLOCK_K'
    with pytest.raises(ValueError):
        direction(identity(SEED), identity(documented(sweep.variant(128, 128, 32, 3, 8))))
    for source in ('def f():\n    return "a"', '"a"\nx = __doc__',
                   'def f():\n    "a"\n    return f.__doc__'):
        assert identity(source) != identity(source.replace('"a"', '"b"'))


def test_early_gain_optional_then_redirect_and_confirm_best(tmp_path, simulate):
    budget = open_task(tmp_path)
    assert budget.search_policy()['version'] == 3
    seed = simulate(SEED, speedup=1.)
    assert not seed['can_reserve_final']
    gain = simulate(K, .92, speedup=1.1, exp=register(tmp_path))
    assert gain['search']['action'] == 'refine'
    assert gain['search']['early_final_allowed'] and not gain['final_recommended']
    assert gain['can_reserve_final'] and gain['can_reserve_exploration']
    worse = simulate(sweep.variant(128, 128, 32, 3, 8), .98, speedup=1., exp=register(tmp_path, 2))
    assert worse['search']['action'] == 'redirect' and worse['search']['reason'] == 'slower'
    assert worse['search']['early_final_allowed'] and worse['can_reserve_final']
    assert not worse['final_recommended'] and worse['can_reserve_exploration']
    assert workflow.resume(tmp_path)['host_task']['search']['early_final_allowed']
    with pytest.raises(ht.ToolError, match='search_final'):
        ht.verify(tmp_path, SEED, backend='ssh', host='fixture',
                  verification_purpose='final', override_reason='override')
    assert budget.snapshot()['reserved'] == 3
    delivered = simulate(final=True, ms=.925, speedup=1.1)
    assert delivered['search']['result'] == 'confirmed'
    assert budget.snapshot()['records'][-1]['search']['reason'] == 'early_gain'
    assert delivered['final_selection']['recommended_round'] == 2
    assert not delivered['formal_delivery']['gain']
    assert not delivered['can_reserve_final'] and not delivered['search']['early_final_allowed']


@pytest.mark.parametrize('ms', [1.02, 1., .98, .975])
def test_early_final_requires_clean_strict_gain(tmp_path, simulate, ms):
    budget = open_task(tmp_path)
    simulate(SEED)
    state = simulate(K, ms, exp=register(tmp_path), speedup=1.1)
    assert not state['search']['early_final_allowed'] and not state['can_reserve_final']
    with pytest.raises(ht.ToolError, match='search_final'):
        simulate(final=True)
    assert budget.snapshot()['reserved'] == 2


def test_v2_static_grid_literals_match_inline_form_and_keep_real_changes(tmp_path, simulate):
    from operator_agent.execute.search_policy.search_identity import identity
    local = SEED.replace('    grid =', '    bm = 128\n    bn = 128\n    bk = 64\n    grid =')
    local = local.replace('M, 128)', 'M, bm)').replace('N, 128)', 'N, bn)').replace(
        'BLOCK_M=128, BLOCK_N=128, BLOCK_K=64', 'BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk')
    assert local != SEED and identity(local) == identity(SEED)
    assert identity(local, version=1) != identity(SEED, version=1)
    for edit in ('    bn = 64\n', '    print(bn)\n', '    bn += 1\n'):
        assert identity(local.replace('    grid =', edit+'    grid =')) != identity(SEED)
    broken = local.replace('N, bn)', 'N, 64)')
    assert identity(broken)['adapter'] != 'matmul_grid'
    budget = open_task(tmp_path)
    simulate(SEED)
    exp = register(tmp_path)
    with pytest.raises(ht.ToolError, match='search_duplicate'):
        simulate(local, exp=exp)
    mixed = local.replace('bn = 128', 'bn = 256').replace('num_stages=3)', 'num_stages=3, num_warps=8)')
    for code in (mixed, '"""new"""\n'+mixed, mixed.replace('return C', 'return C.contiguous()')):
        with pytest.raises(ht.ToolError, match='search_change'):
            simulate(code, exp=exp)
    assert budget.snapshot()['reserved'] == 1


def test_fit_keeps_complete_disk_evidence_and_inline_decision():
    from copy import deepcopy
    opt = dict(experiment_history=[dict(id='old', status='planned', description='😀'*30000)],
               decision=dict(action='design_experiment'), profile_evidence=[],
               experiment=dict(id='current', parent_verification_round=1, observed_result=[]))
    host = dict(model_budget=dict(receipt_verified=True, calls=dict(remaining=3),
                     tokens=dict(remaining_reservations=48000), lease=dict(id='private')),
                search=dict(best=1), best_candidate=dict(round=1, source_hash='a'*64, evidence='result.json',
                    performance=dict(median_time_ms=1., timing_identity_hash='b'*64)))
    full = dict(optimization=opt, candidate=dict(source=SEED))
    frozen = deepcopy((host, full))
    payload = dict(context=full, host_task=host)
    workflow._fit_optimization(payload)
    assert workflow.reply_size(payload) < workflow.CONTEXT_REPLY_LIMIT
    assert (host, full) == frozen
    assert payload['context']['optimization']['omitted']['history_details'] == 1
    assert payload['context']['optimization']['experiment'] == opt['experiment']
    assert payload['context']['optimization']['decision'] == opt['decision']
    assert payload['context']['candidate']['source'] == SEED
    assert payload['host_task']['model_budget']['tokens'] == host['model_budget']['tokens']
    assert payload['host_task']['best_candidate']['evidence'] == 'result.json'
