"""Contract 35. Local MCP + host ledger checks, no model or GPU required."""
import json
from pathlib import Path

import pytest

from operator_agent.app import hitl_tools as ht, mcp_server as mcp
from operator_agent.core.contract import freeze_from_task
from operator_agent.core.run_contract import code_hash
from operator_agent.decide.correctness_profiles import unresolved_semantics
from operator_agent.decide.reference_contract import PROFILE_FUSED_LN_RESIDUAL
from operator_agent.execute import host_task_budget as hb
from tests.unit.test_host_resume import CORRECT, DECL, WRONG
from tests.unit.v018.test_candidate_plan import call, plan

FUSED = dict(operator='fused_layernorm_residual', precision='fp16', dsl='triton',
             hardware='h20', shapes=[[32, 6144]], request='fused residual add + LayerNorm')


@pytest.mark.parametrize('text', [
    'eps=1e-5，无 affine，形状 32x6144',
    'eps=1e-5, biased variance, no affine.',
    'population variance, eps=1e-5, no affine weight/bias.',
    'epsilon: 0.00001；无affine',
    'EPS=1E-05 no affine',
    'eps=1e-5 and no affine',
    'affine=False, eps=1e-5',
    'without affine',
    'eps=1e-5',
])
def test_residual_explicit_defaults_preserve_reference_and_all_checks(tmp_path, text):
    decl = dict(FUSED, request=FUSED['request']+' '+text)
    expected = freeze_from_task(ht.build_task(FUSED))
    body = call('prepare', tmp_path, **decl)
    assert body['contract_hash'] == expected.hash
    assert body['correctness_profile'] == PROFILE_FUSED_LN_RESIDUAL
    assert len(json.loads((tmp_path/hb.POLICY).read_text())['required_case_ids']) == 32
    assert json.loads((tmp_path/'declaration.json').read_text()) == decl


@pytest.mark.parametrize('text', [
    'eps=1e-3', 'eps=1e-5*2', 'eps=1e-5 + 1', 'eps=0.000011', 'eps=1e-5.2',
    'eps=1e-5, epsilon=1e-6', 'no affine=True', 'affine=True', 'affine',
    'elementwise_affine=True', '带affine', 'axis=0', 'dim=0', 'weight=gamma',
    'bias=True', 'unbiased variance', '无偏方差', '+ ReLU', 'transpose', 'with bias',
])
def test_residual_defaults_cannot_hide_unresolved_semantics(tmp_path, text):
    request = 'eps=1e-5, no affine, '+text
    assert unresolved_semantics(request, FUSED['operator'])[1]['unresolved_request'] == request
    with pytest.raises(ht.ToolError, match='contract_refused'):
        call('prepare', tmp_path, **dict(FUSED, request=request))
    assert not (tmp_path/'contract.json').exists()


def test_default_exception_never_applies_to_other_families():
    for op in ('relu', 'attention', 'softmax', 'matmul', 'layernorm'):
        assert unresolved_semantics('eps=1e-5, no affine', op)[1]
    assert unresolved_semantics('matmul + relu', 'matmul')[0]


@pytest.mark.parametrize('value,reason', [
    ('', 'required'), (' \n', 'required'), (True, 'required'), (' EMPTY \n', 'placeholder'),
    ('None', 'placeholder'), ('null', 'placeholder'), ('"empty"', 'placeholder'),
    ('# todo\n', 'placeholder'), ('def kernel(X): ...', 'placeholder'),
    ('def kernel(X):\n    """stub"""\n    pass', 'placeholder'),
    ('seed.py', 'path'), ('/tmp/missing file.py', 'path'),
    ('def kernel(', 'invalid'), ('x' * (ht.SEED_MAX_BYTES + 1), 'too_large'),
])
def test_bad_seed_leaves_fresh_directory_available_for_retry(tmp_path, value, reason):
    run = tmp_path/'task'
    with pytest.raises(ht.ToolError) as error:
        call('prepare', run, **DECL, seed_source=value)
    assert error.value.code == 'seed_source_'+reason
    if reason in ('path', 'placeholder'):
        assert 'code_file' in error.value.detail and '省略' in error.value.detail
    assert not run.exists()
    body = call('prepare', run, **DECL)
    assert body['seed'] is None and body['host_task']['reserved'] == 0
    assert not (run/'seed.py').exists()
    assert not (run/'seed.json').exists()


def test_valid_seed_preserves_bytes_never_executes_and_keeps_baseline_gate(tmp_path):
    source = "raise RuntimeError('not executed during prepare')\r\n" + CORRECT + '# empty'
    body = call('prepare', tmp_path, **DECL, seed_source=source)
    assert (tmp_path/'seed.py').read_bytes() == source.encode()
    assert body['seed']['source_hash'] == code_hash(source)
    assert body['next_action'] == 'verify_seed'
    with pytest.raises(ht.ToolError, match='host_seed_baseline_required'):
        call('verify', tmp_path, backend='fake', code=CORRECT)
    assert call('resume', tmp_path, backend='fake')['host_task']['reserved'] == 0


@pytest.mark.parametrize('request_text', [
    '仅做 L2 正确性', '只做正确性到 L2，不做性能测量。', '仅要求正确性达到 L2，不做性能测量。',
    '只到 L2', 'L2 only', 'Correctness only to L2, no performance measurement.',
    'Pass L2 correctness. Do not measure performance.',
])
def test_narrow_compatibility_for_unambiguous_requests(tmp_path, request_text):
    body = call('prepare', tmp_path, **dict(DECL, request=request_text))
    assert body['host_task']['stop_after'] == 'L2'
    assert body['contract_hash'] == freeze_from_task(ht.build_task(DECL)).hash


@pytest.mark.parametrize('request_text', [
    'fix L2 errors', 'ReLU', '先验 L2 再跑 L3', '仅做 L2 排错，再测性能',
    'L2 only for first round, then benchmark', '不只做 L2', 'not L2 only',
    'L2 正确性，优化加速比', 'L2 cache', 'only L20',
])
def test_open_or_performance_requests_keep_existing_policy(tmp_path, request_text):
    body = call('prepare', tmp_path, **dict(DECL, request=request_text), notes='L2 only')
    assert 'stop_after' not in body['host_task']
    assert 'stop_after' not in json.loads((tmp_path/hb.POLICY).read_text())


@pytest.mark.parametrize('explicit', [False, True])
def test_l2_ceiling_covers_repair_resume_and_both_final_paths(tmp_path, explicit):
    decl = dict(DECL, stop_after='L2') if explicit else dict(DECL, request='只做正确性到 L2，不做性能测量。')
    prepared = call('prepare', tmp_path, **decl, host_budget=dict(max_verifications=3))
    assert prepared['host_task']['stop_after'] == 'L2'
    assert json.loads((tmp_path/hb.POLICY).read_text())['stop_after'] == 'L2'
    assert 'stop_after' not in json.loads((tmp_path/'declaration.json').read_text())
    failed = call('verify', tmp_path, backend='fake', code=WRONG)
    assert failed['stop_after'] == 'L2' and failed['levels']['L2'] is False
    restored = call('resume', tmp_path, backend='fake')
    assert restored['next_action'] == 'repair' and restored['host_task']['stop_after'] == 'L2'
    good = call('verify', tmp_path, backend='fake', code=CORRECT)
    for bad_level in ('L1', 'L3'):
        with pytest.raises(ht.ToolError, match='stop_after_conflict'):
            call('verify', tmp_path, backend='fake', verification_purpose='final', stop_after=bad_level)
    final = call('verify', tmp_path, backend='fake', verification_purpose='final',
                 **({'code': CORRECT} if explicit else {}))
    for body in (good, final):
        assert body['stop_after'] == 'L2' and body['levels'] == {'L1': True, 'L2': True}
        evidence = json.loads(Path(body['evidence']).read_text())
        assert evidence['binding']['stop_after'] == 'L2'
        assert not any(v['level'] == 'L3' for v in evidence['verdicts'])
    assert final['evidence'] != good['evidence'] and not final.get('cache_hit')
    assert final['host_task']['phase'] == 'final_complete'
    assert final['host_task']['reserved'] == 3


def test_ceiling_binding_and_rejection_before_reservation(tmp_path):
    task = call('prepare', tmp_path, **DECL, stop_after='L2')
    before = (tmp_path/'journal.jsonl').read_bytes()
    with pytest.raises(ht.ToolError, match='stop_after_conflict'):
        call('verify', tmp_path, backend='fake', code=CORRECT, stop_after='L3')
    with pytest.raises(ht.ToolError, match='host_task_binding'):
        call('prepare', tmp_path, **DECL, stop_after='L3')
    with pytest.raises(ht.ToolError, match='seed_source_binding'):
        call('prepare', tmp_path, **DECL, seed_source=CORRECT)
    assert not (tmp_path/'seed.json').exists()
    assert (tmp_path/'journal.jsonl').read_bytes() == before
    again = call('prepare', tmp_path, **DECL)
    assert again['host_task']['policy_hash'] == task['host_task']['policy_hash']
    assert again['host_task']['stop_after'] == 'L2' and again['host_task']['reserved'] == 0
    compile_only = call('verify', tmp_path, backend='fake', code=CORRECT, stop_after='L1')
    assert compile_only['levels'] == {'L1': True} and not compile_only['host_task']['can_reserve_final']


def test_performance_intent_and_explicit_l3_still_measure(tmp_path):
    decl = dict(DECL, request='L2 only')
    for name, options in (('goal', dict(min_speedup=1.2)), ('plan', dict(candidate_plan=plan(tmp_path, level='L3'))),
                          ('explicit', dict(stop_after='L3'))):
        run = tmp_path/name
        prepared = call('prepare', run, **decl, **options)
        assert prepared['host_task'].get('stop_after') != 'L2'
        body = call('verify', run, backend='fake', code=CORRECT)
        assert 'L3' in body['levels']


@pytest.mark.parametrize('option', ['min_speedup', 'candidate_plan', 'seed_source', 'preflight_receipt',
                                     'attention_experiments', 'framework_accept'])
def test_conflicting_performance_requirements_refused_without_freezing(tmp_path, option):
    options = dict(min_speedup=1.2, candidate_plan=plan(tmp_path, level='L3'), seed_source=CORRECT,
                   preflight_receipt={}, framework_accept=dict(repeat=3))
    run = tmp_path/'task'
    if option == 'attention_experiments':
        args = dict(request='attention', operator='attention', precision='fp16', shapes=[[1,16,4096,128]],
                    host_budget=dict(attention_experiments=True, max_verifications=4))
    else:
        args = dict(DECL, **{option: options[option]})
    with pytest.raises(ht.ToolError, match='stop_after_conflict'):
        call('prepare', run, **args, stop_after='L2')
    assert not (run/'declaration.json').exists() and not (run/hb.POLICY).exists()


def test_prepare_ceiling_schema_and_validation(tmp_path):
    definition = next(t for t in mcp._tool_definitions(host_mode=True) if t['name'] == 'operator_prepare')
    assert definition['inputSchema']['properties']['stop_after']['enum'] == ['L2', 'L3']
    with pytest.raises(ht.ToolError, match='bad_stop_after'):
        call('prepare', tmp_path, **DECL, stop_after='L1')
    assert not (tmp_path/'declaration.json').exists()


def test_repeat_does_not_reinterpret_preexisting_policy_with_no_ceiling(tmp_path):
    # A pre-35 task may mention L2 but did not have this host policy field.
    decl = dict(DECL, request='L2 only')
    initial = ht.prepare(decl, tmp_path)
    task = hb.initialize_host_task(tmp_path, initial['contract_hash'])
    again = call('prepare', tmp_path, **decl)
    assert again['host_task']['policy_hash'] == task['policy_hash']
    assert 'stop_after' not in again['host_task']
    assert 'L3' in call('verify', tmp_path, backend='fake', code=CORRECT)['levels']


def test_offline_replay_validates_same_contract_and_no_freeze_on_rejection(tmp_path):
    from benchmarks.experiments.v018.prepare import replay_one
    session = dict(budget={}, with_l3=True, contract=freeze_from_task(ht.build_task(DECL)).hash)
    args = dict(DECL, request='只做 L2 正确性')
    assert replay_one(dict(args, seed_source='empty'), 'accepted', session, tmp_path) == 'seed_source_placeholder'
    assert replay_one(args, 'accepted', session, tmp_path) == 'accepted'
    assert replay_one(dict(FUSED, request='eps=1e-5, no affine'),
                      'profile_refused', session, tmp_path/'fused') == 'accepted'
