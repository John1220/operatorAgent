"""P7.4 evidence, workspace reuse and experiment controls without a live model."""
import ast

import pytest

from benchmarks.experiments.v018 import p71, p73, p74
from operator_agent.app import hitl_tools as ht, host_workflow
from operator_agent.decide.compile_evidence import capture_compile_failure, validate_compile_failure
from operator_agent.generate.diagnostics.repair import repair_evidence
from tests.unit.test_candidate_compile_evidence import compiler, seal


@pytest.mark.parametrize('expr,message,reason', [
    ('tl.dot(x,y,allow_tf32=False,input_precision="ieee")',
     'Only one of input_precision and allow_tf32 can be specified', 'mutually_exclusive_input_precision_allow_tf32'),
    ('tl.arange(0, size)', "arange's arguments must be of type tl.constexpr", 'constexpr_required'),
    ('tl.arange(0, 7)', "arange's range must be a power of 2", 'power_of_two_range_required'),
    ('tl.store(x, y)', 'Cannot make_shape_compatible: incompatible dimensions at index 1: 4 and 32',
     'incompatible_dimensions'),
])
def test_reason_requires_exact_native_template_and_source_call(compiler, expr, message, reason):
    fragment = f'def sample(x, y, size):\n    {expr}\n'
    source = '@triton.jit\n'+fragment
    error = compiler(fragment, ast.parse(fragment).body[0].body[0].value)
    error.error_message = message
    event = capture_compile_failure(error, source, 'candidate_launch')
    assert event['operation'] == expr.split('(')[0] and event['reason'] == reason
    assert validate_compile_failure(seal(dict(event, reason='other')), source) is None
    assert validate_compile_failure(seal(dict(event, operation='tl.sum')), source) is None
    metrics = dict(device='cuda', input_fidelity_verified=True, candidate_compile_failure=event)
    verification = dict(round=1, route=dict(kind='compile', route='fix'), levels=dict(L1=True,L2=False),
                        verdicts=[dict(level='L2', metrics=metrics)])
    facts = repair_evidence(source, verification, None)
    assert facts['operation'] == event['operation'] and facts['reason'] == reason
    for message in (message+'\nprivate', 'unrecognized', object()):
        error.error_message = message
        old = capture_compile_failure(error, source, 'candidate_launch')
        assert 'reason' not in old and old['schema'].endswith('v1')
    assert capture_compile_failure(error, source, 'reference') is None


def test_directory_reuse_is_scoped_to_first_completed_cuda_receipt(tmp_path, monkeypatch):
    monkeypatch.setenv('OPERATOR_AGENT_REQUIRED_GPU_UUID', 'gpu')
    target = ht._pinned_target('test', None, None)
    records = [dict(status='completed', evidence=f'{tmp_path}/verify-{n}/result.json', source_hash='x')
               for n in (1, 2, 3)]
    def materials(run, contract, backend, number):
        assert run == tmp_path and contract == 'contract'
        binding = dict(pinned_target=target)
        if number > 1:
            binding['verified_work_dir'] = f'/verified/{number}'
        return None, dict(backend='ssh', source_hash='x', binding=binding, passed=False,
                          verdicts=[dict(level='L2', metrics=dict(device='cuda'))]), None
    monkeypatch.setattr(host_workflow, '_verification_materials', materials)
    def bind(**args):
        options = dict(backend='ssh', host='test') | args
        return ht._reuse_work_dir(tmp_path, 'contract', records, options), options.get('work_dir')
    assert bind() == (dict(verification_round=2, corrected=False), '/verified/2')
    assert bind(work_dir='/typo') == (dict(verification_round=2, corrected=True), '/verified/2')
    for change in [dict(backend='fake'), dict(host='elsewhere'), dict(port=23), dict(user='other')]:
        assert bind(**change) == (None, None)
    records[1]['status'] = 'cancelled'
    assert bind()[1] == '/verified/3'
    records[2]['source_hash'] = 'different'
    with pytest.raises(ht.ToolError, match='work_dir_binding'):
        bind()
    monkeypatch.setenv('OPERATOR_AGENT_REQUIRED_GPU_UUID', 'other')
    assert bind() == (None, None)


def test_p74_is_frozen_except_preset_and_provider_transition_disallowed():
    gpus = dict(zip(p73.TASKS, range(3)))
    now, prior = [p71.plan(gpus, phase) for phase in ('p7.4','p7.3')]
    assert {k for k in now if now[k] != prior[k]} == {'phase', 'presets', 'preset'}
    assert now['model'] == 'DeepSeek-Flash' and now['provider'] == 'minimax-m-plan'
    assert now['effort'] == 'low' and now['thinking_budget'] == 2048
    # The v38 preset adds search notices. Compare P7.4 with its published
    # hashes and still verify the complete v36 control after removing just those hooks.
    published = p71.read(p71.ROOT/'docs/v018/p74.json')['config']

    def historical(text):
        for start, end in [('  if (budget.search) {', '  if (budget.candidate_progress?.remaining'),
                           ('  explore: "', '  inspect: "'),
                           ('    let guidance = "";', '    const notice = { id: randomUUID()')]:
            before, tail = text.split(start)
            text = before + end + tail.split(end, 1)[1]
        return text.replace("  if (body?.host_task?.search) return null;\n", "").replace(
            "    if (guidance) notice.content[0].text += guidance;\n", "")

    original = historical((p71.PLUGIN/'operator-preset.mjs').read_text())
    assert now['preset'] == p74.PRESET == published['preset'] == p71.code_hash(original)
    assert now['presets'] == published['presets'] == {
        a: p71.code_hash(historical(p71.preset(a))) for a in p71.ARMS}
    with pytest.raises(ValueError):
        p71.plan(gpus, 'p7.4', before_switch=True)


def test_failed_reservation_before_seed_has_cost_but_is_not_a_repair():
    row = dict(rounds=[dict(status='failed', purpose='explore', source='seed', kind='tool_failure'),
                       dict(status='completed', purpose='explore', source='seed', kind='compile')],
               steps=[dict(tools=[name], totalTokens=3)
                      for name in ('verify', 'status', 'verify', 'context/repair', 'verify', 'verify/final')],
               injected=4, seed_step=3, seed_reproduced=True)
    assert p71.p7.seed_round(row)['kind'] == 'compile'
    assert p71.repair_steps(row) == dict(first_auto_notice=True, first_manual_read=True, after_seed_tokens=9)
    row['rounds'][0]['source'] = 'other'
    with pytest.raises(ValueError):
        p71.p7.seed_round(row)


def test_published_p74_preserves_all_costs_and_rechecks_compiler_diagnostics():
    from benchmarks.experiments.v018 import p71_analysis
    docs = p71.ROOT/'docs/v018'
    data = p71.read(docs/'p74.json')
    analysis = p71_analysis.analyze(data)
    assert analysis == p71.read(docs/'p74-analysis.json')
    assert analysis['overall']['n'] == analysis['overall']['paired_successes'] == 12
    assert analysis['without_failed_reservations']['excluded'] == ['attention/1']
    assert analysis['without_tool_errors']['paired']['n'] == 9
    assert sum(r['totalTokens'] for r in data['totals'].values()) == 5659491
    assert sum(r['verified_dirs'] for r in analysis['diagnostics'].values()) == 73
    assert analysis['diagnostics']['auto']['automatic_notices'] == 13
    assert analysis['compile_starts']['diagnostics']['auto']['reread_after_notice'] == 5
    data['tasks']['attention']['1-2']['repair_facts'][0]['facts']['reason'] = 'wrong'
    with pytest.raises(ValueError, match='reason'):
        p71_analysis.analyze(data)
