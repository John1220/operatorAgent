import ast
import json

import pytest

from benchmarks.experiments.v017 import diagnostic_rule as dr, p2
from benchmarks.experiments.v017.p2_cases import cases
from operator_agent.core.run_contract import code_hash, digest


RULE = dict(require=['paired_pass'], exclude=['failed_unit', 'column_stride_read'],
            checks=['column', 'launch'], counterexample='private note')


@pytest.mark.parametrize('bad', [
    dict(require=[]), dict(exclude='failed_unit'), dict(exclude=['paired_pass']),
    dict(checks=['column', 'column']), dict(checks=['print(1)']), dict(require=[1]),
    dict(checks=[]), dict(counterexample='x'*301), dict(counterexample=''),
    dict(counterexample='a\nb'), dict(code='pass')])
def test_bounded_diagnostic_language(bad):
    with pytest.raises(ValueError):
        dr.parse_rule(json.dumps(dict(RULE, **bad)))


def test_diagnostic_interpreter_ignores_free_text_and_rejects_unknown_values():
    with pytest.raises(ValueError):
        dr.parse_rule('{"checks":[],' + json.dumps(RULE)[1:])
    rule = dr.parse_rule(json.dumps(RULE))
    flags = dict.fromkeys(dr.FEATURES, False)
    assert not dr.automatic(rule, flags)
    flags.update(paired_pass=True, failed_nonunit=True)
    assert dr.automatic(rule, flags) == dr.CHECKS['column'] + ' ' + dr.CHECKS['launch']
    for veto in rule['exclude']:
        assert not dr.automatic(rule, dict(flags, **{veto: True}))
    for invalid in [{}, dict(flags, paired_pass=1), dict(flags, failed_unit=None)]:
        with pytest.raises(ValueError):
            dr.automatic(rule, invalid)


def test_probe_source_labels_and_abi():
    probes = cases()
    assert tuple(f.name for f in probes) == tuple(p2.LABELS)
    assert len({code_hash(f.source) for f in probes}) == len(probes)
    for f in probes:
        fn, = [x for x in ast.parse(f.source).body if isinstance(x, ast.FunctionDef) and x.name == 'kernel']
        assert [x.arg for x in fn.args.args] == ['X']
        suite = f.contract.correctness_suite
        ids = {c.case_id for c in suite.cases}
        expected = f.case['expected']
        assert set(expected['passing_cases']) <= ids
        assert all(x['case_id'] in ids for x in expected['failing_cases'])
        assert f.case['origin']['source_hash'] == code_hash(f.source)
        assert dr.column_stride_read(f.source) != p2.LABELS[f.name]
    assert dr.column_stride_read('def kernel(foo): return foo.stride(-1)')
    assert not dr.column_stride_read('def kernel(foo): return dst.stride(1)')


def make_rows(f):
    rows = []
    for c in f.contract.correctness_suite.cases:
        shape = list(c.inputs.tensors[0].shape)
        stepped = c.layout == 'strided'
        step = 4 if stepped else 2
        desc = dict(X=dict(shape=shape, strides=[step * shape[1], step], dtype='<f2',
                           value_digest=digest([shape, c.pattern])))
        metrics = dict(device='cuda', coverage=1, reference_nonfinite=0, input_fidelity_verified=True,
                       input_fidelity_expected=desc,
                       input_fidelity=dict(protocol='numpy-storage-v1', observed=desc))
        rows.append(dict(case_id=c.case_id, pattern=c.pattern, layout=c.layout, metrics=metrics,
                         verdict='failed' if stepped else 'passed'))
    return rows


def test_pairs_require_identical_values_and_numerical_receipts():
    f = cases()[1]
    rows = make_rows(f)
    assert dr.facts(f, f.source, rows[::-1])['paired_pass']
    target = next(r for r in rows if r['layout'] == 'strided')
    target['metrics']['input_fidelity_expected']['X']['value_digest'] = '1'*64
    assert not dr.facts(f, f.source, rows)['paired_pass']
    rows = make_rows(f)
    for r in rows:
        r['verdict'] = 'failed'
    flags = dr.facts(f, f.source, rows)
    assert flags['paired_failure'] and flags['failed_unit'] and not flags['paired_pass']
    for bad in (rows[:-1], rows[1:] + [rows[1]], [dict(rows[0], verdict='not_run')] + rows[1:]):
        with pytest.raises(ValueError):
            dr.facts(f, f.source, bad)
    rows[0]['metrics']['input_fidelity']['observed'] = {}
    with pytest.raises(ValueError, match='readback'):
        dr.facts(f, f.source, rows)


def test_diagnostic_hit_never_substitutes_for_repair_or_overrides_false_positive():
    diagnoses = {k: dict(hints=dict(auto=v)) for k, v in p2.LABELS.items()}
    counts = p2.confusion(diagnoses, 'auto')
    assert counts == dict(tp=2, tn=3, fp=0, fn=0)
    failed = {k: dict(status='failed', tokens=100) for k in p2.TASKS}
    rows = {arm: failed.copy() for arm in p2.ARMS}
    assert not p2.evaluate(rows, dict(auto=counts))['eligible']
    rows['auto']['loop'] = dict(status='passed', tokens=100)
    assert p2.evaluate(rows, dict(auto=counts))['eligible']
    diagnoses['scale']['hints']['auto'] = True
    assert not p2.evaluate(rows, dict(auto=p2.confusion(diagnoses, 'auto')))['eligible']
    rows['manual']['rename'] = dict(status='passed', tokens=100)
    assert not p2.evaluate(rows, dict(auto=counts))['eligible']


@pytest.mark.parametrize('gain', [True, False])
def test_freeze_then_compare_reverse_confirmation_and_audit(tmp_path, monkeypatch, gain):
    sequence = []

    def ask(self, key, prompt):
        assert key == 'dev/rule/model' and (tmp_path/'plan.json').exists()
        assert 'PRIVATE' not in prompt
        return json.dumps(RULE), 10

    def diagnose(self, f, rule):
        assert (tmp_path/'dev/rule/trial.json').exists()
        return dict(observation={}, hints=dict(off='', manual='MANUAL',
                                               auto='AUTO' if p2.LABELS[f.name] else ''))

    def repair(self, key, policy, f, observation):
        assert (tmp_path/'dev/probes/trial.json').exists()
        assert f.name != 'fixed' and 'private note' not in policy['repair']
        _, stage, arm, task = key.split('/')
        sequence.append((stage, arm, task))
        return dict(status='passed' if gain and arm == 'auto' else 'failed', tokens=50)

    monkeypatch.setattr(p2.Probe, 'ask', ask)
    monkeypatch.setattr(p2.Probe, 'diagnose', diagnose)
    monkeypatch.setattr(p2.Probe, 'repair_fixture', repair)
    monkeypatch.setattr(p2, 'task_state', lambda _: dict(records=[]))
    result = p2.Probe(tmp_path).run_probe([])
    assert [r[1] for r in sequence[:6]] == list(p2.ARMS + p2.ARMS[::-1])
    assert len(sequence) == (24 if gain else 12)
    if gain:
        assert [r[1] for r in sequence[12:15]] == list(p2.ARMS[::-1])
    assert result['selection']['selected'] == ('auto' if gain else 'off')
    assert p2.Probe(tmp_path, audit=True).run_probe([]) == result
    (tmp_path/'dev/rule/trial.json').unlink()
    with pytest.raises(FileNotFoundError):
        p2.Probe(tmp_path, audit=True).run_probe([])


def test_p2_public_trace_replays_without_gpu_or_executing_model_code():
    from benchmarks.experiments.v016.ablation import apply_edits
    from benchmarks.experiments.v017.campaign import read
    from benchmarks.experiments.v017.policy import repair_prompt

    folder = dr.ROOT/'docs/v017'
    report, archive = read(folder/'p2.json'), read(folder/'p2-inputs.json')
    extra = read(folder/'p2-supplement.json')
    assert digest(report) == extra['plan']['main'] and not extra['plan']['for_selection']
    calls = dict(report['calls'], **extra['calls'])
    assert archive['answers'].keys() == calls.keys()
    for block in (report, extra):
        assert sum(c['tokens'] for c in block['calls'].values()) == block['charged']
        assert sum(c['reserved'] for c in block['unresolved'].values()) == block['reserved']
        for path in block['unresolved']:
            _, stage, arm, task, _ = path.split('/')
            assert block[stage][arm][task]['status'] == 'unresolved'
    assert digest(p2.plan(archive['development'])) == digest(report['plan'])
    rule = dr.parse_rule(archive['answers']['dev/rule/model'])
    assert report['rule'] == rule
    probes = {f.name: f for f in cases()}
    diagnoses = report['diagnoses']
    assert report['confusion'] == {arm: p2.confusion(diagnoses, arm) for arm in p2.ARMS}
    for name, item in diagnoses.items():
        assert item['source'] == code_hash(probes[name].source)
        assert item['hints']['auto'] == dr.automatic(rule, item['flags'])
    for key, call in calls.items():
        answer = archive['answers'][key]
        assert code_hash(answer) == call['answer_hash']
        if key == 'dev/rule/model':
            assert code_hash(dr.rule_prompt(archive['development'])) == call['prompt_hash']
            continue
        _, stage, arm, task, _ = key.split('/')
        d = diagnoses[task]
        hint = d['hints'][arm]
        policy = dict(p2.BASE, repair=p2.BASE['repair'] + (' Diagnostic hypothesis: ' + hint if hint else ''))
        assert code_hash(repair_prompt(policy, probes[task], d['observation'])) == call['prompt_hash']
        result = (extra if stage == 'supplement' else report)[stage][arm][task]
        assert result['tokens'] == call['tokens']
        if 'source' in result:
            assert code_hash(apply_edits(probes[task].source, answer)) == result['source']
            rounds = archive['outcomes'][key]
            assert [r['suite'].get('passed', 0) for r in rounds] == [r['cases_passed'] for r in result['rounds']]
            assert (len(rounds) == 2 and rounds[-1]['levels'].get('L2') is True) == (result['status'] == 'passed')


def test_rejected_tool_turn_stays_unresolved_and_cannot_promote(tmp_path, monkeypatch):
    from benchmarks.experiments.v017.policy import repair_prompt

    f = cases()[1]
    key = 'dev/screen/off/loop'
    work = tmp_path/key/'model'
    work.mkdir(parents=True)
    steps = [dict(totalTokens=123), dict(totalTokens=0)]
    events = [dict(type='tool_call', tool='blocked', callId='1'),
              dict(type='tool_result', status='error', callId='1'),
              *[dict(phase='step_end', usage=step) for step in steps],
              dict(phase='turn_end', reason={'kind': 'error'})]
    (work/'request.json').write_text(json.dumps(dict(model=p2.MODEL, effort='low', limit=p2.LIMIT, bound=20500)))
    (work/'usage.json').write_text(json.dumps(dict(confirmed=False, steps=steps, charged=20500)))
    (work/'prompt.txt').write_text(repair_prompt(p2.BASE, f, {}))
    monkeypatch.setattr(p2.model.harness, 'session_events', lambda _: events)
    run = p2.Probe(tmp_path, audit=True)
    result = run.repair_fixture(key, p2.BASE, f, {})
    assert result['status'] == 'unresolved' and result['tokens'] is None and not run.calls
    assert run.unresolved[key+'/model']['reserved'] == 20500
    assert not p2.evaluate(dict(off={'loop': result}), {})['eligible']
    events.append(dict(type='text', text='submitted'))
    with pytest.raises(ValueError, match='inspection'):
        run.repair_fixture(key, p2.BASE, f, {})


def test_supplement_uses_all_arms_in_reverse_without_replacing_first_result(tmp_path, monkeypatch):
    order = []
    def repair(self, key, policy, f, observation):
        order.append(key)
        return dict(status='invalid_patch', tokens=10)
    monkeypatch.setattr(p2.Probe, 'repair_fixture', repair)
    main = dict(screen={arm: {t: dict(status='failed') for t in p2.TASKS} for arm in p2.ARMS},
                diagnoses=dict(loop=dict(hints=dict.fromkeys(p2.ARMS, ''), observation={})),
                calls={}, unresolved={}, plan=dict(max_calls=25))
    with pytest.raises(ValueError):
        p2.supplement(tmp_path, main, audit=False)
    main['screen']['off']['loop']['status'] = 'unresolved'
    original = digest(main)
    result = p2.supplement(tmp_path, main, audit=False)
    assert order == [f'dev/supplement/{a}/loop' for a in p2.ARMS]
    assert original == digest(main) == result['plan']['main']
    assert not result['plan']['for_selection']
    assert p2.supplement(tmp_path, main, audit=True) == result


@pytest.mark.parametrize('enabled', [True, False])
def test_text_only_supplement_strips_model_tools_but_retains_request_gate(tmp_path, enabled):
    import os
    import subprocess

    script = """
    const assert = require('node:assert/strict')
    const request = {model:'test', reasoning_effort:'low', max_tokens:20, messages:[{content:'P'}]}
    const extra = {tools:[{type:'function'}],tool_choice:'auto',parallel_tool_calls:true,
                   functions:[{}],function_call:'auto'}
    let sent = 0
    global.fetch = async (url, init) => {
      assert.deepEqual(JSON.parse(init.body),process.env.KB_TEXT_ONLY==='1' ? request : {...request,...extra})
      sent++
    }
    require(process.argv[1])
    async function run(){
      const send = () => fetch('mock', {body:JSON.stringify({...request,...extra})})
      await send()
      await assert.rejects(send())
      assert.equal(sent,1)
    }
    run().catch(e=>{console.error(e);process.exitCode=1})
    """
    env = dict(KB_MODEL='test', KB_OUTPUT='1000', KB_REMAINING='2000', KB_EFFORT='low',
               KB_TEXT_ONLY='1' if enabled else '0', PATH=os.environ['PATH'])
    subprocess.run(['node', '-e', script, str(dr.ROOT/'benchmarks/kernelbench/gate.cjs')],
                   cwd=tmp_path, env=env, check=True)
    receipt = json.loads((tmp_path/'request.json').read_text())
    assert receipt.get('text_only', False) is enabled
    assert receipt.get('removed_tools', 0) == (2 if enabled else 0)
