import json
from dataclasses import replace

import pytest

from benchmarks.experiments.v017 import campaign as bench
from benchmarks.experiments.v017.policy import BASE, parse_policy, promote, repair_prompt, revision_prompt
from benchmarks.experiments.v017.replay import DEV, HOLDOUT, Fixture
from operator_agent.app.hitl_tools import build_task
from operator_agent.core.contract import freeze_from_task
from operator_agent.core.run_contract import digest
from operator_agent.decide.reference_contract import (
    FUSED_LN_RESIDUAL_PY312, FUSED_LN_RESIDUAL_REFERENCE, ReferenceIdentityError, as_reference,
    check_observed,
)


@pytest.mark.parametrize('bad', [dict(controls=False), dict(examples=0), dict(controls=5), dict(examples=9),
                                 dict(grade='always'), dict(repair=''), dict(review='a'*401),
                                 dict(repair='x\x00'), dict(repair=['edit'])])
def test_reject_invalid_policy(bad):
    with pytest.raises(ValueError):
        parse_policy(json.dumps({**BASE, **bad}))


def results(first='passed', second='failed', tokens=100):
    return {k: dict(status=v, tokens=tokens, evidence={}) for k, v in zip(DEV, (first, second))}


def test_promotion_requires_improvement_without_regressions():
    old = results()
    assert promote(old, results(second='passed', tokens=200)) == (True, 'more_repairs')
    assert promote(old, results('failed', 'passed', 1)) == (False, 'regression')
    assert promote(old, results(tokens=90)) == (True, 'lower_cost')
    assert not promote(old, results(tokens=91))[0]
    assert not promote(results('failed'), results('failed', tokens=1))[0]
    for candidate in ({}, {**old, HOLDOUT[0]: old[DEV[0]]}, results('unknown'), results(tokens=True)):
        with pytest.raises(ValueError):
            promote(old, candidate)


def test_prompt_has_only_visible_evidence_and_current_guidance():
    f = Fixture.load(DEV[1])
    evidence = dict(examples=['One', 'HIDDEN'], controls=['HIDDEN'])
    text = repair_prompt(dict(BASE, repair='STRATEGY', examples=1, controls=0), f, evidence)
    assert 'HIDDEN' not in text and 'STRATEGY' in text and 'One' in text
    assert f.source in text and f.case['expected']['root_cause'] not in text
    assert len(evidence['examples']) == 2
    trial = dict(policy=BASE, decision=digest(BASE), results=results())
    trial['results'][DEV[0]]['private'] = 'HIDDEN'
    dev = dict.fromkeys(DEV, {})
    prompt = revision_prompt(digest(BASE), [trial], dev)
    assert 'HIDDEN' not in prompt and BASE['review'] in prompt
    with pytest.raises(ValueError):
        revision_prompt(digest(BASE), [trial], {**dev, HOLDOUT[0]: {}})


def test_runtime_fingerprint_and_historical_hash(monkeypatch):
    old, new = FUSED_LN_RESIDUAL_REFERENCE, FUSED_LN_RESIDUAL_PY312
    assert as_reference(new.content_dict()) == new
    assert replace(new, execution=old.execution) == old
    mixed = replace(new.execution, native_libraries=new.execution.native_libraries[:2]
                    + old.execution.native_libraries[2:])
    with pytest.raises(ReferenceIdentityError):
        as_reference(replace(new, execution=mixed))
    with pytest.raises(ReferenceIdentityError):
        check_observed(new, old.execution.content_dict())
    monkeypatch.delenv('OPERATOR_AGENT_INSTALLED_PY312', raising=False)
    for name in DEV + HOLDOUT:
        f = Fixture.load(name)
        monkeypatch.delenv('OPERATOR_AGENT_INSTALLED_PY312', raising=False)
        historical = freeze_from_task(build_task(f.case['declaration']))
        assert historical.hash == f.case['contract_hash']
        assert historical.correctness_suite == f.contract.correctness_suite
        assert historical.tolerance == f.contract.tolerance
        if name in DEV:
            assert f.contract.reference_contract == new and f.contract.hash != historical.hash


@pytest.mark.parametrize('accept', [True, False])
def test_gate_selection_and_holdout_order(tmp_path, monkeypatch, accept):
    c = bench.Campaign(tmp_path)
    order = []
    first = dict(BASE, repair='first', review='first review')
    second = dict(BASE, repair='second', review='second review')

    def ask(key, prompt):
        if key == 'dev/1/revision':
            assert BASE['review'] in prompt
            return json.dumps(first), 100
        expected = first if accept else BASE
        assert 'Parent: ' + json.dumps(expected, sort_keys=True) in prompt
        assert not any(name in prompt for name in HOLDOUT)
        return json.dumps(second), 100

    def observe(name):
        if name in HOLDOUT:
            assert (tmp_path/'selection.json').is_file()
        return {}

    def repair(key, policy, name, evidence):
        order.append(key)
        passed = policy == BASE or (policy == first and accept)
        return dict(status='passed' if passed else 'failed', evidence={}, tokens=50 if policy == first else 100)

    monkeypatch.setattr(c, 'ask', ask)
    monkeypatch.setattr(c, 'observe', observe)
    monkeypatch.setattr(c, 'repair', repair)
    report = c.run()
    assert report['selection']['selected'] == (1 if accept else 0)
    assert report['selection']['challenger'] == (1 if accept else 2)
    assert [k.rsplit('/', 1)[-1] for k in order[-4:]] == ['baseline', 'challenger', 'challenger', 'baseline']
    c.audit = True
    assert c.run() == report
    with pytest.raises(ValueError, match='Artifact mismatch'):
        c.bind('selection.json', {'selected': 7})


def test_model_receipt_forbids_missing_or_wrong_usage(tmp_path):
    step = dict(inputTokens=100, outputTokens=2, cacheReadTokens=5, totalTokens=107)
    rows = [dict(phase='step_end', usage=step), dict(phase='turn_end', reason=dict(kind='completed')),
            dict(type='text', text='[]')]
    (tmp_path/'events').write_text('\n'.join(map(json.dumps, rows)))
    (tmp_path/'prompt.txt').write_text('hello')
    request = dict(model=bench.MODEL, effort='low', limit=bench.LIMIT, bound=20000)
    usage = dict(confirmed=True, charged=107, steps=[step])
    for update, delta in [({}, {}), (dict(effort='off'), {}), ({}, dict(confirmed=False)),
                          (dict(limit=float(bench.LIMIT)), {}), ({}, dict(steps=[dict(step, outputTokens=2.0)])),
                          (dict(bound=10), {}), ({}, dict(charged=106))]:
        (tmp_path/'request.json').write_text(json.dumps({**request, **update}))
        (tmp_path/'usage.json').write_text(json.dumps({**usage, **delta}))
        if not (update or delta):
            answer, meta = bench.receipt(tmp_path, 'hello')
            assert answer == '[]' and meta['tokens'] == 107
            with pytest.raises(ValueError):
                bench.receipt(tmp_path, 'different')
        else:
            with pytest.raises(ValueError):
                bench.receipt(tmp_path, 'hello')


def test_sealed_development_never_dispatches_again(tmp_path, monkeypatch):
    c = bench.Campaign(tmp_path)
    (tmp_path/'selection.json').write_text('{}')
    monkeypatch.setattr(bench.model, 'generate', lambda *args: pytest.fail('paid call'))
    monkeypatch.setattr(bench, 'verify', lambda *args, **kwargs: pytest.fail('GPU call'))
    with pytest.raises(FileNotFoundError):
        c.ask('dev/0/'+DEV[0]+'/model', 'prompt')
    with pytest.raises(FileNotFoundError):
        c.observe(DEV[0])
    assert not c.read_only('seeds/'+HOLDOUT[0])
    c.audit = True
    assert c.read_only('seeds/'+HOLDOUT[0])


def test_offline_h20_evidence_refuses_false_success(tmp_path, monkeypatch):
    from benchmarks.experiments.v017 import replay
    fixture = Fixture.load(DEV[1])
    contract = fixture.contract
    src = 'changed'
    sha = bench.code_hash(src)
    job = dict(seed=False, source=src, source_hash=sha, declaration=fixture.case['declaration'],
               contract=contract.hash, gpu='gpu')
    (tmp_path/'job.json').write_text(json.dumps(job))
    records = [dict(id=i, status='completed', purpose=p, source_hash=sha,
                    gpu_lease_key='h20|gpu', full_l2_passed=True)
               for i, p in enumerate(['explore', 'final'], 1)]
    checks = dict(suite_hash=contract.correctness_suite.digest(),
                  cases=[dict(case_id=c.case_id, verdict='passed') for c in contract.correctness_suite.cases])
    env = dict(name='NVIDIA H20', device='cuda')
    r = dict(source_hash=sha, contract_hash=contract.hash, environment=env, ok=True, passed=True,
             contract=dict(hash=contract.hash, contract=contract.as_dict()),
             backend='ssh', stop_after='L2', evidence_complete=True,
             levels={'L1': True, 'L2': True}, verdicts=[dict(level='L2', metrics=dict(correctness=checks))],
             binding=dict(pinned_target=dict(gpu='gpu', host='h20'), environment=env.copy(),
                          stop_after='L2', source_hash=sha, contract_hash=contract.hash))
    monkeypatch.setattr(replay, 'task_state', lambda run: dict(records=records))
    monkeypatch.setattr(replay, 'verified_candidate', lambda path: dict(r, round=int(path.parent.name[-1])))
    monkeypatch.setattr(replay, 'final_source', lambda run: run/'verify-2/candidate.py')
    assert replay.inspect_run(tmp_path, fixture, src)['status'] == 'passed'
    for target, field, bad in [(r['contract']['contract'], 'tolerance', {}),
                               (r['binding']['pinned_target'], 'host', 'different'),
                               (r['binding']['environment'], 'device', 'cpu'),
                               (r['binding'], 'stop_after', 'L1'),
                               (r, 'ok', False), (r, 'passed', False)]:
        with monkeypatch.context() as patch:
            patch.setitem(target, field, bad)
            with pytest.raises(ValueError, match='Verification drift|Conflicting L2'):
                replay.inspect_run(tmp_path, fixture, src)
    final = records.pop()
    with pytest.raises(ValueError, match='Independent final'):
        replay.inspect_run(tmp_path, fixture, src)
    records.append(dict(final, source_hash='other'))
    with pytest.raises(ValueError, match='Verification drift'):
        replay.inspect_run(tmp_path, fixture, src)
    records[1] = final
    checks['cases'].pop()
    with pytest.raises(ValueError, match='Incorrect suite'):
        replay.inspect_run(tmp_path, fixture, src)


def test_p0_archive_rebuilds_prompts_patches_selection_and_totals(tmp_path, monkeypatch):
    """Replay public data only. The separate --audit path checks actual H20 seals."""
    from benchmarks.experiments.v017.replay import ROOT

    docs = ROOT/'docs/v017'
    inputs = bench.read(docs/'p0-inputs.json')
    report = bench.read(docs/'p0.json')
    c = bench.Campaign(tmp_path)

    def replay_answer(key, prompt):
        meta = report['calls'][key]
        assert meta['prompt_hash'] == bench.code_hash(prompt)
        raw = inputs['answers'].get(key)
        if raw is None:
            assert meta['finish'] == 'max-tokens' and meta['output'] == bench.LIMIT
        else:
            assert meta['finish'] == 'completed' and meta['answer_hash'] == bench.code_hash(raw)
        c.calls[key] = meta
        return raw, meta['tokens']

    def replay_verification(key, fixture, source, seed=False):
        if seed:
            assert source == fixture.source
            return inputs['observations'][fixture.name]
        phase, index, arm, _ = key.split('/')
        if phase == 'dev':
            row = report['history'][int(index)]['results'][fixture.name]
        else:
            row = report['holdout'][fixture.name][arm]
        assert row['source'] == bench.code_hash(source)
        expected = len(fixture.contract.correctness_suite.cases)
        assert row['rounds'][0]['purpose'] == 'explore'
        if row['status'] == 'passed':
            assert row['rounds'] == [
                dict(purpose=p, cases_passed=expected, passed=True) for p in ('explore', 'final')]
        else:
            assert row['rounds'][-1]['passed'] is False
        return row

    monkeypatch.setattr(c, 'ask', replay_answer)
    monkeypatch.setattr(c, 'check', replay_verification)
    assert c.run() == report
    assert len(c.calls) == 12 and report['charged'] == 68164
