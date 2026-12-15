import json

import pytest

from benchmarks.experiments.v017 import p3
from benchmarks.experiments.v017.workflow import edit, pages, parse_action, patch_prompt, review_prompt
from operator_agent.core.run_contract import code_hash, digest


@pytest.mark.parametrize('choice', [
    dict(action='keep'), dict(action='exec'), dict(action='read', page='../../source'),
    dict(action='read', page='pairs'), dict(action='read', page='groups', tool='ssh'),
    dict(action='stop', edits=[]), dict(action='stop', hypothesis=''),
    dict(action='submit', edits='text'), dict(action='submit', hypothesis='X'*351, edits=[]),
])
def test_action_grammar_rejects_unsupported_or_unavailable(choice):
    with pytest.raises(ValueError):
        parse_action(json.dumps({'hypothesis': 'layout', **choice}), 'adaptive', ['groups'])


def test_fixed_route_and_duplicate_fields():
    raw = '{"action":"read","hypothesis":"mask","page":"examples"}'
    assert parse_action(raw, 'fixed', p3.PAGES)['page'] == 'examples'
    with pytest.raises(ValueError):
        parse_action(raw.replace('examples', 'groups'), 'fixed', p3.PAGES)
    with pytest.raises(ValueError):
        parse_action('{"action":"stop",' + raw[1:], 'adaptive', p3.PAGES)


def test_edit_rejects_identity_parent_rollback_and_broken_edits():
    seen = {code_hash(x) for x in ('x=1', 'x=2')}
    for replacement in ('1', '2'):
        assert edit('x=2', json.dumps([['2', replacement]]), seen) == (None, 'duplicate')
    assert edit('x=2', None, seen)[1] == 'output_limit'
    for bad in ('[]', 'not json', '[["2","("]]', '[["?", "3"]]'):
        assert edit('x=2', bad, seen)[1] == 'invalid_patch'
    assert edit('x=2', '[["2","3"]]', seen) == ('x=3', 'submitted')


def test_layout_pairs_require_same_values_and_verified_readback():
    f = p3.Fixture.load(p3.DEV[1])
    rows = []
    for c in f.contract.correctness_suite.cases:
        stepped = c.layout == 'strided'
        desc = {}
        for tensor in c.inputs.tensors:
            shape = list(tensor.shape)
            step = 4 if stepped else 2
            desc[tensor.name] = dict(shape=shape, strides=[shape[1]*step, step], dtype='<f2',
                                     value_digest=digest([shape, c.pattern, tensor.name]))
        failed = stepped and shape[-1] == 33
        metrics = dict(device='cuda', coverage=1, reference_nonfinite=0, input_fidelity_verified=True,
                       input_fidelity_expected=desc, bad_elements=int(failed),
                       input_fidelity=dict(protocol='numpy-storage-v1', observed=desc))
        rows.append(dict(case_id=c.case_id, pattern=c.pattern, layout=c.layout, metrics=metrics,
                         verdict='failed' if failed else 'passed'))
    before = [dict(case_id=r['case_id'], verdict='not_run') for r in rows]
    summary, bundle = pages(f, f.source, before, rows, {})
    assert summary['changes'] == {'previously_unrun': 32}
    assert len(bundle['pairs']['matches']) == 5
    bad = next(r for r in rows if r['verdict'] == 'failed')
    bad['metrics']['input_fidelity_expected']['R']['value_digest'] = '0'*64
    assert len(pages(f, f.source, before, rows, {})[1]['pairs']['matches']) == 4
    bad['metrics']['input_fidelity_verified'] = False
    with pytest.raises(ValueError, match='readback'):
        pages(f, f.source, before, rows, {})


def state():
    source = 'x=2'
    return dict(source=source, first=dict(tokens=55, evidence={}, source=code_hash(source)),
                pages=dict(examples=['LATEST'], pairs=['PAIR'], changes=['SECRET']),
                replay=['REPLAY'], summary={})


@pytest.mark.parametrize('action,expected', [('submit', None), ('stop', None), ('read', 'PAIR'),
                                              ('reproduce', 'REPLAY'), ('invalid', None)])
def test_budget_evidence_and_no_extra_gpu(tmp_path, monkeypatch, action, expected):
    f = p3.Fixture.load(p3.DEV[0])
    run = p3.Workflow(tmp_path, tmp_path)
    prompts, attempts = [], []
    def ask(key, prompt):
        prompts.append(prompt)
        if key.endswith('/review'):
            choice = dict(action=action, hypothesis='candidate')
            if action == 'read':
                choice['page'] = 'pairs'
            if action == 'submit':
                choice['edits'] = [['2', '3']]
            return json.dumps(choice), 11
        return '[["2","3"]]', 12
    def submit(key, fixture, source, text, seen):
        assert seen == {code_hash(f.source), code_hash('x=2')}
        attempts.append(edit(source, text, seen))
        return dict(status='passed', reason='keep', rounds=[])
    monkeypatch.setattr(run, 'ask', ask)
    monkeypatch.setattr(run, 'submit', submit)
    result = run.branch('test', 'adaptive', f, state())
    assert result['calls'] == 2 + int(bool(expected)) and result['tokens'] == (78 if expected else 66)
    assert all('SECRET' not in s and f.case['expected']['root_cause'] not in s for s in prompts)
    assert 'PAIR' not in prompts[0] and 'REPLAY' not in prompts[0]
    if expected:
        assert expected in prompts[-1]
    if action in ('stop', 'invalid'):
        assert not attempts and result['status'] == 'failed'
    else:
        assert attempts == [('x=3', 'submitted')] and result['status'] == 'passed'


def test_fixed_and_adaptive_prompt_windows_do_not_expose_extra_pages():
    f = p3.Fixture.load(p3.DEV[1])
    feedback = dict(examples=[1, 2, 3, 4, 'HIDDEN'], controls=[1, 2, 'HIDDEN'])
    for arm in p3.ARMS:
        prompt = review_prompt(f, 'x=1', {}, feedback, p3.PAGES, arm)
        assert 'HIDDEN' not in prompt
    text = patch_prompt(f, 'x=1', feedback, dict(action='read', page='pairs', hypothesis='test'), [])
    assert 'HIDDEN' not in text and f.source not in text and 'x=1' in text


@pytest.mark.parametrize('confirmed', [False, True])
def test_promotion_reverses_order_and_excludes_supplement(tmp_path, monkeypatch, confirmed):
    run = p3.Workflow(tmp_path, tmp_path)
    shared = {p3.DEV[0]: dict(status='passed', tokens=130, reason='keep'),
              p3.DEV[1]: dict(status='failed', tokens=130, reason='explore_failed')}
    monkeypatch.setattr(p3, 'seeds', lambda root: {})
    monkeypatch.setattr(run, 'first', lambda observations: shared)
    monkeypatch.setattr(run, 'checkpoint', lambda f, r, historical=False: dict(historical=historical))
    order = []

    def branch(key, arm, f, checkpoint):
        stage = key.split('/')[1]
        order.append((stage, arm))
        assert checkpoint['historical'] == (stage == 'supplement')
        if stage == 'supplement':
            assert (tmp_path/'main.json').exists() and f.name == p3.DEV[0]
        else:
            assert f.name == p3.DEV[1]
        passed = arm == 'adaptive' and (stage != 'confirm' or confirmed)
        return dict(status='passed' if passed else 'failed', tokens=150, calls=3, submissions=2, reason='test')

    monkeypatch.setattr(run, 'branch', branch)
    report = run.run_workflow()
    assert report['selection']['selected'] == ('adaptive' if confirmed else 'fixed')
    assert order == [('screen', 'adaptive'), ('screen', 'fixed'), ('confirm', 'fixed'),
                     ('confirm', 'adaptive'), ('supplement', 'fixed'), ('supplement', 'adaptive')]
    assert report['screen']['fixed'][p3.DEV[0]]['shared']
    assert set(report['supplement']['adaptive']) == {p3.DEV[0]}


def test_no_repeated_execution_or_extra_credit_for_failed_final(tmp_path, monkeypatch):
    run = p3.Workflow(tmp_path, tmp_path)
    f = p3.Fixture.load(p3.DEV[1])
    calls = []

    def check(key, fixture, source):
        calls.append(key)
        return dict(status='failed', rounds=[dict(cases_passed=32), dict(cases_passed=31)])

    monkeypatch.setattr(run, 'check', check)
    monkeypatch.setattr(p3, 'task_state', lambda _: dict(records=[dict(reserved_epoch=1, finished_epoch=2)]*2))
    seen = {code_hash('x=2'), code_hash('x=1')}
    assert run.submit('gpu', f, 'x=2', '[["2","1"]]', seen)['reason'] == 'duplicate'
    result = run.submit('gpu', f, 'x=2', '[["2","3"]]', seen)
    assert result['reason'] == 'final_failed' and calls == ['gpu']


def test_p3_public_prompts_patches_and_selection(tmp_path, monkeypatch):
    """Check portable artifacts without executing the candidates or opening debug/."""
    docs = p3.ROOT/'docs/v017'
    data, report = [p3.read(docs/name) for name in ('p3-inputs.json', 'p3.json')]
    original = p3.read(docs/'p0-inputs.json')
    assert data['seeds'] == {n: original['observations'][n] for n in p3.DEV}
    assert set(data['answers']) == set(report['calls'])
    run = p3.Workflow(tmp_path, tmp_path)

    def ask(key, prompt):
        meta, answer = report['calls'][key], data['answers'][key]
        assert key not in run.calls and meta['prompt_hash'] == code_hash(prompt)
        if answer is not None:
            assert code_hash(answer) == meta['answer_hash']
        else:
            assert meta['finish'] == 'max-tokens'
        run.calls[key] = meta
        run.answers[key] = answer
        return answer, meta['tokens']

    def checkpoint(f, first, historical=False):
        record = data['historical' if historical else 'checkpoints'][f.name]
        if historical:
            first = p3.read(docs/'p0.json')['history'][0]['results'][f.name]
            reply = original['answers']['dev/0/'+f.name+'/model']
            assert edit(f.source, reply, set())[0] == record['source']
        assert record['first'] == first and code_hash(record['source']) == first['source']
        assert first['rounds'][0]['passed'] is False
        return record

    def check(key, f, source):
        _, stage, *rest = key.split('/')
        row = report['shared'][f.name] if stage == 'first' else report[stage][rest[0]][f.name]
        assert code_hash(source) == row['source']
        if row['status'] == 'passed':
            assert row['rounds'] == [dict(purpose=k, passed=True, cases_passed=32) for k in ('explore', 'final')]
        return {k: row[k] for k in ('status', 'source', 'rounds', 'evidence')}

    def ledger(path):
        key = str(path.parent.relative_to(tmp_path))
        n = 2 if key in successful else 1
        seconds = report['verification_seconds'][key]
        return dict(records=[dict(reserved_epoch=0, finished_epoch=seconds/n)] * n)

    successful = set()
    def measured(key, f, source):
        row = check(key, f, source)
        if len(row['rounds']) == 2:
            successful.add(key)
        return row

    monkeypatch.setattr(run, 'ask', ask)
    monkeypatch.setattr(run, 'check', measured)
    monkeypatch.setattr(run, 'checkpoint', checkpoint)
    monkeypatch.setattr(p3, 'seeds', lambda _: data['seeds'])
    monkeypatch.setattr(p3, 'task_state', ledger)
    assert digest(run.run_workflow()) == digest(report)
