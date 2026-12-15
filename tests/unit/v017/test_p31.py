import json

import pytest

from benchmarks.experiments.v017 import p31
from benchmarks.experiments.v017.campaign import read
from benchmarks.experiments.v017.workflow import edit
from benchmarks.kernelbench.run import ROOT
from operator_agent.core.run_contract import code_hash, digest


def test_identical_excerpts_and_no_accidental_hints():
    address, scale, padding = p31.cases()
    a, b, c = [p31.split_source(f.source) for f in (address, scale, padding)]
    assert a[0] == b[0] and a[1] != b[1] and a[0] != c[0]
    for arm in ('direct', 'adaptive'):
        first, second = [p31.prompt(f, {}, arm) for f in (address, scale)]
        assert first == second
        assert a[1] not in first and b[1] not in first
        assert 'step = 1' not in first and 'gain = X.stride(1)' not in second
    for i in range(3):
        assert {order[i] for order in p31.plan()['order'].values()} == set(p31.ARMS)


@pytest.mark.parametrize('mode,page', [('direct', 'launch'), ('full', 'launch'), ('after_read', 'launch'),
                                        ('adaptive', 'groups'), ('adaptive', '../seeds')])
def test_denied_evidence_access(mode, page):
    with pytest.raises(ValueError):
        p31.parse(json.dumps(dict(action='read', page=page, hypothesis='probe')), mode)


def test_only_requested_page_is_revealed_and_one_patch_charged(tmp_path, monkeypatch):
    run = p31.Selection(tmp_path)
    f = p31.cases()[0]
    prompts = []
    calls = []
    def ask(key, text):
        prompts.append(text)
        if len(prompts) == 1:
            return json.dumps(dict(action='read', page='pairs', hypothesis='check layouts')), 101
        return json.dumps(dict(action='submit', hypothesis='wrong stride', edits=[['step = 1', 'step = X.stride(1)']])), 299

    def submit(key, fixture, src, answer, seen):
        calls.append(key)
        assert edit(src, answer, seen)[1] == 'submitted'
        return dict(status='passed', reason='keep')

    monkeypatch.setattr(run, 'ask', ask)
    monkeypatch.setattr(run, 'submit', submit)
    pages = dict(launch='HIDDEN_SOURCE', examples='HIDDEN_NUMBERS', pairs='PAIR_DATA')
    r = run.trial('trial', 'adaptive', f, dict(initial={}, pages=pages))
    assert r['tokens'] == 400 and r['calls'] == 2 and len(calls) == 1
    assert 'PAIR_DATA' not in prompts[0] and 'PAIR_DATA' in prompts[1]
    assert all('HIDDEN' not in text for text in prompts)


@pytest.mark.parametrize('answer,reason', [(None, 'output_limit'), ('{}', 'invalid_action'),
                                          ('{"action":"stop","hypothesis":"uncertain"}', 'stop')])
def test_incomplete_submissions_do_not_get_free_retries(tmp_path, monkeypatch, answer, reason):
    run = p31.Selection(tmp_path)
    monkeypatch.setattr(run, 'ask', lambda *args: (answer, 120))
    monkeypatch.setattr(run, 'submit', lambda *args: pytest.fail('No GPU expected'))
    r = run.trial('key', 'adaptive', p31.cases()[0], dict(initial={}, pages={}))
    assert r['reason'] == reason and r['status'] == 'failed' and r['calls'] == 1 and r['tokens'] == 120


def test_savings_require_reads_and_paired_success_against_both_controls():
    rows = {a: {n: dict(actions=[], tokens=90 if a=='adaptive' else 100, calls=1, status='passed')
                for n in p31.TASKS} for a in p31.ARMS}
    assert not p31.summarize(rows)['savings_signal']
    rows['adaptive']['address'].update(actions=[dict(action='read', page='launch')], calls=2)
    assert p31.summarize(rows)['savings_signal']
    rows['full']['scale']['tokens'] = 95
    assert not p31.summarize(rows)['savings_signal']
    rows['full']['scale']['tokens'] = 100
    rows['adaptive']['padding']['status'] = 'failed'
    assert not p31.summarize(rows)['savings_signal']


def test_empty_completion_costs_a_turn_but_bad_usage_is_never_accepted(tmp_path, monkeypatch):
    from benchmarks.experiments.v017.campaign import Campaign

    work = tmp_path/'dev/address/adaptive/2'
    work.mkdir(parents=True)
    step = dict(inputTokens=20, outputTokens=30, totalTokens=50)
    events = [dict(phase='step_end', usage=step), dict(phase='turn_end', reason=dict(kind='completed')),
              dict(type='final', text='')]
    (work/'events').write_text('\n'.join(map(json.dumps, events)))
    (work/'prompt.txt').write_text('probe')
    (work/'request.json').write_text(json.dumps(dict(model=p31.MODEL, effort='low', limit=p31.LIMIT,
                                                      bound=18000, text_only=True)))
    for confirmed in (True, False):
        (work/'usage.json').write_text(json.dumps(dict(charged=50, confirmed=confirmed, steps=[step])))
        with pytest.raises(ValueError):
            Campaign(tmp_path, audit=True).ask('dev/address/adaptive/2', 'probe')
        experiment = p31.Selection(tmp_path, audit=True)
        if confirmed:
            assert experiment.ask('dev/address/adaptive/2', 'probe') == ('', 50)
        else:
            with pytest.raises(ValueError, match='receipt'):
                experiment.ask('dev/address/adaptive/2', 'probe')


def test_explicit_control_does_not_relax_action_grammar_or_add_evidence():
    f = p31.cases()[0]
    prompt = p31.prompt(f, {}, 'adaptive')
    assert p31.prompt(f, {}, 'adaptive', explicit=True) == p31.TEXT_PROTOCOL + prompt
    assert all(p31.plan(True)['order'][n] == p31.plan()['order'][n][::-1] for n in p31.TASKS)
    for bad in ('<tool_result>{"action":"read","page":"launch","hypothesis":"test"}</tool_result>',
                '<invoke name="tool">', '{"action":"reproduce","hypothesis":"test"}'):
        with pytest.raises(ValueError):
            p31.parse(bad, 'adaptive')


def test_idle_h20_skips_busy_and_unknown_devices(monkeypatch):
    listing = ['0, NVIDIA A100, 0, 0', '1, NVIDIA H20, N/A, 0',
               '2, NVIDIA H20, 90000, 0', '3, NVIDIA H20, 0, 98']
    monkeypatch.setattr(p31.subprocess, 'check_output', lambda *a, **kw: '\n'.join(listing))
    with pytest.raises(RuntimeError, match='No idle H20'):
        p31.idle_h20()
    listing.append('4, NVIDIA H20, 0, 0')
    assert p31.idle_h20() == 4
    listing.append('5, NVIDIA H20, 0, 0')
    assert p31.idle_h20(reverse=True) == 5


@pytest.mark.parametrize('options,expected', [({}, 2), ({'gpu_index': 4}, 4)])
def test_remote_setup_binds_requested_index_and_uuid(tmp_path, monkeypatch, options, expected):
    from benchmarks.kernelbench import remote

    env = {}
    monkeypatch.setattr(remote.os, 'environ', env)
    def query(cmd, **kwargs):
        assert cmd == ['ssh', 'h20', f'nvidia-smi -i {expected} --query-gpu=uuid,name --format=csv,noheader']
        return 'GPU-abcd, NVIDIA H20\n'

    monkeypatch.setattr(remote.subprocess, 'check_output', query)
    monkeypatch.setattr(remote.subprocess, 'run', lambda *args, **kwargs: None)
    _, uuid = remote.setup('h20', tmp_path, **options)
    assert env['OPERATOR_AGENT_REQUIRED_GPU'] == str(expected)
    assert env['OPERATOR_AGENT_REQUIRED_GPU_UUID'] == uuid == 'GPU-abcd'
    for invalid in (True, -1, '4'):
        with pytest.raises(ValueError, match='Invalid GPU index'):
            remote.setup('h20', tmp_path, gpu_index=invalid)


def test_audit_never_selects_a_new_gpu(tmp_path, monkeypatch):
    monkeypatch.setattr(p31, 'idle_h20', lambda: pytest.fail('Unexpected SSH'))
    f = p31.cases()[0]
    with pytest.raises(FileNotFoundError):
        p31.Selection(tmp_path, audit=True).check('missing', f, f.source)


@pytest.mark.parametrize('explicit', [False, True])
def test_published_selection_replay(tmp_path, monkeypatch, explicit):
    folder = ROOT/'docs/v017'
    archive = read(folder/'p31-inputs.json')
    report = read(folder/('p31-recheck.json' if explicit else 'p31.json'))
    answers = archive['recheck' if explicit else 'primary']
    assert set(archive['redactions']['primary']) == {'dev/scale/full/1'}
    run = p31.Selection(tmp_path, audit=True, explicit=explicit)
    assert digest(report['plan']) == digest(run.limits)
    calls = {}

    def ask(key, text):
        assert key not in calls
        meta = report['calls'][key]
        assert code_hash(text) == meta['prompt_hash']
        answer = answers[key]
        if answer is None:
            assert meta['finish'] == 'max-tokens'
        elif not explicit and key == 'dev/scale/full/1':
            # The unexecuted tool markup contained a local working directory.
            assert meta['finish'] == 'completed' and '<WORKSPACE>' in answer
            assert archive['redactions']['primary'][key] == dict(
                field='workdir', original_hash=meta['answer_hash'], public_hash=code_hash(answer))
            assert report['results']['full']['scale']['reason'] == 'invalid_action'
        else:
            assert meta['finish'] == 'completed' and code_hash(answer) == meta['answer_hash']
        calls[key] = meta['tokens']
        return answer, meta['tokens']

    def submit(key, f, source, answer, seen):
        _, task, arm, _ = key.split('/')
        assert task == f.name
        candidate, status = edit(source, answer, seen)
        if not candidate:
            return dict(status='failed', reason=status, rounds=[])
        result = report['results'][arm][task]
        assert code_hash(candidate) == result['source']
        if result['status'] == 'passed':
            assert result['rounds'] == [dict(purpose=p, passed=True, cases_passed=12)
                                        for p in ('explore', 'final')]
        return {k: result[k] for k in ('reason', 'source', 'status', 'rounds', 'evidence')}

    monkeypatch.setattr(run, 'ask', ask)
    monkeypatch.setattr(run, 'submit', submit)
    for f in p31.cases():
        data = archive['prepared'][f.name]
        assert code_hash(f.source) == data['source']
        assert p31.split_source(f.source)[1] == data['pages']['launch']
        for arm in p31.ARMS:
            actual = run.trial(f'dev/{f.name}/{arm}', arm, f, data)
            assert actual == report['results'][arm][f.name]
    assert calls.keys() == report['calls'].keys() == answers.keys()
    assert sum(calls.values()) == report['charged']
    for name, value in p31.summarize(report['results']).items():
        assert report[name] == value
