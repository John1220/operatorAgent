"""P7.3 protocol and scoring tests. The twelve GPU checks remain mandatory."""
from collections import Counter
from copy import deepcopy

import pytest

from benchmarks.experiments.v018 import p71, p72, p73, results
from operator_agent.app.hitl_tools import build_task
from operator_agent.core.contract import freeze_from_task


def test_treatment_unchanged_and_matched():
    config = p71.plan(dict(zip(p73.TASKS, range(3))), 'p7.3')
    prior = p71.plan(dict(zip(p72.TASKS, range(3))), 'p7.2')
    assert (config['provider'],config['model'],config['thinking_budget']) == ('minimax-m-plan','DeepSeek-Flash',2048)
    original = p71.plan(config['gpus'], 'p7.3', before_switch=True)
    assert original['provider'] == prior['provider'] and original['model'] == prior['model']
    for key in ('effort', 'presets', 'budget', 'tool_version', 'meter'):
        assert config[key] == prior[key]
    for task in p73.TASKS:
        arms = list(config['order'][task].values())
        assert Counter(arms[::2]) == {'auto': 2, 'manual': 2}
        assert all(a != b for a, b in zip(arms[::2], arms[1::2], strict=True))
        assert len(set(config['seeds'][task].values())) == 4


@pytest.mark.parametrize('task', p73.TASKS)
def test_held_out_sources_and_prompt(monkeypatch, tmp_path, task):
    monkeypatch.setenv('OPERATOR_AGENT_INSTALLED_PY312', '1')
    contracts = set()
    for variant in p73.VARIANTS:
        decl, src = p73.fixture(task, variant)
        compile(src, 'seed.py', 'exec')
        contract = freeze_from_task(build_task(decl))
        contracts.add(contract.hash)
        assert contract.reference_contract == p73.REFERENCES.get(task)
        assert len(contract.correctness_suite.cases) == p73.SIZES[task]
    assert len(contracts) == 1
    (tmp_path/'remote').write_text('/tmp/example')
    (tmp_path/'prompt.txt').write_text(p71.p7.prompt(tmp_path, task, material=p73.fixture))
    (tmp_path/'seed.py').write_text(p73.fixture(task)[1])
    p71.check_prompt(tmp_path, task, 'p7.3')
    (tmp_path/'seed.py').write_text(p73.fixture(task,'correct')[1])
    with pytest.raises(ValueError):
        p71.check_prompt(tmp_path, task, 'p7.3')


def test_both_jit_sites_and_control_required():
    checks = {}
    for variant in p73.VARIANTS:
        src = p73.fixture('matmul', variant)[1]
        correct = variant=='correct'
        row = dict(device=True, suite='frozen', source=p71.code_hash(src), cache=False, purpose='explore',
                   levels=dict(L1=True, L2=correct), passed=correct, failed={})
        if correct:
            row.update(cases=dict(passed=15))
        else:
            marker = 'tl.store(' if variant=='b_only' else 'tl.dot('
            line = next(i for i,s in enumerate(src.splitlines(),1) if marker in s)
            row.update(cases=dict(not_run=15), candidate_compile_failure=True, kind='compile',
                       compile_site=dict(line=line, column=4, end_line=line, end_column=9))
        checks[variant] = row
    p71.validate_controls('matmul', checks, 'p7.3')
    for variant, change in [('both',dict(cases={})),('correct',dict(passed=False)),
                            ('b_only',dict(compile_site=checks['both']['compile_site'])),
                            ('a_only',dict(candidate_compile_failure=False))]:
        bad = deepcopy(checks)
        bad[variant].update(change)
        with pytest.raises(ValueError):
            p71.validate_controls('matmul', bad, 'p7.3')


@pytest.mark.parametrize('sequence,first,repairs', [
    (['compile','pass'],True,1), (['compile','compile','pass'],False,2),
    (['compile','numeric','pass'],False,2), (['compile','numeric','numeric'],False,2)])
def test_jit_seed_is_not_a_repair(tmp_path, monkeypatch, sequence, first, repairs):
    run = tmp_path/'run'
    run.mkdir()
    (run/'host-task-policy.json').write_text('{}')
    (tmp_path/'seed.py').write_text('test')
    rounds = [dict(status='completed', purpose='explore', kind=kind, passed=kind=='pass',
                   source=results.sha(tmp_path/'seed.py') if not i else 'fix') for i,kind in enumerate(sequence)]
    monkeypatch.setattr(results, 'measure', lambda *a, **kw: dict(missing_usage=False,steps=[]))
    monkeypatch.setattr(results, 'evidence', lambda *a: dict(rounds=rounds))
    row = results.score(tmp_path, 'matmul', 7, seed_kind='compile')
    assert row['seed_reproduced'] and row['first']==first and row['repairs']==repairs
    assert not results.score(tmp_path, 'matmul', 7)['seed_reproduced']


def test_skipped_cases_do_not_count_as_numerical_receipts():
    spec = p73.REFERENCES['attention']
    contract = dict(reference_contract=spec.content_dict(), cases=[{}])
    metrics = dict(correctness=dict(cases=[dict(verdict='not_run')]*9))
    assert p73.check_receipts('attention', contract, metrics) == dict(reference='not_measured')
    metrics['reference_identity_unknown'] = True
    assert p73.check_receipts('attention', contract, metrics) == dict(reference='unknown')
    with pytest.raises(ValueError):
        p73.check_receipts('attention', contract, dict(compared_elements=10))


def test_attention_worker_uses_its_staged_runner(tmp_path):
    import os
    import shutil
    import subprocess
    import sys
    root = p71.ROOT
    shutil.copytree(root/'operator_agent', tmp_path/'operator_agent',
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    subprocess.run([sys.executable, '-c', '''
from pathlib import Path
from benchmarks.experiments.v018 import p73
p73.fixture('attention')
from operator_agent.app import tool_calls
from operator_agent.execute import remote_executor
assert Path(tool_calls.__file__).resolve().parents[2] == Path.cwd()
assert Path(remote_executor.__file__).resolve().parents[2] == Path.cwd()
'''], cwd=tmp_path, env={**os.environ, 'PYTHONPATH':os.pathsep.join((str(tmp_path),str(root)))}, check=True)
