"""P7.1 invariants, without provider, remote card or private credentials."""
from collections import Counter
from copy import deepcopy

import pytest

from benchmarks.experiments.v018 import p7, p71
from operator_agent.app.hitl_tools import build_task
from operator_agent.core.contract import freeze_from_task


def test_order_and_presets_isolate_evidence_delivery():
    plan = p71.plan(dict(fused=4, attention=0, softmax=2))
    assert plan['effort'] == 'low' and plan['budget'] == p71.study.policy()
    for t in p71.TASKS:
        arms = list(plan['order'][t].values())
        assert Counter(arms) == {'auto': 4, 'manual': 4}
        assert Counter(arms[::2]) == {'auto': 2, 'manual': 2}
        assert all(a != b for a, b in zip(arms[::2], arms[1::2]))
    manual, auto = map(p71.preset, p71.ARMS)
    assert manual.replace('if (action === "repair") return decision;\n    ', '') == auto
    assert 'The preset can fetch repair evidence automatically.' not in auto
    assert 'if (action === "repair") return decision;' not in auto
    assert 'automatic' not in auto.split('const persona = `')[1].split('`;')[0]
    with pytest.raises(ValueError):
        p71.plan(dict(fused=1, attention=1, softmax=3))


@pytest.mark.parametrize('task', p71.TASKS)
def test_control_sources_and_task_prompt(tmp_path, task):
    sources, contracts = set(), set()
    for v in p71.VARIANTS:
        decl, source = p71.fixture(task, v)
        compile(source, 'seed.py', 'exec')
        contract = freeze_from_task(build_task(decl))
        contracts.add(contract.hash)
        assert len(contract.correctness_suite.cases) == p71.SIZES[task]
        sources.add(source)
    assert len(sources) == 4 and len(contracts) == 1
    (tmp_path/'remote').write_text('/tmp/example')
    (tmp_path/'seed.py').write_text(p71.fixture(task)[1])
    prompt = p7.prompt(tmp_path, task, material=p71.fixture)
    (tmp_path/'prompt.txt').write_text(prompt)
    p71.check_prompt(tmp_path, task)
    (tmp_path/'seed.py').write_text(p71.fixture(task, 'layout_only')[1])
    with pytest.raises(ValueError):
        p71.check_prompt(tmp_path, task)


def test_independent_failures_and_correct_control_required():
    task = 'attention'
    failures = ['s4096-causal-strided', 's1537-nocausal']
    checks = {}
    for variant, bad in zip(p71.VARIANTS, [failures, failures[:1], failures[1:], []]):
        checks[variant] = dict(suite='frozen', purpose='explore', levels={'L1':True},
                               source=p71.code_hash(p71.fixture(task, variant)[1]), cache=False,
                               device=True, cases=dict(passed=9-len(bad)), failed=dict.fromkeys(bad),
                               passed=not bad, kind='numeric' if bad else 'silent')
    p71.validate_controls(task, checks)
    for variant, patch in [('both', {'cache':True}), ('layout_only', {'device':False}),
                           ('tail_only', {'failed':{failures[0]:0}}), ('correct', {'passed':False})]:
        bad = deepcopy(checks)
        bad[variant].update(patch)
        with pytest.raises(ValueError):
            p71.validate_controls(task, bad)


def test_evidence_before_first_fix_excludes_later_reads():
    steps = [dict(tools=[x], totalTokens=10) for x in
             ('prepare', 'context/generate', 'verify/explore', 'verify', 'context/repair', 'verify')]
    row = dict(steps=steps, seed_reproduced=True, injected=None)
    assert p71.repair_steps(row) == dict(first_manual_read=False, first_auto_notice=False, after_seed_tokens=30)
    steps.insert(3, dict(tools=['context/repair'], totalTokens=7))
    assert p71.repair_steps(dict(row, injected=4)) == dict(
        first_manual_read=True, first_auto_notice=True, after_seed_tokens=37)
    assert p71.repair_steps(dict(row, seed_reproduced=False))['first_auto_notice'] is None


def test_published_p71_rebuilds_and_retains_original_non_delivery():
    from benchmarks.experiments.v018 import p71_analysis
    docs = p71.ROOT/'docs/v018'
    data = p71.read(docs/'p71.json')
    analysis = p71_analysis.analyze(data)
    assert analysis == p71.read(docs/'p71-analysis.json')
    assert analysis['sensitivity']['excluded'] == ['attention/2']
    assert analysis['overall']['n'] == 12 and analysis['sensitivity']['paired']['n'] == 11
    assert analysis['overall']['first_gained'] == 3 and not analysis['overall']['first_lost']
    assert sum(x['n'] for x in analysis['paired_success_by_auto_request_count'].values()) == 11
    assert sum(t['totalTokens'] for t in data['totals'].values()) == 4_743_084
    for a,total in data['totals'].items():
        assert total['first_auto_notices'] == (12 if a=='auto' else 0)
        assert total['reasoning_receipts'] == total['calls']
    original = data['tasks']['attention']['2-2']
    check = p71.read(docs/'p71-recheck.json')['attention/2-2/3']
    assert not original['final'] and original['rounds'][-1]['kind'] == 'no_device'
    assert check['check']['source'] == original['rounds'][-1]['source']
    assert check['check']['passed'] and not check['check']['cache']


def test_manual_contamination_is_not_a_valid_comparison():
    from benchmarks.experiments.v018 import p71_analysis
    data = p71.read(p71.ROOT/'docs/v018/p71.json')
    data['tasks']['softmax']['1-1']['repair_facts'][0]['automatic'] = 1
    with pytest.raises(ValueError, match='Automatic evidence'):
        p71_analysis.analyze(data)
