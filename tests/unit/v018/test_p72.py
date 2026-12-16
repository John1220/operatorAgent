"""Offline guards for the held-out dual defects. GPU preflight remains mandatory."""
from collections import Counter
from copy import deepcopy

import pytest

from benchmarks.experiments.v018 import p7, p71, p72
from operator_agent.app.hitl_tools import build_task
from operator_agent.core.contract import freeze_from_task


def test_held_out_pairing_and_treatment():
    config = p71.plan(dict(zip(p72.TASKS, range(3))), 'p7.2')
    old = p71.plan(dict(zip(p71.TASKS, range(3))))
    assert set(p72.TASKS).isdisjoint(p71.TASKS)
    for key in ('provider', 'model', 'effort', 'presets', 'budget', 'meter', 'tool_version'):
        assert config[key] == old[key]
    assert config['returned_model'] == 'deepseek-v4-1-flash-261214'
    assert old['returned_model'] == 'deepseek-v4-1-flash-261017'
    for task in p72.TASKS:
        arms = list(config['order'][task].values())
        assert Counter(arms[::2]) == {'manual': 2, 'auto': 2}
        assert all(a != b for a, b in zip(arms[::2], arms[1::2], strict=True))
        assert len(set(config['seeds'][task].values())) == 4
    with pytest.raises(ValueError):
        p71.plan(config['gpus'])


@pytest.mark.parametrize('task', p72.TASKS)
def test_frozen_witnesses_and_prompt(tmp_path, task):
    a, b = p72.expected_failures(task)
    checks, contracts = {}, set()
    assert a and b and not a & b
    for variant, bad in zip(p72.VARIANTS, (a | b, a, b, set()), strict=True):
        decl, source = p72.fixture(task, variant)
        compile(source, 'seed.py', 'exec')
        if task == 'layernorm':
            assert 'enable_fp_fusion=False' in source
        contract = freeze_from_task(build_task(decl))
        contracts.add(contract.hash)
        ids = {c.case_id for c in contract.correctness_suite.cases}
        assert len(ids) == p72.SIZES[task] and bad <= ids
        checks[variant] = dict(suite='frozen', purpose='explore', levels={'L1': True},
                               source=p71.code_hash(source), cache=False, device=True,
                               cases=dict(passed=len(ids-bad)), failed=dict.fromkeys(bad),
                               passed=not bad, kind='numeric' if bad else 'silent')
    assert len(contracts) == 1
    p71.validate_controls(task, checks, 'p7.2')
    for key in ('both', 'b_only'):
        changed = deepcopy(checks)
        changed[key]['failed'].popitem()
        changed[key]['cases']['passed'] += 1
        with pytest.raises(ValueError):
            p71.validate_controls(task, changed, 'p7.2')
    (tmp_path/'remote').write_text('/tmp/example')
    (tmp_path/'seed.py').write_text(p72.fixture(task)[1])
    (tmp_path/'prompt.txt').write_text(p7.prompt(tmp_path, task, material=p72.fixture))
    p71.check_prompt(tmp_path, task, 'p7.2')
    (tmp_path/'seed.py').write_text(p72.fixture(task, 'correct')[1])
    with pytest.raises(ValueError):
        p71.check_prompt(tmp_path, task, 'p7.2')


def test_receipts_require_primary_and_every_suite_case():
    from operator_agent.decide.reference_contract import check_observed, ReferenceIdentityError
    ref = p72.LAYERNORM_PY312
    receipt = check_observed(ref, ref.execution.content_dict())
    contract = dict(reference_contract=ref.content_dict(), cases=[{}])
    cases = [dict(metrics=dict(reference_receipt=receipt)) for _ in range(32)]
    metrics = dict(correctness=dict(cases=cases), reference_receipts=[receipt])
    assert p72.receipt_counts('layernorm', contract, metrics) == dict(
        reference='passed', primary_receipts=1, case_receipts=32)
    assert p72.receipt_counts('layernorm', contract, dict(reference_identity_unknown=True)) == dict(reference='unknown')
    assert p72.receipt_counts('log_softmax', {}, {}) == dict(reference='not_required')
    with pytest.raises(ValueError):
        p72.receipt_counts('layernorm', contract, dict(metrics, reference_receipts=[]))
    cases[-1]['metrics'].clear()
    with pytest.raises(ReferenceIdentityError):
        p72.receipt_counts('layernorm', contract, metrics)


def test_published_p72_usage_and_reference_coverage():
    from benchmarks.experiments.v018 import p71_analysis
    docs = p71.ROOT/'docs/v018'
    data = p71.read(docs/'p72.json')
    analysis = p71_analysis.analyze(data)
    assert analysis == p71.read(docs/'p72-analysis.json')
    assert analysis['sensitivity']['excluded'] == []
    assert analysis['overall']['n'] == analysis['overall']['paired_successes'] == 12
    assert analysis['overall']['calls_avoided'] == 5 and not analysis['overall']['repairs_avoided']
    assert analysis['receipts']['layernorm']['sessions'] == dict(
        rounds=24, device=24, required=24, verified=24, primary=24, cases=768)
    assert sum(group['sessions']['device'] for group in analysis['receipts'].values()) == 72
    for arm, tokens, calls in (('manual', 2_171_267, 77), ('auto', 1_865_278, 72)):
        group = data['totals'][arm]
        assert group['totalTokens'] == tokens and group['calls'] == group['reasoning_receipts'] == calls
        assert group['seed_reproduced'] == group['first'] == group['final'] == group['repairs'] == 12
        assert group['first_auto_notices'] == (12 if arm == 'auto' else 0)
    data['tasks']['layernorm']['1-1']['rounds'][-1]['case_receipts'] -= 1
    with pytest.raises(ValueError, match='Partial reference receipts'):
        p71_analysis.analyze(data)
