import json
from types import SimpleNamespace

import pytest

from operator_agent.app import parameter_tuning as tuning
from benchmarks.experiments.v016.tuned import Attention, DEFAULT, GRID, specialize
from benchmarks.experiments.v016.optimize import ROOT


def test_exhaustive_split_tie_and_no_gain():
    def measure(mode, keys, stage):
        assert stage == 'full'
        return dict.fromkeys(keys, 2 if mode == 'x' else 0.5)
    results = tuning.search({'b': 2, 'a': 1}, ['x','y'], measure)
    assert results['x']['winner'] == 'a'
    assert results['y']['winner'] is None


def test_screen_only_eliminates():
    def measure(mode, keys, stage):
        if stage == 'screen':
            return {'a': 8, 'b': -5, 'c': -6}
        assert keys == ('a','b')
        return {'a': 3, 'b': 5}
    result = tuning.search(dict.fromkeys('abc'), ['m'], measure, exhaustive_limit=2)
    assert result['m']['winner'] == 'b'


@pytest.mark.parametrize('scores', [{}, {'x': float('nan')}, {'x': True}, {'x': 100}, {'y': 5}])
def test_refuse_bad_batch(scores):
    with pytest.raises(ValueError):
        tuning.search({'x': 1}, ['m'], lambda *_: scores)


def test_large_space_fails_before_timing():
    with pytest.raises(ValueError):
        tuning.search({'x': 1, 'y': 2}, ['m'], None, max_configs=1)


def test_flash_grid_and_dispatch():
    parent = (ROOT/'docs/v016/p35_candidate.py').read_text()
    assert specialize(parent, DEFAULT, DEFAULT) == parent
    assert len({specialize(parent, v, v) for v in GRID.values()}) == 12
    code = Attention().build_candidate(parent, dict(causal=(64,64,4,2), noncausal=(128,128,8,3)))
    assert 'num_stages=(2 if causal else 3)' in code
    assert 'BLOCK_N = (64 if causal else 128)' in code
    compile(code, '<dispatch>', 'exec')


def test_host_selection_and_replay(tmp_path, monkeypatch):
    host = tuning.host
    parent = 'parent'
    key = 'a'*32
    exp = dict(id=key, parent_source_hash=host.code_hash(parent), parent_verification_round=1,
               status='planned')
    monkeypatch.setattr(host, 'prepared_task', lambda _: (tmp_path, None, SimpleNamespace(hash='x')))
    monkeypatch.setattr(host, '_verification_materials',
                        lambda *_: (parent, dict(levels={'L2': True}), None))
    monkeypatch.setattr(host, 'context', lambda *a, **kw: dict(context=dict(optimization=dict(
        experiment=exp, decision=dict(action='design_experiment')))))
    adapter = SimpleNamespace(measure=lambda *_: {'a': 5}, build_candidate=lambda *_: 'child')
    decision, path = tuning.tune(tmp_path, 1, {'a': 1}, ['x'], adapter, hypothesis='x', change='y')
    event = tmp_path/'experiments'/(key+'.json')
    event.parent.mkdir()
    event.write_text(json.dumps(exp))

    def submit(candidate, experiment_id):
        assert experiment_id == key and candidate == path
        digest = host.code_hash(candidate.read_text())
        event.write_text(json.dumps(dict(exp, status='verified', child_source_hash=digest,
                                         child_verification_round=2)))
        return dict(source_hash=digest, round=2)

    assert tuning.verify_selection(tmp_path, decision, submit)['round'] == 2
    with pytest.raises(ValueError):
        tuning.verify_selection(tmp_path, decision, submit)


def test_py312_attention_runtime_is_indivisible(monkeypatch):
    from dataclasses import replace
    from operator_agent.decide.reference_contract import (
        ATTENTION_PY312, ATTENTION_REFERENCE, ReferenceIdentityError, as_reference, check_observed)
    from operator_agent.app.hitl_tools import build_task
    from operator_agent.core.contract import freeze_from_task

    original = ATTENTION_REFERENCE.execution
    new = ATTENTION_PY312.execution
    assert replace(ATTENTION_PY312, execution=original) == ATTENTION_REFERENCE
    assert as_reference(ATTENTION_PY312) == ATTENTION_PY312
    mixed = replace(new, native_libraries=new.native_libraries[:2]+original.native_libraries[2:])
    with pytest.raises(ReferenceIdentityError):
        as_reference(replace(ATTENTION_PY312, execution=mixed))
    with pytest.raises(ReferenceIdentityError):
        check_observed(ATTENTION_PY312, original.content_dict())
    decl = json.loads((ROOT/'benchmarks/repro/attention_causal_20261109/case.json').read_text())['declaration']
    decl['attention_tail'] = True
    monkeypatch.delenv('OPERATOR_AGENT_INSTALLED_PY312', raising=False)
    old = freeze_from_task(build_task(decl))
    monkeypatch.setenv('OPERATOR_AGENT_INSTALLED_PY312', '1')
    current = freeze_from_task(build_task(decl))
    assert current.hash != old.hash
    assert current.reference_contract == ATTENTION_PY312
    assert old.reference_contract == ATTENTION_REFERENCE
    assert current.correctness_suite == old.correctness_suite


def test_degraded_candidate_cannot_be_current_best():
    host = tuning.host
    parent = dict.fromkeys(host._COMPARABLE_FIELDS, 'same')
    parent.update(measurement_validity='valid', measurement_can_persist=True, median_time_ms=1.)
    child = dict(parent, measurement_validity='degraded', median_time_ms=0.9)
    result = host._l3_comparison(
        dict(parent_verification_round=1, parent_source_hash='parent'),
        [dict(id=1, source_hash='parent', performance=parent),
         dict(id=2, source_hash='child', performance=child)], dict(round=2))
    assert not result['is_current_best']
    assert result['parent_delta_pct'] is None
    assert result['parent_reasons'] == ['measurement_ineligible']


def test_audit_parent_without_exploration_and_rollback():
    from benchmarks.experiments.v016.tuned_report import expected_rounds
    decision = dict(parent_hash='p', source_hash='p', changed=False)
    assert expected_rounds(decision, dict(status='observed'), 'p') == ['p','p']
    with pytest.raises(ValueError):
        expected_rounds(decision, dict(status='verified'), 'p')
    decision.update(changed=True, source_hash='c')
    event = dict(status='verified', child_source_hash='c', child_verification_round=2)
    assert expected_rounds(decision, event, 'p') == ['p','c','p']
    assert expected_rounds(decision, event, 'c') == ['p','c','c']


def test_paired_audit_rejects_swapped_code(tmp_path):
    from benchmarks.experiments.v016.tuned_report import check_sources, sha
    path = tmp_path/'base.py'
    path.write_text('original')
    digest = sha(path)
    (tmp_path/'identity').write_text(digest+'  base.py\n')
    check_sources(tmp_path, dict(base=digest))
    path.write_text('different')
    with pytest.raises(ValueError):
        check_sources(tmp_path, dict(base=digest))
