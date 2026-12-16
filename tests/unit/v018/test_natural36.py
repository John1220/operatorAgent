"""The supplemental block must not replace any failed session in the cost ledger."""
import json

import pytest

from benchmarks.experiments.v018 import attention36, natural35, natural36, study


def test_repair_crossover_shares_provider_and_budget_but_not_tool_version():
    gpus = dict(softmax=0, matmul=5, fused=4, attention=3)
    before, now = natural35.plan(gpus), natural36.plan(gpus)
    assert (before['tool_version'], now['tool_version']) == (35, 36)
    assert {k for k in now if k != 'start' and before[k] != now[k]} == {'manifest','preset','tool_version'}
    with pytest.raises(ValueError, match='Contract 35'):
        natural35.check_runtime(before)


def test_no_extra_campaign_without_three_missing_device_records(tmp_path, monkeypatch):
    config = natural36.plan(dict(softmax=0, matmul=5, fused=4, attention=3))
    (tmp_path/'setup.json').write_text(json.dumps(config))
    rows = {a: dict(final=False, rounds=[dict(kind='no_device')]) for a in study.MODES}
    rows['compact']['rounds'][-1]['kind'] = 'numeric'
    monkeypatch.setattr(attention36, 'block', lambda *a: rows)
    with pytest.raises(ValueError, match='wholly affected'):
        attention36.execute(tmp_path, 5)
    assert not (tmp_path/'attention-supplement').exists()


def test_sensitivity_and_total_dispatches_do_not_change_the_main_crossover(monkeypatch):
    primary = dict(tasks={task: {key: dict(mode=arm, cost=2 if key.startswith('2-') else 1)
                                 for key, arm in study.sequence(task)}
                          for task in study.TASKS})
    extra = {'2-'+arm: dict(mode=arm, cost=4) for arm in study.MODES}
    monkeypatch.setattr(natural36, 'group', lambda rows: (len(rows), sum(x['cost'] for x in rows)))
    comparison = attention36.compare(primary, extra)
    for arm in study.MODES:
        assert comparison['all_attempts'][arm] == (9, 16)
        assert comparison['sensitivity_with_alternate_attention_block'][arm] == (8, 14)
        assert primary['tasks']['attention']['2-'+arm]['cost'] == 2
