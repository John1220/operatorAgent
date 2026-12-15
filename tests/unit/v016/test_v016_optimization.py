import json

import pytest

from benchmarks.experiments.v016.proposal import parse, prompt


def test_optimization_prompt_uses_measured_facts_only():
    opt = dict(decision=dict(action='design_experiment'), bottleneck=dict(binding='compute'),
               experiment_history=['hidden'])
    prof = dict(launches=[dict(resource_limits_blocks_per_sm={'registers': 1}, warps_pct=12.49)],
                hardware={'experiments': []}, unrelated='hidden')
    perf = dict(median_time_ms=1., speedup_vs_baseline=.9)
    text = prompt('code',opt,perf,prof)
    assert 'hidden' not in text and '12.49' in text and text.endswith('code')
    opt['decision']['action'] = 'final_selection'
    with pytest.raises(ValueError):
        prompt('code',opt,perf,prof)


def test_only_model_edit_is_applied_and_prediction_must_be_valid():
    row = dict(hypothesis='test',change='change',metric='warps_pct',direction='increase',
               edits=[['x=1','x=2']])
    assert parse('x=1',json.dumps(row)) == (row,'x=2')
    for change in (dict(metric='unknown'),dict(direction='same'),dict(edits=[['x=1','x=1']])):
        with pytest.raises(ValueError):
            parse('x=1',json.dumps(dict(row, **change)))
