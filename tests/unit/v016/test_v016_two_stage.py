import pytest

from benchmarks.experiments.v016.two_stage import BASE, collect, rank
from benchmarks.experiments.v016.two_stage_report import compare
from benchmarks.experiments.v016.optimize import write


def test_historical_miss_and_independent_audit():
    scores = {'a': 2, 'b': 1, 'c': 4, BASE: 0, 'sdpa': 9}
    audit = dict(order=rank(scores), scores=scores)
    assert audit['order'] == ['c', 'a', 'b']
    result = compare(['a', 'b', 'c'], ['c', 'a', 'b'], audit)
    assert result['screen']['missed_pp'] == 2
    assert result['screen']['top2_hits'] == 1
    assert result['rerank']['top2_hits'] == 2
    assert not compare(['a','b'], ['a','b'], audit)['rerank']['best_in_top2']
    with pytest.raises(ValueError):
        compare(['a','b'], ['c','b'], audit)


@pytest.mark.parametrize('causal,seed', [(True,4401), (False,1640)])
def test_reject_wrong_mode_or_seed(tmp_path, causal, seed):
    write(tmp_path/'timing0.json', [dict(length=4096, causal=causal, seed=seed, repeat=8)])
    with pytest.raises(ValueError, match='workload'):
        collect(tmp_path, {}, False, [4401])
