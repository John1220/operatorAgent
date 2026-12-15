import copy

import pytest

from benchmarks.experiments.v016.baseline_report import timing


def test_alternating_timing_and_drift():
    rows = [dict(order='BAAB' if i % 2 else 'ABBA',
                 us=[4, 1, 3, 4] if i % 2 else [1, 4, 4, 3],
                 sdpa_us=2, triton_us=4, ratio=0.5) for i in range(20)]
    case = dict(rounds=rows, repeat=8, max_abs=0)
    assert timing(case)['ratio'] == 0.5
    for change in (dict(order='BAAB'), dict(us=[0, 4, 4, 4]), dict(ratio=2)):
        bad = copy.deepcopy(case)
        bad['rounds'][0].update(change)
        with pytest.raises(ValueError):
            timing(bad)
    rows.pop()
    with pytest.raises(ValueError):
        timing(case)
