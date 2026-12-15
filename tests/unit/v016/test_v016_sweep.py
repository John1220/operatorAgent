import pytest
from benchmarks.experiments.v016.sweep_report import selection


def test_shortlist_is_locked_before_audit():
    passes = []
    for i in range(3):
        rows = []
        for j in range(12):
            b = 90 + j if i == 0 else 110 - j
            rows.append(dict(name=str(j), source=str(j), saved=100*(1-b/100),
                             pairs=[[100,b,100-b]]*(20 if i else 2)))
        passes.append(dict(rows=rows,rank=[str(j) for j in range(12)]))
    assert selection(passes) == ['0','1']
    passes[1]['rows'][0]['source']='changed'
    with pytest.raises(ValueError):
        selection(passes)
