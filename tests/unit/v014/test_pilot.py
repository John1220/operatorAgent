import json
from pathlib import Path

import pytest

from benchmarks.experiments.v014.summary import summarize


def samples():
    root = Path(__file__).resolve().parents[3]/'docs/v014/pilot'
    return [[json.loads(line) for line in (root/(name+'.jsonl')).read_text().splitlines()]
            for name in ('first','second','cache')]


def test_pilot():
    data = summarize(*samples())
    for n in ('1024','4096'):
        assert all(w['noise']['prefill']['valid'] for w in data[n]['windows'])
    for row in data.values():
        assert not all(w['noise']['decode']['valid'] for w in row['windows'])


@pytest.mark.parametrize('damage', ['missing', 'gpu', 'token', 'order'])
def test_bad_pilot(damage):
    a,b,c = samples()
    if damage == 'missing':
        a.pop()
    elif damage == 'gpu':
        b[0]['gpu'] = 'other'
    elif damage == 'token':
        c[0]['first']['token'] = -1
    else:
        a[0]['lengths']['128']['32'].reverse()
    with pytest.raises(ValueError):
        summarize(a,b,c)
