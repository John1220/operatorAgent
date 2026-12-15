"""Recompute the published P0 comparison and reject partial profiles."""
import json
from pathlib import Path

import pytest

from benchmarks.experiments.v013.rank import summarize

ROOT = Path(__file__).resolve().parents[3]/'docs/v013'


def test_published_ranking():
    profile = json.loads((ROOT/'profile.json').read_bytes())
    result = summarize(profile)
    assert result == json.loads((ROOT/'ranking.json').read_bytes())
    for phase in result.values():
        assert phase['agent']['ranked'][0]['group'] == 'gate+up'


@pytest.mark.parametrize('damage', ['order', 'time', 'events', 'kernel', 'timing'])
def test_reject_partial_profiles(damage):
    profile = json.loads((ROOT/'profile.json').read_bytes())
    sample = profile['profiles'][1]['decode']
    if damage == 'order':
        profile['profiles'].pop()
    elif damage == 'time':
        sample['total_us'] += 1
    elif damage == 'events':
        sample['events'] -= 1
    elif damage == 'kernel':
        next(r for r in sample['rows'] if r['kernel'] == '_rmsnorm_kernel')['kernel'] = 'unknown'
    else:
        profile['pairs'].pop()
    with pytest.raises(ValueError):
        summarize(profile)
