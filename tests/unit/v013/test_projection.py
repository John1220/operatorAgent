"""Check archived gate/up pairs and the independent same-input control."""
import json
from pathlib import Path

import pytest

from benchmarks.experiments.v013.projection_summary import summarize

ROOT = Path(__file__).resolve().parents[3]/'docs/v013/projection'


def read(name):
    return json.loads((ROOT/name).read_bytes())


def test_control_and_projection():
    data = read('projection.json')
    ctrl = read('control.json')
    assert data['source_hash'] == ctrl['source_hash'] == read('hybrid.json')['source_hash']
    assert data['gpu'] == ctrl['gpu'] == read('hybrid.json')['gpu']
    for sample in data['first_layer']:
        assert sample['views'] and sample['gate_equal'] and sample['up_equal'] and sample['output_equal']
        assert sample['base']['aten::mm'] == 3 and sample['packed']['aten::mm'] == 2
    for length in ('128', '1024', '4096'):
        row = ctrl['lengths'][length]
        assert row['mlp_calls'] == 28*33 and row['different_elements'] == 0
        for name in ('projection.json', 'hybrid.json'):
            observed = read(name)['lengths'][length]
            assert observed['math_sdpa']['different_logits'] == observed['sdpa']['different_tokens'] == 0


@pytest.mark.parametrize('name', ['projection.json', 'hybrid.json'])
def test_paired_summary(name):
    data = read(name)
    results = summarize(data)
    assert results['128']['exact']
    rows = data['lengths']['128']['pairs']
    rows[0]['packed']['decode'] = float('nan')
    with pytest.raises(ValueError, match='timing'):
        summarize(data)
    rows.pop()
    with pytest.raises(ValueError, match='alternating'):
        summarize(data)
