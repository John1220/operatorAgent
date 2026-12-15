"""Recheck archived DSH choice, held-out cases and paired timing."""
import hashlib
import json
from pathlib import Path

import pytest

from benchmarks.experiments.v013.swiglu.summary import summarize


@pytest.fixture
def evidence():
    return json.loads((Path(__file__).resolve().parents[3]/'docs/v013/swiglu/evidence.json').read_bytes())


def test_replay_and_arms(evidence):
    dev = {k for k,v in evidence['captures'].items() if v['layer'] == 0}
    assert len(dev) == 6 and len(evidence['captures']) == 8
    for trial in evidence['trials']:
        assert set(trial['verification']['cases']) == dev
        assert hashlib.sha256(trial['code'].encode()).hexdigest() == trial['verification']['source_hash']
    assert evidence['selected'] == evidence['trials'][0]['verification']['source_hash']
    assert evidence['selected'] == evidence['final']['source_hash'] == evidence['model']['source_hash']
    assert evidence['model']['gpu'] == evidence['final']['gpu']
    assert set(evidence['final']['cases']) == set(evidence['captures'])
    assert all(c['bad_elements'] == 0 for c in evidence['final']['cases'].values())
    assert summarize(evidence['model']) == evidence['summary']


@pytest.mark.parametrize('key', ['missing', 'order', 'invalid'])
def test_crossover_rejects_drift(evidence, key):
    model = evidence['model']
    pairs = model['lengths']['128']['pairs']
    if key == 'missing':
        pairs.pop()
    elif key == 'order':
        pairs.reverse()
    else:
        pairs[0]['base']['decode'] = float('nan')
    with pytest.raises(ValueError):
        summarize(model)


def test_bad_ncu_csv_is_rejected_before_archive(tmp_path):
    from benchmarks.experiments.v013.swiglu.summary import counters

    header = '"ID","Kernel Name","dram__bytes_read.sum","dram__bytes_write.sum","lts__t_bytes.sum"\n'
    units = '"","","byte","byte","byte"\n'
    (tmp_path/'base.csv').write_text(header + units +
        '"0","silu_kernel(...)","1","2","3"\n"1","MulFunctor<float>","1","2","3"\n')
    (tmp_path/'fusion.csv').write_text(header + units + '"0","unrelated","1","2","3"\n')
    with pytest.raises(ValueError, match='Unexpected NCU kernel'):
        counters(tmp_path)
