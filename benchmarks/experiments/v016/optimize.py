"""Bounded P4.2 attention experiment. Source and host receipts only."""
import argparse
import json
import os
from pathlib import Path

from benchmarks.kernelbench.run import ROOT, call, remote, sha


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False))


def environment(w):
    os.environ.update(OPERATOR_AGENT_WORKFLOW='host', OPERATOR_AGENT_OUTPUT_DIR=str(w/'output'),
                      OPERATOR_AGENT_KERNEL_DB=str(w/'kernel_db.jsonl'),
                      OPERATOR_AGENT_FAILURE_DB=str(w/'failure_db.jsonl'))


def verify(w, src, name, **kwargs):
    result = call(w, 'verify', backend='ssh', host='h20', work_dir=(w/'remote').read_text(),
                  persistent=True, timeout=600, candidate_origin='outer', code_file=str(src),
                  verification_purpose='final' if name == 'final' else 'explore', **kwargs)
    write(w/name, result)
    print(name, result['round'], result['levels'], flush=True)
    if result['source_hash'] != sha(src):
        raise ValueError('Source drift')
    return result


def capture(w, result):
    n = result['round']
    profile = call(w, 'profile', verification_round=n, host='h20', backend='ssh',
                   work_dir=(w/'remote').read_text(), metric_group='extended', kind='ncu', timeout=300)
    write(w/f'profile{n}.json', profile)
    print('profile', n, profile.get('status'), flush=True)


def start(w):
    w.mkdir(mode=0o700)
    environment(w)
    parent = ROOT/'docs/v016/p35_candidate.py'
    evidence = read(ROOT/'docs/v016/p35.json')['stages'][-1]
    if sha(parent) != evidence['source_hash']:
        raise ValueError('Unexpected parent')
    src = w/'base.py'
    src.write_bytes(parent.read_bytes())
    _, gpu = remote.setup('h20', w)
    write(w/'summary.json', dict(gpu=gpu))
    decl = read(ROOT/'benchmarks/repro/attention_causal_20261109/case.json')['declaration']
    prepared = call(w, 'prepare', **decl, attention_tail=True,
                    host_budget=dict(wall_clock_s=4800, max_verifications=4, attention_experiments=True))
    expected = ('20bf4971df9590006cc8ed8390f3f952fd91cd3e72953b109f69b118757dfdda'
                if os.environ.get('OPERATOR_AGENT_INSTALLED_PY312') == '1' else evidence['contract_hash'])
    if prepared['contract_hash'] != expected:
        raise ValueError('Different suite')
    result = verify(w, src, 'base')
    if result['levels']['L2']:
        capture(w, result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    start(parser.parse_args().root.resolve())
