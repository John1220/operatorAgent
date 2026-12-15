"""One-factor variants of the sealed P3.5 kernel."""
import json
from pathlib import Path
import argparse

from benchmarks.kernelbench.run import ROOT, sha

EDITS = {'stages3': ('num_stages=2', 'num_stages=3'),
         'n64': ('BLOCK_N = 128', 'BLOCK_N = 64')}


def variants():
    src = ROOT/'docs/v016/p35_candidate.py'
    if sha(src) != json.loads((src.parent/'p35.json').read_text())['stages'][-1]['source_hash']:
        raise ValueError('P3.5 drift')
    base = src.read_text()
    for name, (old, new) in EDITS.items():
        if base.count(old) != 1:
            raise ValueError('Ambiguous edit')
        yield name, base.replace(old, new)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    args = p.parse_args()
    for name, code in variants():
        (args.root/(name+'.py')).write_text(code)
