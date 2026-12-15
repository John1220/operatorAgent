"""Write a controlled backward snapshot with a row-tail gradient defect."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from operator_agent.repro.training import SNAPSHOT_SCHEMA

_FIX = '''def kernel(dY, W):
    return dY @ W
'''
_DEFECT = '''def kernel(dY, W):
    result = dY @ W
    if dY.shape[0] % 4:
        result[-1] = 0
    return result
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path, help='New directory for the demo snapshot and kernels')
    parser.add_argument('--dtype', choices=['float16', 'float32'], default='float32')
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    weight = (np.arange(1, 13).reshape(4, 3) / 4).astype(args.dtype)
    for name, rows in (('target', 5), ('control', 4)):
        inputs = (np.arange(1, 1 + rows * 3).reshape(rows, 3) / 8).astype(args.dtype)
        # For loss = sum(y ** 2) / 2, dY is the Linear output y.
        np.savez(args.out / f'{name}.npz', dY=inputs @ weight.T, W=weight)
    snapshot = dict(schema=SNAPSHOT_SCHEMA, case_id='linear-dx-row-tail', origin='controlled',
                    call_site='demo.linear.backward', step=0, rank=0, target='target.npz',
                    control='control.npz', model='demo-linear', layer='layers.0.mlp.down_proj',
                    stage='backward')
    (args.out / 'snapshot.json').write_text(json.dumps(snapshot, indent=2) + '\n', encoding='utf-8')
    (args.out / 'defect.py').write_text(_DEFECT, encoding='utf-8')
    (args.out / 'fixed.py').write_text(_FIX, encoding='utf-8')


if __name__ == '__main__':
    main()
