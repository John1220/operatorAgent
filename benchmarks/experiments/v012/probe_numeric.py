"""Is the Agent kernel's difference from PyTorch path-driven or data-driven?

Run on the card, next to `rmsnorm.py`, the 1024-token prefill/decode captures
(`prefill.pt` / `decode.pt`) and the sealed candidate under test as `candidate.py`.
Writes `numeric-scan.json` in the working directory.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rmsnorm as rms
from candidate import kernel


def agent(x, w, eps):
    return kernel(x.view(-1, x.shape[-1]), w).view_as(x)


def compare(name, x, w, eps, ref):
    with torch.no_grad():
        y = agent(x, w, eps)
    diff = (y.float() - ref.float()).abs()
    flat = diff.reshape(-1)
    index = int(flat.argmax())
    value = float(ref.reshape(-1)[index].float())
    worst = float(flat[index])
    bad = int((y != ref).sum())
    return dict(name=name, shape=tuple(x.shape), elements=int(y.numel()), mismatches=bad,
                max_abs=worst, ref_at_worst=value,
                rel_at_worst=worst / (abs(value) + 1e-8),
                ref_absmax=float(ref.float().abs().max()))


def main():
    rows = []
    raw = np.frombuffer(Path('cases-32768/32768x2048.bf16').read_bytes(), dtype='<i2')
    count = 32768 * 2048
    x = torch.from_numpy(raw[:count].reshape(32768, 2048).copy()).view(torch.bfloat16).cuda()
    w = torch.from_numpy(raw[count:].copy()).view(torch.bfloat16).cuda()
    with torch.no_grad():
        reference = rms.eager(x, w, 1e-6)
    rows.append(compare('capture-32768x2048', x, w, 1e-6, reference))
    del x, w, reference
    torch.cuda.empty_cache()

    for phase in ('prefill', 'decode'):
        data = torch.load(phase + '.pt', weights_only=True, map_location='cuda')
        assert len(data) == 113
        for name, (px, pw, eps, ref) in data.items():
            rows.append(compare(f'{phase}:{name}', px, pw, eps, ref))
            if rows[-1]['mismatches']:
                print('MISMATCH', rows[-1], flush=True)

    for row in rows:
        if row['mismatches'] or row['name'].startswith('capture') or 'layers.0.' in row['name']:
            print(row, flush=True)
    total = dict(modules=len(rows), mismatching=sum(r['mismatches'] > 0 for r in rows),
                 elements=sum(r['elements'] for r in rows),
                 mismatches=sum(r['mismatches'] for r in rows))
    print('TOTAL', total, flush=True)
    worst = max(rows, key=lambda r: r['max_abs'])
    print('WORST', worst, flush=True)
    Path('numeric-scan.json').write_text(json.dumps(
        dict(total=total, worst=worst, modules=rows), ensure_ascii=False, indent=2) + '\n')


if __name__ == '__main__':
    main()
