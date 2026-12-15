"""H09. Feed identical reference prefixes to identify the first divergence."""
import json
from pathlib import Path
import sys

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from contextlib import nullcontext

from remote_scripts.qwen.runtime import Runtime

TEXTS = ('春天沿着山路记录不同海拔的积雪厚度和河水流速。', 'def squared(x):\n    return x ** 2\n')


def test_case(rt, tokens, steps, backend):
    n = tokens.size(1)
    cache = dict.fromkeys('ABC')
    stats = {p: dict(max_abs=0, first=None, mismatches=0) for p in ('AB', 'AC', 'BC')}
    with sdpa_kernel(SDPBackend.MATH) if backend == 'math' else nullcontext():
        for i in range(steps+1):
            logits = {}
            for arm in 'ABC':
                rt.select(arm, n)
                out = rt.model(input_ids=tokens, past_key_values=cache[arm], use_cache=True, logits_to_keep=1)
                cache[arm] = out.past_key_values
                logits[arm] = out.logits[:, -1].float()
                if cache[arm].get_seq_length() != n+i or not torch.isfinite(logits[arm]).all():
                    raise ValueError('KV length or non-finite logits')
            for key, row in stats.items():
                x,y = (logits[a] for a in key)
                row['max_abs'] = max(row['max_abs'], (x-y).abs().max().item())
                row['mismatches'] += (x != y).sum().item()
                if row['first'] is None and x.argmax() != y.argmax():
                    row['first'] = i
            tokens = logits['B'].argmax(-1, keepdim=True)
    return stats


@torch.inference_mode()
def main(path):
    plan = json.loads(Path('plan.json').read_bytes())
    if str(torch.cuda.get_device_properties(0).uuid) != plan['gpu']:
        raise ValueError('GPU mismatch')
    rt = Runtime(path, plan)
    rt.pack()
    rows = {}
    for n in (128,1024,4096):
        for j, text in enumerate(TEXTS):
            tokens = rt.tokens(text * 700)[:, :n]
            if tokens.size(1) != n:
                raise ValueError('Text too short')
            for backend in ('default','math'):
                steps = 256 if (n,j) == (1024,0) else 32
                rows[f'{n}-{j}-{backend}'] = test_case(rt,tokens,steps,backend)
                Path('numeric.json').write_text(json.dumps(rows, indent=2))


if __name__ == '__main__':
    main(sys.argv[1])
