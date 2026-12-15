"""Default SDPA repeated arms, independent caches, shared greedy prefixes."""
import json
from pathlib import Path
import sys

import torch
from remote_scripts.qwen.runtime import Runtime


@torch.inference_mode()
def main(path):
    plan = json.loads(Path('plan.json').read_bytes())
    if str(torch.cuda.get_device_properties(0).uuid) != plan['gpu']:
        raise ValueError('GPU mismatch')
    rt = Runtime(path, plan)
    rt.pack()
    tokens = rt.tokens('春天沿着山路记录不同海拔的积雪厚度和河水流速。'*700)[:, :1024]
    rows = {k:dict(first_diff=None, first_token=None, peak_step=None, max_abs=0, steps=0)
            for k in ('Aa','Bb','Cc','BC','bc')}
    caches = dict.fromkeys('ABCabc')
    for step in range(257):
        values = {}
        for arm in caches:
            rt.select(arm.upper(), 1024)
            out = rt.model(input_ids=tokens, past_key_values=caches[arm], use_cache=True, logits_to_keep=1)
            caches[arm] = out.past_key_values
            values[arm] = out.logits[:, -1].float()
            if not torch.isfinite(values[arm]).all():
                raise ValueError('Non-finite logits')
        for pair, row in rows.items():
            x, y = (values[k] for k in pair)
            diff = (x-y).abs().max().item()
            if diff:
                row['steps'] += 1
                if row['first_diff'] is None:
                    row['first_diff'] = step
            if diff > row['max_abs']:
                row.update(peak_step=step, max_abs=diff)
            if x.argmax() != y.argmax() and row['first_token'] is None:
                row['first_token'] = step
        tokens = values['B'].argmax(-1, keepdim=True)
    Path('drift.json').write_text(json.dumps(rows, indent=2))


if __name__ == '__main__':
    main(sys.argv[1])
