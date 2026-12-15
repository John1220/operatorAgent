"""Capture the first hidden-state RMSNorm input for long-prefill timing."""
import sys
from pathlib import Path

import torch
from rmsnorm import load


@torch.inference_mode()
def export(path, destination, tokens=8192, batch=1):
    model, ids, norms = load(path)
    repeats = 1
    while ids.size(1) * repeats < tokens:
        repeats *= 2
    ids = ids.repeat(1, repeats)
    assert ids.size(1) >= tokens, (ids.size(1), tokens)
    if batch not in (1, 2):
        raise ValueError('Expected batch 1 or 2')
    used = ids[:, :tokens]
    if batch == 2:
        # Two requests with distinct token sequences, each within the model limit.
        used = torch.cat((used, used.roll(17, dims=1)), dim=0)
    assert used.size(1) == tokens
    captured = []

    def save(mod, inputs):
        x, = inputs
        assert x.shape == (batch, tokens, 2048) and x.is_contiguous()
        assert mod.variance_epsilon == 1e-6 and x.dtype == mod.weight.dtype == torch.bfloat16
        captured.append(b''.join(t.cpu().view(torch.int16).numpy().tobytes() for t in (x, mod.weight)))

    hook = norms['model.layers.0.input_layernorm'].register_forward_pre_hook(save)
    model(input_ids=used, use_cache=True, logits_to_keep=1)
    hook.remove()
    sample, = captured
    target = destination/f'{batch*tokens}x2048.bf16'
    target.write_bytes(sample)
    print('wrote', target, target.stat().st_size, 'tokens', tokens)


if __name__ == '__main__':
    count = int(sys.argv[3]) if len(sys.argv) > 3 else 8192
    export(sys.argv[1], Path(sys.argv[2]), count, int(sys.argv[4]) if len(sys.argv)>4 else 1)
