"""Select one real layer per shape, keeping remaining layers for independent replay."""
import hashlib
import json
from pathlib import Path

import torch


def export(root, output):
    manifest = json.loads((root/'capture.json').read_text())
    output.mkdir(exist_ok=False)
    for phase in ('prefill', 'decode'):
        path = root/(phase+'.pt')
        with path.open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != manifest[phase]['sha256']:
                raise ValueError('capture drift')
        data = torch.load(path, weights_only=True, map_location='cpu')
        names = ['model.layers.0.' + s for s in ('input_layernorm', 'self_attn.q_norm', 'self_attn.k_norm')]
        if phase == 'prefill':
            names.extend(['model.layers.25.input_layernorm', 'model.layers.6.self_attn.k_norm',
                          'model.layers.7.self_attn.q_norm'])
            names.extend(f'model.layers.{i}.input_layernorm' for i in (3, 11, 12))
            names.extend(f'model.layers.{i}.post_attention_layernorm' for i in (5, 15, 18))
        for name in names:
            x, w, eps, _ = data[name]
            assert eps == 1e-6 and x.dtype == w.dtype == torch.bfloat16
            assert x.is_contiguous() and w.is_contiguous() and w.shape == x.shape[-1:]
            rows, width = x.numel() // x.shape[-1], x.shape[-1]
            stem = f'{rows}x{width}' if name.startswith('model.layers.0.') else name
            target = output/f'{stem}.bf16'
            target.write_bytes(b''.join(t.view(torch.int16).numpy().tobytes() for t in (x, w)))
            print(phase, name, target, target.stat().st_size)


if __name__ == '__main__':
    import sys
    export(Path(sys.argv[1]), Path(sys.argv[2]))
