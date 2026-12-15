"""Run on the capture host. Export only development inputs as gate then up."""
import hashlib
import json
from pathlib import Path
import torch


def export(root, expected):
    raw = (root/'captures.json').read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError('Manifest mismatch')
    manifest = json.loads(raw)
    for n in (128,1024,4096):
        for phase in ('prefill','decode'):
            name = f'{n}-{phase}.pt'
            spec = manifest[name]
            path = root/name
            if spec['split'] != 'dev' or hashlib.sha256(path.read_bytes()).hexdigest() != spec['sha']:
                raise ValueError('Development capture mismatch')
            gate, up = torch.load(path, map_location='cpu', weights_only=True)
            with Path(f'swiglu-{n}-{phase}.bf16').open('xb') as f:
                for t in (gate, up):
                    if (t.dtype != torch.bfloat16 or not t.is_contiguous()
                            or tuple(t.shape) != (1,n if phase=='prefill' else 1,6144)):
                        raise ValueError('Unsupported activation')
                    t.view(torch.int16).numpy().tofile(f)


if __name__ == '__main__':
    import sys
    export(Path(sys.argv[1]),sys.argv[2])
