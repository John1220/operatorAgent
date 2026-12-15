"""Independent Qwen3 activations for frozen source only. Run in installed GPU worker."""
import hashlib
import json
from pathlib import Path
import sys

import torch
from remote_scripts.qwen.runtime import Runtime


@torch.inference_mode()
def capture(path):
    policy = json.loads(Path('plan.json').read_bytes())
    if str(torch.cuda.get_device_properties(0).uuid) != policy['gpu']:
        raise ValueError('GPU mismatch')
    rt = Runtime(path, policy)
    rt.select('B', 0)
    manifest = {}
    for n, layer, text in [
        (128, 4, '石窟壁画中的矿物颜料为什么能保存上千年？'),
        (1024, 12, 'Compare sorting by a numeric key with sorting by a string key. '),
        (4096, 25, '沿河观测水位。Record the timestamp, rainfall, and river depth every hour. '),
    ]:
        ids = rt.tokens(text * 600)[:, :n]
        mlp = rt.layers[layer]
        values = []
        handles = [proj.register_forward_hook(lambda m, args, out: values.append(out.detach().cpu()))
                   for proj in (mlp.gate_proj, mlp.up_proj)]
        try:
            rt.request(ids, 1)
        finally:
            for h in handles:
                h.remove()
        if len(values) != 4:
            raise ValueError('Missing activation')
        for i, phase in enumerate(('prefill','decode')):
            name = f'swiglu-{n}-{phase}.bf16'
            with Path(name).open('xb') as f:
                for t in values[2*i:2*i+2]:
                    if (t.dtype != torch.bfloat16 or not t.is_contiguous()
                            or tuple(t.shape) != (1, n if not i else 1, 6144)):
                        raise ValueError('Invalid tensor contract')
                    t.view(torch.int16).numpy().tofile(f)
            manifest[name] = dict(layer=layer, tokens=hashlib.sha256(ids.cpu().numpy().tobytes()).hexdigest(),
                                  sha256=hashlib.sha256(Path(name).read_bytes()).hexdigest())
    Path('fresh.json').write_text(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    capture(sys.argv[1])
