"""Five-arm Qwen3 crossover, keeping RMSNorm fixed across all arms."""
import json
import sys
from pathlib import Path
from types import MethodType

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from projection import adaptive, F, compare, install, pack, rms
from replay import digest

ARMS = ['base', 'projection', 'fusion', 'both', 'selective']


def choose(layers, arm, kernel):
    if arm in ('base', 'projection'):
        install(layers, arm == 'projection', hybrid=True)
        return

    def forward(self, x):
        if arm == 'selective' and x.shape[-2] < 1024:
            return adaptive(self, x)
        if arm == 'both' and x.shape[-2] == 1:
            gate, up = F.linear(x, self.packed).chunk(2, dim=-1)
        else:
            gate, up = self.gate_proj(x), self.up_proj(x)
        return self.down_proj(kernel(gate, up))

    for layer in layers:
        layer.forward = MethodType(forward, layer)


@torch.inference_mode()
def run(path, rms_sha, sha):
    if digest('candidate.py') != rms_sha or digest('kernel.py') != sha:
        raise ValueError('Source drift')
    from candidate import kernel as norm
    from kernel import kernel
    compare.kernel = norm
    torch.set_num_threads(1)
    model, ids, norms = rms.load(path)
    compare.install(norms, 'agent')
    layers = [b.mlp for b in model.model.layers]
    pack(layers, True)
    report = dict(source_hash=sha, rms_sha=rms_sha, gpu=str(torch.cuda.get_device_properties(0).uuid),
                  torch=torch.__version__, lengths={})
    for n in (128, 1024, 4096):
        tokens = ids[:, :n]
        row = report['lengths'][n] = dict(pairs=[])

        def check():
            result = {}
            for arm in ARMS:
                choose(layers, arm, kernel)
                y = compare.forward_run(model, tokens, True)
                if not torch.isfinite(y).all():
                    raise ValueError('Nonfinite logits')
                if arm == 'base':
                    ref = y
                else:
                    result[arm] = dict(different_tokens=int((y.argmax(-1) != ref.argmax(-1)).sum()),
                                       different_logits=int((y != ref).sum()),
                                       max_abs=float((y.float()-ref.float()).abs().max()))
            return result

        row['sdpa'] = check()
        with sdpa_kernel(SDPBackend.MATH):
            row['math'] = check()
        for arm in ARMS:
            choose(layers, arm, kernel)
            for _ in range(3):
                compare.forward_run(model, tokens)
        for i in range(5):
            order = ARMS[i:] + ARMS[:i]
            for seq in (order, order[::-1]):
                pair = {}
                for arm in seq:
                    choose(layers, arm, kernel)
                    torch.cuda.reset_peak_memory_stats()
                    pair[arm] = compare.forward_run(model, tokens)
                    pair[arm]['peak_mib'] = torch.cuda.max_memory_allocated()/2**20
                row['pairs'].append(pair)
        print(n, 'completed', flush=True)
        Path('model.json').write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    run(*sys.argv[1:])
