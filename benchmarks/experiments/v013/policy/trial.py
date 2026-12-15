"""H20 paired evaluation of an exact-length Qwen3 batch-one dispatch plan."""
import hashlib
import json
import sys
from pathlib import Path
from types import MethodType

from projection import compare, install, merged, pack, rms, torch, sdpa_kernel, SDPBackend
from qwen import fingerprint, LENGTHS


def configure(layers, policy, length, kernel):
    route = policy['routes'].get(str(length), {})

    def forward(self, x):
        m = x.shape[-2]
        action = None
        if x.shape[0] == 1 and m in (length, 1):
            action = route.get('decode' if m == 1 else 'prefill')
        if action == 'projection':
            return merged(self, x)
        if action == 'fusion':
            return self.down_proj(kernel(self.gate_proj(x), self.up_proj(x)))
        return type(self).forward(self, x)

    install(layers, False)
    if route:
        for layer in layers:
            layer.forward = MethodType(forward, layer)


@torch.inference_mode()
def run(path):
    policy = json.loads(Path('plan.json').read_bytes())
    gpu = str(torch.cuda.get_device_properties(0).uuid)
    if gpu != policy['gpu']:
        raise ValueError('GPU drift')
    for name, key in [('kernel.py', 'source_hash'), ('candidate.py', 'rms_sha')]:
        if hashlib.sha256(Path(name).read_bytes()).hexdigest() != policy[key]:
            raise ValueError('Source drift')
    from kernel import kernel
    from candidate import kernel as norm
    compare.kernel = norm
    torch.set_num_threads(1)
    model, ids, norms = rms.load(path)
    compare.install(norms, 'agent')
    layers = [block.mlp for block in model.model.layers]
    pack(layers, True)
    report = dict(gpu=gpu, source_hash=policy['source_hash'], rms_sha=policy['rms_sha'],
                  policy=fingerprint(policy), torch=torch.__version__, lengths={})
    for n in LENGTHS:
        tokens = ids[:, :int(n)]
        row = report['lengths'][n] = dict(pairs=[])

        def select(arm):
            if arm == 'base':
                install(layers, False)
            else:
                configure(layers, policy, int(n), kernel)

        def check():
            select('base')
            ref = compare.forward_run(model, tokens, True)
            select('candidate')
            y = compare.forward_run(model, tokens, True)
            if not torch.isfinite(ref).all() or not torch.isfinite(y).all():
                raise ValueError('Nonfinite logits')
            return dict(candidate=dict(different_tokens=int((ref.argmax(-1) != y.argmax(-1)).sum()),
                                       different_logits=int((ref != y).sum()),
                                       max_abs=float((ref.float()-y.float()).abs().max())))

        row['sdpa'] = check()
        with sdpa_kernel(SDPBackend.MATH):
            row['math'] = check()
        for arm in ('base', 'candidate'):
            select(arm)
            for _ in range(3):
                compare.forward_run(model, tokens)
        for i in range(12):
            pair = {}
            for arm in ('base', 'candidate')[::(-1)**i]:
                select(arm)
                torch.cuda.reset_peak_memory_stats()
                pair[arm] = compare.forward_run(model, tokens)
                pair[arm]['peak_mib'] = torch.cuda.max_memory_allocated()/2**20
            row['pairs'].append(pair)
        print(n, 'complete', flush=True)
    Path('trial.json').write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    run(sys.argv[1])
