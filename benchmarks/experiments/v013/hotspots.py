"""Profile native and sealed DSH RMSNorm in one Qwen3 instance on H20."""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import torch
import compare_rms as compare
import qwen_baseline as baseline
import rmsnorm as rms


def profile(fn, steps):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                            torch.profiler.ProfilerActivity.CUDA],
                                record_shapes=True) as prof:
        fn()
        torch.cuda.synchronize()
    events = prof.events()
    cuda = [e for e in events if e.device_type == torch.autograd.DeviceType.CUDA
            and not e.name.startswith('module/')]
    total = sum(e.device_time_total for e in cuda)
    remaining = Counter((e.name, e.device_time_total) for e in cuda)
    times, counts = Counter(), Counter()
    for e in events:
        if e.device_type != torch.autograd.DeviceType.CPU or not e.kernels:
            continue
        parent, op, shape = e, 'direct', ''
        while parent and not parent.name.startswith('module/'):
            if op == 'direct' and parent.name.startswith('aten::'):
                op, shape = parent.name, str(parent.input_shapes)
            parent = parent.cpu_parent
        label = parent.name.split('/')[-1] if parent else 'outside_leaf'
        for k in e.kernels:
            if not remaining[k.name, k.duration]:
                continue
            remaining[k.name, k.duration] -= 1
            key = (label, op, shape, k.name)
            times[key] += k.duration
            counts[key] += 1
    for (name, duration), count in remaining.items():
        if count:
            module = 'rmsnorm' if name == '_rmsnorm_kernel' else 'unlinked'
            key = (module, 'direct', '', name)
            times[key] += duration * count
            counts[key] += count
    print('attribution', len(cuda), sum(counts.values()), total, sum(times.values()), flush=True)
    return dict(steps=steps, events=len(cuda), total_us=total/steps,
                rows=[dict(module=m, op=o, inputs=s, kernel=k, us=t/steps, calls=counts[m,o,s,k]/steps)
                      for (m,o,s,k), t in times.most_common()])


@torch.inference_mode()
def run(model_path, digest):
    if hashlib.sha256(Path('candidate.py').read_bytes()).hexdigest() != digest:
        raise ValueError('Source drift')
    from candidate import kernel
    compare.kernel = kernel
    torch.set_num_threads(1)
    model, ids, norms = rms.load(model_path)
    tokens = ids[:, :1024]
    report = dict(source_hash=digest, torch=torch.__version__, transformers=baseline.transformers.__version__,
                  gpu=torch.cuda.get_device_name(), uuid=str(torch.cuda.get_device_properties(0).uuid),
                  length=tokens.size(1), pairs=[], profiles=[])
    arms = ('native', 'agent')
    for arm in arms:
        compare.install(norms, arm)
        logits = compare.forward_run(model, tokens, True)
        if arm == 'native':
            ref = logits
        elif not torch.equal(ref.argmax(-1), logits.argmax(-1)):
            raise ValueError('Token mismatch')
        for _ in range(3):
            compare.forward_run(model, tokens)

    def prefill():
        return rms.step(model, tokens)

    def decode(state):
        for _ in range(4):
            logits, cache = state
            state = rms.step(model, logits.argmax(-1, keepdim=True), cache)

    for i in range(2):
        for j in range(4):
            pair = {}
            for arm in arms[::(-1)**j]:
                compare.install(norms, arm)
                pair[arm] = compare.forward_run(model, tokens)
            report['pairs'].append(pair)
        for arm in arms[::(-1)**i]:
            compare.install(norms, arm)
            compare.forward_run(model, tokens)
            handles = baseline.tag_modules(model)
            try:
                pre = profile(prefill, 1)
                state = prefill()
                torch.cuda.synchronize()
                dec = profile(lambda: decode(state), 4)
                del state
            finally:
                for handle in handles:
                    handle.remove()
            report['profiles'].append(dict(arm=arm, prefill=pre, decode=dec))
            Path('profile.json').write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    run(*sys.argv[1:])
