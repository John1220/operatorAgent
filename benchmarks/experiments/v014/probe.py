"""H01-H03 source pilot, staged alongside v013 policy/trial.py."""
import hashlib
import json
import sys
import subprocess
from pathlib import Path

import torch
import transformers
import triton
from projection import compare, install, pack, rms
from trial import configure
from qwen_baseline import measure


def request(model, tokens, steps):
    def step(ids, cache=None):
        logits, cache = rms.step(model, ids, cache)
        return logits.argmax(-1, keepdim=True), cache

    def decode(state):
        for _ in range(steps):
            state = step(*state)
        return state

    pre, first = measure(lambda: step(tokens))
    dec, last = measure(lambda: decode(first)) if steps else (0, first)
    assert last[0].is_cuda and last[1].get_seq_length() == tokens.size(1)+steps
    return dict(prefill=pre, decode=dec/steps if steps else None, total=pre+dec, token=int(last[0].item()))


@torch.inference_mode()
def run(path, arm='warm', length='1024'):
    policy = json.loads(Path('plan.json').read_bytes())
    device = torch.cuda.get_device_properties(0)
    assert str(device.uuid) == policy['gpu']
    for file, key in [('candidate.py','rms_sha'), ('kernel.py','source_hash')]:
        assert hashlib.sha256(Path(file).read_bytes()).hexdigest() == policy[key]
    from kernel import kernel
    from candidate import kernel as norm
    compare.kernel = norm
    torch.set_num_threads(1)
    load, (model, ids, norms) = measure(lambda: rms.load(path))
    assert ids.is_cuda and all(p.is_cuda for p in model.parameters())
    layers = [b.mlp for b in model.model.layers]
    row = dict(arm=arm, load_ms=load, pack_ms=0, gpu=str(device.uuid))
    torch.cuda.reset_peak_memory_stats()
    if arm in ('C', 'warm'):
        row['pack_ms'], _ = measure(lambda: pack(layers, True))
    row['pack_peak_mib'] = torch.cuda.max_memory_allocated()/2**20
    if arm != 'A':
        compare.install(norms, 'agent')
    if arm != 'warm':
        n = int(length)
        if arm == 'C':
            configure(layers, policy, n, kernel)
        row.update(length=n, first=request(model, ids[:, :n], 32),
                   repeat=request(model, ids[:, :n], 32),
                   peak_mib=torch.cuda.max_memory_allocated()/2**20)
        return row
    row.update(torch=torch.__version__, transformers=transformers.__version__,
               triton=triton.__version__, cuda=torch.version.cuda, device=device.name,
               policy=policy, lengths={})
    for n in (128, 1024, 4096):
        tokens = ids[:, :n]
        def select(tag):
            if tag == 'C':
                configure(layers, policy, n, kernel)
            else:
                install(layers, False)
        results = row['lengths'][n] = dict(input_sha=hashlib.sha256(tokens.cpu().numpy().tobytes()).hexdigest())
        for tag in 'BC':
            select(tag)
            for _ in range(3):
                request(model, tokens, 32)
        for steps in (32, 0, 1, 8):
            pairs = results[str(steps)] = []
            for i in range(6):
                pair = {}
                for tag in ('BX' if steps == 32 else 'BC')[::(-1)**i]:
                    select(tag)
                    pair[tag] = request(model, tokens, steps)
                pairs.append(pair)
        print(n, flush=True)
    row['driver'] = subprocess.check_output(['nvidia-smi','-i','GPU-'+row['gpu'],
        '--query-gpu=driver_version','--format=csv,noheader'], text=True).strip()
    files = {}
    for f in sorted(Path(path).iterdir()):
        if f.name in ('tokenizer.json', 'config.json', 'tokenizer_config.json') or f.suffix == '.safetensors':
            h = hashlib.sha256()
            with f.open('rb') as stream:
                for block in iter(lambda: stream.read(4*1024*1024), b''):
                    h.update(block)
            files[f.name] = h.hexdigest()
    row['model_files'] = files
    return row


if __name__ == '__main__':
    with open('pilot.jsonl','a') as f:
        print(json.dumps(run(*sys.argv[1:])), file=f)
