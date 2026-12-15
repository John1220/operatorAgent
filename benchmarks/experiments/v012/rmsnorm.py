"""Qwen3 BF16 RMSNorm experiment. Run capture, replay and compare in separate processes."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics

import torch
import triton
import triton.language as tl


def load(path):
    from qwen_baseline import TEXT, AutoModelForCausalLM, AutoTokenizer
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm

    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16,
                                                attn_implementation='sdpa', local_files_only=True)
    model.eval().to('cuda')
    ids = tok(TEXT * 200, return_tensors='pt', add_special_tokens=False).input_ids.cuda()
    norms = {n: m for n, m in model.named_modules() if isinstance(m, Qwen3RMSNorm)}
    assert len(norms) == 113 and ids.size(1) >= 4096
    return model, ids, norms


def step(model, tokens, cache=None):
    out = model(input_ids=tokens, past_key_values=cache, use_cache=True, logits_to_keep=1)
    return out.logits[:, -1], out.past_key_values


def capture(path, *, holdout=0):
    model, ids, norms = load(path)
    if holdout:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        text = ''.join(f'第{i}次记录，气温为{(i*7)%31}度。How far does a train travel in {i+1} minutes?\n'
                       for i in range(100))
        if holdout == 1792:
            text = ''.join(f'船只在第{i}号港口停靠，装载{i*i+15}箱水果。Compute the average weight in kilograms.\n'
                           for i in range(100))
        ids = tok(text, return_tensors='pt', add_special_tokens=False).input_ids.cuda()
        if holdout not in (1536, 1792) or ids.size(1) < holdout:
            raise ValueError('Holdout prompt too short')
    samples = {}
    handles = []

    def save(name, module, inputs, output):
        x, = inputs
        assert x.is_contiguous() and x.dtype == torch.bfloat16
        samples[name] = (x.cpu(), module.weight.cpu(), module.variance_epsilon, output.cpu())

    for name, mod in norms.items():
        handles.append(mod.register_forward_hook(lambda m, a, o, n=name: save(n, m, a, o)))
    report = {}
    tokens, cache = ids[:, :(holdout or 1024)], None
    if holdout:
        report['holdout'] = dict(length=tokens.size(1), input_sha256=hashlib.sha256(
            tokens.cpu().numpy().tobytes()).hexdigest())
    for phase in ('prefill', 'decode'):
        samples.clear()
        logits, cache = step(model, tokens, cache)
        tokens = logits.argmax(-1, keepdim=True)
        assert samples.keys() == norms.keys()
        file = Path(phase + '.pt')
        torch.save(samples, file)
        report[phase] = dict(samples=len(samples), sha256=hashlib.file_digest(
            file.open('rb'), 'sha256').hexdigest(), bytes=file.stat().st_size)
        print(phase, report[phase])
    for handle in handles:
        handle.remove()
    return report


@triton.jit
def _rms(X, W, Y, EPS: tl.constexpr, N: tl.constexpr, ROWS: tl.constexpr, PREFILL: tl.constexpr):
    cols = tl.arange(0, N)
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    ix = rows[:, None] * N + cols[None, :]
    x = tl.load(X + ix).to(tl.float32)
    if N == 2048 and PREFILL:
        # Match the eager FP32 mean's four vector lanes and accumulation order.
        acc = tl.zeros((128,), dtype=tl.float32)
        for i in tl.static_range(16):
            part = tl.load(X + tl.program_id(0) * N + 128 * i + tl.arange(0, 128)).to(tl.float32)
            acc += part * part
        even, odd = tl.split(tl.reshape(acc, (32, 2, 2)))
        a, c = tl.split(even)
        b, d = tl.split(odd)
        squared = tl.sum(((a + b) + c) + d, axis=0, keep_dims=True)
    elif N == 2048:
        # Single-token reduction uses 512 vectors. Combine upper and lower
        # halves down to one warp, then use its descending shuffle reduction.
        even, odd = tl.split(tl.reshape(x * x, (512, 2, 2)))
        a, c = tl.split(even)
        b, d = tl.split(odd)
        s0 = ((a + b) + c) + d
        a1, b1 = tl.split(tl.trans(tl.reshape(s0, (2, 256))))
        a2, b2 = tl.split(tl.trans(tl.reshape(a1 + b1, (2, 128))))
        a3, b3 = tl.split(tl.trans(tl.reshape(a2 + b2, (2, 64))))
        a4, b4 = tl.split(tl.trans(tl.reshape(a3 + b3, (2, 32))))
        squared = tl.sum(a4 + b4, axis=0, keep_dims=True)
    else:
        squared = tl.sum(x * x, axis=1)
    inv = tl.rsqrt(squared / N + EPS)
    # Qwen rounds the normalized activation before applying the BF16 scale.
    y = (x * inv[:, None]).to(tl.bfloat16)
    w = tl.load(W + cols)
    tl.store(Y + ix, y * w[None, :])


def fused(x, w, eps):
    n = x.shape[-1]
    if (n not in (128, 2048) or not x.is_contiguous() or not w.is_contiguous()
            or x.dtype != torch.bfloat16 or w.dtype != x.dtype or w.shape != (n,)
            or x.device != w.device or not x.is_cuda or not x.numel()):
        raise ValueError('Expected contiguous Qwen3 BF16 activations and scale')
    count = x.numel() // n
    rows = 4 if n == 128 and count >= 128 and count % 4 == 0 else 1
    y = torch.empty_like(x)
    _rms[(count // rows,)](x, w, y, eps, n, rows, count >= 16, num_warps=rows)
    return y


def eager(x, w, eps):
    v = x.float()
    return w * (v * torch.rsqrt(v.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype)


def bench(fn, args):
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(100):
        fn(*args)
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 10


def replay():
    manifest = json.loads(Path('capture.json').read_text())
    results = {}
    for phase in ('prefill', 'decode'):
        file = Path(phase + '.pt')
        with file.open('rb') as f:
            assert hashlib.file_digest(f, 'sha256').hexdigest() == manifest[phase]['sha256']
        data = torch.load(file, weights_only=True, map_location='cuda')
        groups, examples = {}, {}
        for name, (x, w, eps, ref) in data.items():
            args = (x, w, eps)
            assert torch.equal(eager(*args), ref)
            y = fused(*args)
            diff = (y.float() - ref.float()).abs()
            key = str(list(x.shape))
            examples.setdefault(key, args)
            row = groups.setdefault(key, dict(stride=x.stride(), eps=eps, calls=0, numel=0,
                                               mismatches=0, max_abs=0, failed=0))
            row['calls'] += 1
            row['numel'] += x.numel()
            row['mismatches'] += (diff != 0).sum().item()
            row['max_abs'] = max(row['max_abs'], diff.max().item())
            row['failed'] += int(not torch.allclose(y.float(), ref.float(), rtol=0.02, atol=0.001))
        for key, args in examples.items():
            for fn in (eager, fused):
                bench(fn, args)
            timings = {f.__name__: [] for f in (eager, fused)}
            for i in range(8):
                for fn in ((eager, fused) if i % 2 == 0 else (fused, eager)):
                    timings[fn.__name__].append(bench(fn, args))
            groups[key]['median_us'] = {k: statistics.median(v) for k, v in timings.items()}
            print(phase, key, groups[key])
        results[phase] = groups
    return results


def optimized_forward(self, hidden_states):
    return fused(hidden_states, self.weight, self.variance_epsilon)


def install(norms, arm):
    from types import MethodType

    for module in norms.values():
        if arm == 'fused':
            module.forward = MethodType(optimized_forward, module)
        else:
            module.__dict__.pop('forward', None)


def validate(path):
    """Untimed checks for repeatability and local errors on identical activations."""
    from torch.nn.attention import SDPBackend, sdpa_kernel

    model, ids, norms = load(path)
    report = {}

    def generate(length):
        tokens, cache, logits = ids[:, :length], None, []
        for _ in range(33):
            values, cache = step(model, tokens, cache)
            tokens = values.argmax(-1, keepdim=True)
            logits.append(values)
        result = torch.cat(logits)
        assert torch.isfinite(result).all()
        return result

    def delta(a, b):
        return dict(different_tokens=int((a.argmax(-1) != b.argmax(-1)).sum()),
                    different_logits=int((a != b).sum()), max_abs=float((a - b).abs().max()))

    for length in (128, 1024, 4096):
        checks = []
        def check(mod, args, output):
            actual = fused(args[0], mod.weight, mod.variance_epsilon)
            checks.append((actual != output).count_nonzero())

        hooks = [m.register_forward_hook(check) for m in norms.values()]
        generate(length)
        for hook in hooks:
            hook.remove()
        assert len(checks) == 33 * len(norms)
        result = dict(local_checks=len(checks), local_mismatches=int(torch.stack(checks).sum()))
        native = generate(length)
        result['native_repeat'] = [delta(native, generate(length)) for _ in range(2)]
        install(norms, 'fused')
        result['native_vs_fused'] = delta(native, generate(length))
        install(norms, 'native')
        # Isolate RMSNorm from SDPA backend effects. Not used for timing.
        with sdpa_kernel(SDPBackend.MATH):
            ref = generate(length)
            install(norms, 'fused')
            result['math_sdpa'] = delta(ref, generate(length))
            install(norms, 'native')
        report[length] = result
        print(length, result)
    return report


def compare(path):
    from qwen_baseline import measure

    replay_data = json.loads(Path('replay.json').read_text())
    if any(item['failed'] for groups in replay_data.values() for item in groups.values()):
        raise ValueError('Independent replay failed')
    model, ids, norms = load(path)

    def generate(tokens, inspect=False):
        logits = []

        def next_token(inputs, cache):
            values, cache = step(model, inputs, cache)
            if inspect:
                logits.append(values)
            return values.argmax(-1, keepdim=True), cache

        def decode(state):
            for _ in range(32):
                state = next_token(*state)
            return state

        pre, initial = measure(lambda: next_token(tokens, None))
        dec, final = measure(lambda: decode(initial))
        assert final[1].get_seq_length() == tokens.size(1) + 32
        if inspect:
            return torch.cat(logits)
        return dict(prefill_ms=pre, decode_ms=dec / 32)

    report = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, triton=triton.__version__,
                  norms=len(norms), steps=32, warmups=3, results={})
    arms = ['native', 'fused']
    for length in (128, 1024, 4096):
        tokens = ids[:, :length]
        outputs = []
        for arm in arms:
            install(norms, arm)
            outputs.append(generate(tokens, True))
            for _ in range(3):
                generate(tokens)
        base, opt = outputs
        checks = dict(logits_shape=list(base.shape), different_logits=int((base != opt).sum()),
                      max_abs=float((base.float() - opt.float()).abs().max()),
                      different_tokens=int((base.argmax(-1) != opt.argmax(-1)).sum()))
        print(length, checks)
        assert torch.isfinite(opt).all() and torch.isfinite(base).all()
        pairs = []
        for i in range(10):
            pair = {}
            for arm in (arms if i % 2 == 0 else arms[::-1]):
                install(norms, arm)
                pair[arm] = generate(tokens)
            pairs.append(pair)
        summary = {}
        for phase in ('prefill_ms', 'decode_ms'):
            a, b = [[p[k][phase] for p in pairs] for k in arms]
            summary[phase] = dict(native=statistics.median(a), fused=statistics.median(b),
                                  paired_reduction_pct=statistics.median(
                                      100 * (1-y/x) for x, y in zip(a, b)),
                                  wins=sum(y < x for x, y in zip(a, b)))
        print(length, summary)
        report['results'][length] = dict(checks=checks, summary=summary, pairs=pairs)
    install(norms, 'native')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['capture', 'replay', 'compare', 'validate'])
    parser.add_argument('--model')
    args = parser.parse_args()
    torch.set_num_threads(1)
    with torch.inference_mode():
        if args.mode == 'replay':
            result = replay()
        elif args.model:
            result = {'capture': capture, 'compare': compare, 'validate': validate}[args.mode](args.model)
        else:
            parser.error('--model is required for capture, compare and validate')
    Path(args.mode + '.json').write_text(json.dumps(result, indent=2) + '\n')
