"""Offline eager PyTorch Qwen3 baseline. Use a single visible CUDA device."""
import argparse
import json
import statistics
import sys
import time
from collections import Counter

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

TEXT = "在大模型推理中，如何区分计算瓶颈和内存带宽瓶颈？请结合矩阵乘法、注意力和归一化解释。\n"


def measure(fn):
    torch.cuda.synchronize()
    start = time.perf_counter()
    result = fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) * 1000, result


def cuda_timeline(fn, steps):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    intervals = sorted((e.time_range.start, e.time_range.end) for e in prof.events()
                       if e.device_type == torch.autograd.DeviceType.CUDA)
    end = busy = 0
    for a, b in intervals:
        busy += max(0, b - max(a, end))
        end = max(end, b)
    return dict(steps=steps, events_per_step=len(intervals)/steps,
                busy_us_per_step=busy/steps, span_us_per_step=(end-intervals[0][0])/steps)


def tag_modules(model):
    # Label leaf modules only. Unmatched functional operations stay separate.
    handles = []
    for name, module in model.named_modules():
        if any(module.children()):
            continue
        label = 'module/' + name.split('.')[-1]
        def enter(mod, args, label=label):
            mod._baseline_region = torch.profiler.record_function(label)
            mod._baseline_region.__enter__()

        def leave(mod, args, output):
            mod._baseline_region.__exit__(None, None, None)
            del mod._baseline_region

        handles.extend([module.register_forward_pre_hook(enter), module.register_forward_hook(leave)])
    return handles


def profile(fn, steps):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                            torch.profiler.ProfilerActivity.CUDA],
                                record_shapes=True) as prof:
        fn()
        torch.cuda.synchronize()
    ops, shapes, kernels = Counter(), Counter(), Counter()
    counts, modules = Counter(), Counter()
    intervals = []
    for event in prof.events():
        if event.device_type == torch.autograd.DeviceType.CUDA:
            # record_function also creates synthetic CUDA ranges enclosing real kernels.
            if event.name.startswith('module/'):
                continue
            kernels[event.name] += event.device_time_total
            intervals.append((event.time_range.start, event.time_range.end))
        elif event.name.startswith('aten::') and event.self_device_time_total > 0:
            parent = event.cpu_parent
            while parent and not parent.name.startswith('module/'):
                parent = parent.cpu_parent
            modules[parent.name if parent else 'outside_leaf'] += event.self_device_time_total
            ops[event.name] += event.self_device_time_total
            key = (event.name, str(event.input_shapes))
            shapes[key] += event.self_device_time_total
            counts[key] += 1
    if not intervals or not ops:
        raise RuntimeError("No CUDA event attribution available")
    if abs(sum(kernels.values()) - sum(ops.values())) > 0.01 * sum(kernels.values()):
        raise RuntimeError("CUDA duration and ATen self attribution disagree")
    end = busy = 0
    for a, b in sorted(intervals):
        busy += max(0, b - max(a, end))
        end = max(end, b)

    def table(counter):
        total = sum(counter.values())
        return [dict(name=name, us_per_step=round(us/steps, 3), pct=round(100*us/total, 2))
                for name, us in counter.most_common()]

    return dict(steps=steps, device_events_per_step=len(intervals)/steps,
                gpu_busy_us_per_step=busy/steps, gpu_span_us_per_step=(end-min(intervals)[0])/steps,
                device_sum_us_per_step=sum(kernels.values())/steps,
                aten_self_us_per_step=sum(ops.values())/steps,
                aten=table(ops), modules=table(modules), kernels=table(kernels)[:12],
                shapes=[dict(op=k[0], inputs=k[1], calls_per_step=counts[k]/steps,
                             us_per_step=round(v/steps, 3)) for k, v in shapes.most_common(25)])


@torch.inference_mode()
def run(path):
    torch.set_num_threads(1)
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16,
                                                attn_implementation='sdpa', local_files_only=True)
    model.eval().to('cuda')
    ids = tok(TEXT * 200, return_tensors='pt', add_special_tokens=False).input_ids.cuda()
    assert ids.size(1) >= 4096
    report = dict(torch=torch.__version__, cuda=torch.version.cuda, transformers=transformers.__version__,
                  gpu=torch.cuda.get_device_name(), model=model.__class__.__name__,
                  dtype=str(model.dtype), attention=model.config._attn_implementation,
                  parameters=sum(x.numel() for x in model.parameters()), batch=1, warmups=3,
                  repeats=7, decode_steps=32, samples={})

    def step(tokens, cache=None):
        output = model(input_ids=tokens, past_key_values=cache, use_cache=True, logits_to_keep=1)
        return output.logits[:, -1].argmax(-1, keepdim=True), output.past_key_values

    def decode(state, steps):
        for _ in range(steps):
            state = step(*state)
        return state

    for length in (128, 1024, 4096):
        print('timing', length, file=sys.stderr)
        tokens = ids[:, :length]
        pre, dec = [], []
        torch.cuda.reset_peak_memory_stats()
        for i in range(10):
            a, state = measure(lambda: step(tokens))
            assert state[1].get_seq_length() == length
            b, state = measure(lambda: decode(state, 32))
            assert state[1].get_seq_length() == length + 32
            del state
            if i >= 3:
                pre.append(a)
                dec.append(b / 32)
        report['samples'][length] = dict(prefill_ms=pre, decode_ms_per_token=dec,
            median_prefill_ms=statistics.median(pre), median_decode_ms=statistics.median(dec),
            peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20)
    tokens = ids[:, :1024]
    print('profiling', file=sys.stderr)
    report['profile_length'] = tokens.size(1)
    report['cuda_prefill'] = cuda_timeline(lambda: step(tokens), 1)
    state = step(tokens)
    torch.cuda.synchronize()
    report['cuda_decode'] = cuda_timeline(lambda: decode(state, 8), 8)
    del state
    handles = tag_modules(model)
    report['prefill'] = profile(lambda: step(tokens), 1)
    state = step(tokens)
    torch.cuda.synchronize()
    report['decode'] = profile(lambda: decode(state, 4), 4)
    for handle in handles:
        handle.remove()
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model_dir')
    print(json.dumps(run(parser.parse_args().model_dir), indent=2))
