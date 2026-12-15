"""Three-way independent evaluation of the sealed DSH candidate on Qwen3."""
import argparse
import hashlib
import itertools
import json
import statistics
from pathlib import Path
from types import MethodType

import torch
import transformers
import triton

import rmsnorm as rms
from numeric_gate import compare, gate
from tolerance import compare_arrays
from qwen_baseline import measure

ARMS = ('native', 'manual', 'agent')


def agent(x, w, eps):
    assert eps == 1e-6 and x.is_contiguous()
    return kernel(x.view(-1, x.shape[-1]), w).view_as(x)


def install(norms, arm):
    def forward(self, hidden_states):
        return agent(hidden_states, self.weight, self.variance_epsilon)
    if arm == 'agent':
        for mod in norms.values():
            mod.forward = MethodType(forward, mod)
    else:
        rms.install(norms, 'fused' if arm == 'manual' else 'native')


def replay(root, manifest, frozen):
    report = {}
    for phase in ('prefill', 'decode'):
        file = root/(phase + '.pt')
        with file.open('rb') as f:
            if hashlib.file_digest(f, 'sha256').hexdigest() != manifest[phase]['sha256']:
                raise ValueError('Capture drift')
        data = torch.load(file, weights_only=True, map_location='cuda')
        names = {'model.norm'} | {f'model.layers.{i}.{suffix}' for i in range(28)
                                    for suffix in ('input_layernorm', 'post_attention_layernorm',
                                                   'self_attn.q_norm', 'self_attn.k_norm')}
        if set(data) != names:
            raise ValueError('Incomplete Qwen3 module coverage')
        for name, (x, w, eps, ref) in data.items():
            length = manifest.get('holdout', {}).get('length', 1024) if phase == 'prefill' else 1
            if x.shape[1] != length or eps != 1e-6:
                raise ValueError('Unexpected activation length or epsilon')
            if phase == 'prefill' and name in frozen:
                digest = hashlib.sha256()
                for value in (x, w):
                    digest.update(value.cpu().view(torch.int16).numpy().tobytes())
                if digest.hexdigest() != frozen[name]:
                    raise ValueError(f'Regression does not match frozen capture {name}')
                report.setdefault('verified', []).append(name)
            for fn in (rms.eager, rms.fused, agent):
                row = report.setdefault(phase, {}).setdefault(fn.__name__, dict(
                    cases=0, mismatches=0, failed=0, elements=0, max_abs=0, bad_elements=0,
                    failures={}))
                metrics = compare(ref, fn(x, w, eps), compare_arrays)
                row['cases'] += 1
                for key in ('elements', 'mismatches', 'bad_elements'):
                    row[key] += metrics[key]
                if metrics['bad_elements']:
                    row['failed'] += 1
                    row['failures'][name] = metrics['bad_elements']
                row['max_abs'] = max(row['max_abs'], metrics['max_abs'])
    return report


def forward_run(model, tokens, collect=False):
    outputs = []

    def step(tokens, cache):
        y, cache = rms.step(model, tokens, cache)
        if collect:
            outputs.append(y)
        return y.argmax(-1, keepdim=True), cache

    def decode(state):
        for _ in range(32):
            state = step(*state)
        return state

    pre, start = measure(lambda: step(tokens, None))
    dec, final = measure(lambda: decode(start))
    assert final[1].get_seq_length() == tokens.shape[1] + 32
    return torch.cat(outputs) if collect else dict(prefill=pre, decode=dec/32)


def correctness(model, tokens, norms):
    result = {}
    for arm in ARMS:
        install(norms, arm)
        y = forward_run(model, tokens, True)
        assert torch.isfinite(y).all()
        if arm == 'native':
            ref = y
        else:
            result[arm] = dict(different_logits=int((y != ref).sum()),
                               max_abs=float((y.float()-ref.float()).abs().max()),
                               different_tokens=int((y.argmax(-1) != ref.argmax(-1)).sum()))
    return result


def summary(pairs):
    result = {}
    for phase in ('prefill', 'decode'):
        rows = {arm: [p[arm][phase] for p in pairs] for arm in ARMS}
        metrics = dict(median_ms={k: statistics.median(v) for k, v in rows.items()})
        for a, b in itertools.combinations(ARMS, 2):
            gains = [100*(1-y/x) for x, y in zip(rows[a], rows[b])]
            metrics[b+'_vs_'+a] = dict(reduction_pct=statistics.median(gains),
                                       wins=sum(g > 0 for g in gains))
        result[phase] = metrics
    return result


@torch.inference_mode()
def run(args):
    from torch.nn.attention import SDPBackend, sdpa_kernel
    torch.set_num_threads(1)
    roots = {'regression': Path('.'), 'holdout': Path('holdout')}
    manifests = {k: json.loads((p/'capture.json').read_bytes()) for k, p in roots.items()}
    frozen = json.loads(args.regressions)
    if (manifests['holdout']['holdout']['length'] != (1792 if len(frozen) == 9 else 1536) or 'holdout' in manifests['regression']
            or any(manifests['holdout'][phase]['sha256'] == manifests['regression'][phase]['sha256']
                   for phase in ('prefill', 'decode'))):
        raise ValueError('Expected independent holdout data')
    regression = replay(roots['regression'], manifests['regression'], frozen)
    if set(regression.get('verified', [])) != set(frozen):
        raise ValueError('Missing frozen regression')
    report = dict(captures=manifests, numeric_gate=False, source_hash=args.digest,
                  gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                  triton=triton.__version__, transformers=transformers.__version__,
                  replay=dict(regression=regression, holdout=replay(roots['holdout'], manifests['holdout'], {})),
                  results={})
    if len(frozen) == 9:
        prior = json.loads(Path('prior/capture.json').read_bytes())
        if (prior['holdout']['length'] != 1536
                or prior['holdout']['input_sha256'] == manifests['holdout']['holdout']['input_sha256']):
            raise ValueError('Invalid previous holdout')
        manifests['prior'] = prior
        report['replay']['prior'] = replay(Path('prior'), prior, {})
    output = Path('abc.json')
    output.write_text(json.dumps(report, indent=2))
    print(report['replay'])
    model, ids, norms = rms.load(args.model)
    for n in (128, 1024, 4096):
        tokens = ids[:, :n]
        checks = correctness(model, tokens, norms)
        with sdpa_kernel(SDPBackend.MATH):
            control = correctness(model, tokens, norms)
        print(n, checks, control)
        for arm in ARMS:
            install(norms, arm)
            for _ in range(3):
                forward_run(model, tokens)
        pairs = []
        for order in list(itertools.permutations(ARMS))*2:
            pair = {}
            for arm in order:
                install(norms, arm)
                pair[arm] = forward_run(model, tokens)
            pairs.append(pair)
        report['results'][n] = dict(sdpa=checks, math_sdpa=control, summary=summary(pairs),
                                    pairs=pairs)
        print(n, summary(pairs))
        output.write_text(json.dumps(report, indent=2)+'\n')
    report['numeric_gate'] = gate(report['replay'], report['results'])
    output.write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--digest', required=True)
    parser.add_argument('--regressions', required=True)
    args = parser.parse_args()
    if hashlib.sha256(Path(__file__).with_name('candidate.py').read_bytes()).hexdigest() != args.digest:
        raise ValueError('Final source mismatch')
    from candidate import kernel
    run(args)
