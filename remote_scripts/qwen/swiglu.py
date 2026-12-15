"""H05/H06. Seal both projected inputs before development and replay separately."""
import json
import sys
from pathlib import Path

import torch

from .runtime import Runtime, activation, digest


@torch.inference_mode()
def capture(model, plan):
    rt = Runtime(model, plan)
    rt.select('B', 0)
    manifest = {}
    specs = [(n, 0, rt.ids, 'dev') for n in (128, 1024, 4096)]
    specs.append((1792, 19, rt.ids, 'regression'))
    for n, layer, text in [(384, 7, '蜂鸟在迁徙途中如何选择停靠地点？'),
                           (1536, 23, 'Explain how a database index speeds up a range query. ')]:
        specs.append((n, layer, rt.tokens(text*400), 'holdout'))
    for n, layer, ids, split in specs:
        mlp = rt.layers[layer]
        tensors = []
        handles = [p.register_forward_hook(lambda m, args, out: tensors.append(out.detach().cpu()))
                   for p in (mlp.gate_proj, mlp.up_proj)]
        try:
            rt.request(ids[:, :n], 1)
        finally:
            for h in handles:
                h.remove()
        if len(tensors) != 4:
            raise ValueError('Missing projections')
        for i, phase in enumerate(('prefill', 'decode')):
            name = f'{n}-{phase}.pt'
            pair = tuple(tensors[2*i:2*i+2])
            if any(x.shape != (1, n if i == 0 else 1, 6144) for x in pair):
                raise ValueError('Bad capture')
            torch.save(pair, name)
            manifest[name] = dict(sha=digest(name), split=split, layer=layer)
    Path('captures.json').write_text(json.dumps(manifest, sort_keys=True))


def read(name, sha):
    if digest(name) != sha:
        raise ValueError('Changed capture')
    return torch.load(name, weights_only=True, map_location='cuda')


def identical(ref, y):
    return (y.shape == ref.shape and y.device == ref.device and y.dtype == ref.dtype
            and bool(torch.isfinite(y).all()) and torch.equal(ref, y))


def negative(g, u):
    ref = torch.nn.functional.silu(g)*u
    wrong = (torch.nn.functional.silu(g.float())*u.float()).bfloat16()
    results = dict(swapped=not identical(ref, activation(u, g)),
                   rounding=not identical(ref, wrong),
                   nan=not identical(ref, torch.full_like(ref, float('nan'))))
    for name, fn in [('layout', lambda: activation(g[..., ::2], u[..., ::2])),
                     ('shape', lambda: activation(g, u[..., :-1])),
                     ('capture', lambda: read('128-prefill.pt', '0'*64))]:
        try:
            fn()
        except ValueError:
            results[name] = True
        else:
            results[name] = False
    return results


@torch.inference_mode()
def verify(mode, manifest_sha, source_sha):
    if digest('captures.json') != manifest_sha:
        raise ValueError('Manifest drift')
    fn = activation
    if source_sha != digest(Path(__file__).with_name('kernel.py')):
        from .recipe import compile_candidate
        fn = compile_candidate(json.loads(Path('recipe.json').read_bytes()), source_sha)
    cases = {}
    for name, spec in json.loads(Path('captures.json').read_bytes()).items():
        if mode == 'dev' and spec['split'] != 'dev':
            continue
        g, u = read(name, spec['sha'])
        ref = torch.nn.functional.silu(g)*u
        out = fn(g, u)
        cases[name] = identical(ref, out) and identical(ref, torch.nn.functional.silu(g)*u)
    ok = len(cases) == (6 if mode == 'dev' else 12) and all(cases.values())
    negative_cases = negative(*read('128-prefill.pt', json.loads(Path('captures.json').read_bytes())[
        '128-prefill.pt']['sha'])) if mode == 'final' else {}
    return dict(ok=ok and all(negative_cases.values()), cases=cases, negative=negative_cases,
                source=source_sha, captures=manifest_sha, mode=mode,
                gpu=str(torch.cuda.get_device_properties(0).uuid))


if __name__ == '__main__':
    plan = json.loads(Path('plan.json').read_bytes())
    if str(torch.cuda.get_device_properties(0).uuid) != plan['gpu']:
        raise ValueError('GPU drift')
    if sys.argv[1] == 'capture':
        capture(sys.argv[2], plan)
    else:
        print(json.dumps(verify(*sys.argv[1:])))
