"""Fixed P4.3 H20 grid. One isolated process per timing pass."""
import hashlib
import importlib.util
import itertools
import json
from pathlib import Path
import statistics
import sys
import time

import torch
from torch.nn.functional import scaled_dot_product_attention as sdpa


def load(name):
    spec = importlib.util.spec_from_file_location(name, name+'.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def variant(m,n,w,s):
    name = f'm{m}n{n}w{w}s{s}'
    src = Path('base.py').read_text()
    for key, val in [('BLOCK_M = 128',m),('BLOCK_N = 128',n),('num_warps=8',w),('num_stages=2',s)]:
        assert src.count(key) == 1
        src = src.replace(key, key[:key.index('=')+1]+(' ' if ' ' in key else '')+str(val))
    Path(name+'.py').write_text(src)
    return name,src


def sample(n,c,stress=False):
    q,k,v = [torch.randn((1,16,n,128),device='cuda',dtype=torch.float16) for _ in range(3)]
    if stress:
        q.fill_(4)
        k.fill_(-4)
        v.fill_(1)
    return dict(Q=q,K=k,V=v,causal=c), sdpa(q,k,v,is_causal=c)


def bench(base,fn,inputs,count):
    for _ in range(10):
        base(**inputs)
        fn(**inputs)
    rows = []
    for i in range(count):
        order = 'ABBA' if i%2 == 0 else 'BAAB'
        times = [timer.batch(lambda: (base if k=='A' else fn)(**inputs),8) for k in order]
        a,b = [sum(t for t,k in zip(times,order) if k==x)/2 for x in 'AB']
        rows.append([a,b,100*(1-b/a)])
    return rows


@torch.inference_mode()
def main(index, causal=False):
    start = time.monotonic()
    torch.manual_seed(1643+index)
    tests = [sample(4096,causal),sample(1000,True),sample(1537,False),sample(1025,False,True)]
    base = load('base').kernel
    timer.batch(lambda:base(**tests[0][0]),10)
    grid = list(itertools.product([(64,64),(128,64),(128,128)],(4,8),(2,3)))
    if index%2:
        grid.reverse()
    rows = []
    for (m,n),w,s in grid:
        name,src = variant(m,n,w,s)
        row = dict(name=name,source=hashlib.sha256(src.encode()).hexdigest())
        rows.append(row)
        t = time.monotonic()
        module = load(name)
        jit = module._attn_fwd
        class Record:
            def __getitem__(self, grid):
                def launch(*args,**kwargs):
                    binary = jit[grid](*args,**kwargs)
                    row.setdefault('resources',dict(regs=binary.n_regs,spills=binary.n_spills,
                                                    shared=binary.metadata.shared))
                return launch
        module._attn_fwd = Record()
        try:
            for inputs,ref in tests:
                torch.testing.assert_close(module.kernel(**inputs),ref,atol=3e-4,rtol=1e-2)
        except Exception as exc:
            row['error'] = str(exc)[:280]
            continue
        module._attn_fwd = jit
        row['check_s'] = time.monotonic()-t
        t = time.monotonic()
        pairs = bench(base,module.kernel,tests[0][0],2 if index==0 else 20)
        row.update(pairs=pairs,saved=statistics.median(x[2] for x in pairs),timing_s=time.monotonic()-t)
    ranked = sorted((r for r in rows if 'saved' in r and r['name']!='m128n128w8s2'
                     and (index or r['saved']>=-5)),key=lambda r:-r['saved'])
    print(json.dumps(dict(causal=causal,rows=rows,rank=[r['name'] for r in ranked],elapsed=time.monotonic()-start)))


if __name__ == '__main__':
    timer=load('baseline_worker')
    main(int(sys.argv[1]), '--causal' in sys.argv)
