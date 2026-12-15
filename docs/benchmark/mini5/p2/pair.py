"""Same-input alternating CUDA event benchmark, modules already verified independently."""
import sys,json,statistics as stats,torch,os
sys.path.insert(0,os.getcwd())
import parent,child
m,n,k=map(int,sys.argv[1:])
torch.manual_seed(42)
torch.set_float32_matmul_precision('highest')
a=torch.rand(m,k,device='cuda')
b=torch.rand(k,n,device='cuda')
fns={'parent':parent.kernel,'child':child.kernel,'eager':torch.matmul}
ref=a@b
for f in fns.values():
 torch.testing.assert_close(f(a,b),ref,rtol=1e-4,atol=1e-4)
 for _ in range(10): f(a,b)
torch.cuda.synchronize()
rows=[]
for j in range(20):
 row={}
 for name in (list(fns) if j%2==0 else list(fns)[::-1]):
  ev=[torch.cuda.Event(enable_timing=True) for _ in range(6)]
  ev[0].record()
  for e in ev[1:]:
   out=fns[name](a,b)
   e.record()
  ev[-1].synchronize()
  row[name]=stats.median([s.elapsed_time(t) for s,t in zip(ev,ev[1:])])
 rows.append(row)
ratio=[r['parent']/r['child'] for r in rows]
print(json.dumps(dict(shape=[m,n,k],medians={k:stats.median(r[k] for r in rows) for k in fns},wins=sum(r>1 for r in ratio),ratio=stats.median(ratio),rows=rows)))
