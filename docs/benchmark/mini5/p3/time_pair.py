import sys,torch,statistics,json,itertools,os
sys.path.insert(0,os.getcwd())
import parent,armA,armB
m,n,k=map(int,sys.argv[1:])
torch.set_float32_matmul_precision('highest')
torch.manual_seed(42)
a,b=torch.rand(m,k,device='cuda'),torch.rand(k,n,device='cuda')
ref=a@b
f={'P':parent.kernel,'A':armA.kernel,'B':armB.kernel,'E':torch.matmul}
for fn in f.values():
 torch.testing.assert_close(fn(a,b),ref,atol=1e-4,rtol=1e-4)
 for _ in range(10):fn(a,b)
torch.cuda.synchronize()
rows=[]
for order in itertools.permutations(f):
 row={}
 for key in order:
  events=[torch.cuda.Event(enable_timing=True) for _ in range(6)]
  events[0].record()
  for event in events[1:]:
   out=f[key](a,b)
   event.record()
  events[-1].synchronize()
  row[key]=statistics.median(x.elapsed_time(y) for x,y in zip(events,events[1:]))
 rows.append(row)
print(json.dumps(rows))
