"""Run a bounded grid and audit the shortlist in two new processes."""
from pathlib import Path
import subprocess
import sys
import time
import uuid

from .baseline import PYTHON, gpu_lease
from .optimize import ROOT, read, sha, write


def sweep(w, *, quick=False, causal=False):
    w.mkdir(mode=0o700)
    src=ROOT/'docs/v016/p35_candidate.py'
    assert sha(src)==read(src.parent/'p35.json')['stages'][-1]['source_hash']
    (w/'base.py').write_bytes(src.read_bytes())
    gpu, name = subprocess.check_output(['ssh','h20',
        'nvidia-smi -i 2 --query-gpu=uuid,name --format=csv,noheader'], text=True).strip().split(', ')
    if name != 'NVIDIA H20':
        raise ValueError('Unexpected GPU')
    device='GPU-'+str(uuid.UUID(gpu.removeprefix('GPU-')))
    owner=uuid.uuid4().hex
    remote='/data3/operator-work/sweep-'+owner
    subprocess.run(['ssh','h20','mkdir -m700 '+remote],check=True)
    subprocess.run(['scp','-q',w/'base.py',Path(__file__).with_name('baseline_worker.py'),
                    Path(__file__).with_name('sweep_worker.py'),'h20:'+remote+'/'],check=True)
    gpu_lease.acquire(w,owner=owner,host='h20',gpu_uuid=device,tool='attention-grid',deadline=time.time()+1500)
    release = True
    try:
        for i in range(1 if quick else 3):
            t=time.monotonic()
            with (w/f'pass{i}.json').open('w') as f:
                subprocess.run(['ssh','h20',f'cd {remote} && CUDA_VISIBLE_DEVICES={device} {PYTHON} -I sweep_worker.py {i}' + (' --causal' if causal else '')],
                               check=True,stdout=f,timeout=420)
            data=read(w/f'pass{i}.json')
            duration = time.monotonic()-t
            write(w/f'wall{i}.json',dict(seconds=duration))
            print(i,data['rank'],duration,flush=True)
            if i==0 and not quick:
                for key in data['rank'][:2]:
                    assert key.isalnum()
                    path=w/(key+'.py')
                    subprocess.run(['scp','-q','h20:'+remote+'/'+path.name,path],check=True)
                    assert sha(path)==next(r['source'] for r in data['rows'] if r['name']==key)
    except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
        release = isinstance(exc, subprocess.CalledProcessError) and exc.returncode != 255
        raise
    finally:
        if release:
            gpu_lease.release(w,owner)


if __name__=='__main__':
    sweep(Path(sys.argv[1]).resolve())
