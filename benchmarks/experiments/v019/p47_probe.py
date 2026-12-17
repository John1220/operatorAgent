"""Benchmark-only observer appended to a private, warm H20 runner."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time


def process_mib(index):
    try:
        values = subprocess.check_output(['nvidia-smi','-i',str(index),
            '--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],
            stderr=subprocess.DEVNULL,timeout=3,text=True)
        row, = [line.split(',') for line in values.splitlines()
                if line.split(',')[0].strip()==str(os.getpid())]
        return int(row[1].strip())
    except (ValueError,IndexError,OSError,subprocess.SubprocessError):
        return None


def install(kernel, cache, directory):
    original = kernel.run_action
    index = kernel._SELECTED_GPU_ID
    log = Path(directory)/'p47.jsonl'
    def emit(**facts):
        with log.open('a') as f:
            f.write(json.dumps(dict(session=cache.session_id,index=index,epoch=time.time(),**facts))+'\n')

    emit(action='preload',blobs={key:len(value) for key,value in cache.blobs.items()})
    begin = cache.begin
    def traced_begin(*args,**kwargs):
        receipt = begin(*args,**kwargs)
        emit(action='begin',manifest=receipt['manifest_hash'],
             missing_bytes=sum(r['bytes'] for r in receipt['missing']))
        return receipt
    cache.begin = traced_begin

    def traced(req):
        action = req.get('action')
        if action not in ('verify','benchmark_with_baselines'):
            return original(req)
        import torch
        cuda = torch.cuda
        verify = action=='verify'
        facts = dict(action=action, source=hashlib.sha256(req['code'].encode()).hexdigest())
        if verify:
            cuda.synchronize()
            facts.update(free_before=cuda.mem_get_info()[0],before_reserved=cuda.memory_reserved())
            cuda.reset_peak_memory_stats()
        result = {}
        try:
            result = original(req)
            return result
        finally:
            if verify:
                cuda.synchronize()
                facts.update(peak_allocated=cuda.max_memory_allocated(),
                             peak_reserved=cuda.max_memory_reserved(),
                             after_reserved=cuda.memory_reserved(),free_after=cuda.mem_get_info()[0],
                             process_mib=process_mib(index),
                             allocator=cuda.get_allocator_backend())
                obs = (result.get('input_fidelity') or {}).get('observed') or {}
                facts['inputs'] = {k:v['value_digest'] for k,v in obs.items() if 'value_digest' in v}
            emit(**facts,ok=bool(result.get('success')))
    kernel.run_action = traced
