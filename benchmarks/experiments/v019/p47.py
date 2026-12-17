"""Four RMSNorm windows on shared H20 with a private memory observer. No inference."""
import argparse
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from unittest.mock import patch

from benchmarks.experiments.v018 import warm
from benchmarks.experiments.v018.p1 import ROOT, read, require, sha
from operator_agent.core.run_contract import digest
from operator_agent.execute.remote_executor import SSHExecutor
from operator_agent.execute import shared_gpu as gpu
from . import p3, p4, p46, p47_devices, p47_probe

PLAN = p4.DOCS/'p47-plan.json'
TASK = 'rmsnorm'
SHAPE = [81920,2048]


def plan():
    prior = read(p46.PLAN)
    cfg = prior['controls'][TASK]
    require(read(p46.AMENDMENT)==p46.amendment() and gpu.minimum_mib(TASK)==12288
            and cfg['fixture']['shape']==SHAPE and len(cfg['fixture']['cases'])==17,
            'P4.6 runtime or threshold drift')
    return dict(schema='operator-search-p47-plan-v1', parent=digest(p46.plan()), strategy_version=3,
        model_calls=0,tokens=0,controls={TASK:cfg},windows=4,min_start_spacing_s=180,
        preflight_windows=1, preflight_samples=5, replace_failures=False,
        selection_timeout_s=120,minimum_free_mib=12288,max_util_pct=5,
        acceptance=prior['acceptance'], source='one seed and one independent ledger-selected final',
        peak_scope='primary plus all 17 L2 cases. Per-call synchronized allocator high water, no empty_cache.',
        preload='LAB_LARGE_RMS=1, require first input cache hit and 0 missing bytes in every session',
        lowering='No reduction without full-suite replication and direct near-threshold capacity evidence.',
        code={p.name:sha(p) for p in (Path(__file__),Path(p47_devices.__file__),Path(p47_probe.__file__),
                                     ROOT/'remote_scripts/runner_server.py',ROOT/'remote_scripts/run_kernel.py')})


def capture():
    return warm.CAPTURE+'\n'+Path(p47_probe.__file__).read_text()+'\ninstall(run_kernel, _INPUTS, _HERE)\n'


def deploy(work):
    with patch.object(warm,'CAPTURE',capture()):
        p46.deploy(work)


def collect(work):
    path = (work/'remote').read_text().strip()
    require(re.fullmatch('/data3/operator-work/kb-[a-f0-9]{32}',path),'Unexpected remote work directory')
    raw = subprocess.check_output(['ssh','-o','BatchMode=yes','h20',
            f'cd {path} && sha256sum runner_server.py && cat p47.jsonl'],timeout=30,text=True)
    header,lines = raw.split('\n',1)
    require(header.split()[0]==(work/'runner.sha256').read_text()==sha(
        work.parent/'.runtime-trial/remote_scripts/runner_server.py'),'Observer drift')
    with (work/'measurements.jsonl').open('x') as f:
        f.write(lines)


def execute(root):
    frozen=plan()
    require(frozen==read(PLAN),'Plan drift')
    root.mkdir(mode=0o700,parents=True)
    p3.save(root/'plan.json',frozen)
    earliest = 0
    for n in range(1,frozen['windows']+1):
        time.sleep(max(0,earliest-time.monotonic()))
        require(frozen==plan(),'Runtime changed')
        earliest=time.monotonic()+frozen['min_start_spacing_s']
        folder=root/str(n)/TASK
        info=p47_devices.select(folder,SSHExecutor(host='h20'))
        print(n,info,flush=True)
        if info['index'] is None:
            continue
        work=folder/'trial'
        with (folder/'worker.log').open('x') as out:
            proc=subprocess.run([sys.executable,'-m',__spec__.name,str(work),'--deploy'],
                                cwd=ROOT,stdout=out,stderr=subprocess.STDOUT)
        p3.save(folder/'exit.json',dict(rc=proc.returncode))
        print(n,'exit',proc.returncode,flush=True)
        if (work/'runner.sha256').exists():
            collect(work)
        require(proc.returncode==0,'Worker failure, preserve evidence')
    p3.save(root/'complete.json',dict(plan=digest(frozen)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    flags=parser.add_mutually_exclusive_group(required=True)
    for arg in ('register','execute','deploy'):
        flags.add_argument('--'+arg,action='store_true')
    args=parser.parse_args()
    os.umask(0o077)
    if args.register:
        require(not args.root.exists(),'Choose a fresh evidence directory')
        p3.save(PLAN,plan())
    elif args.deploy:
        deploy(args.root.resolve())
    else:
        execute(args.root.resolve())
