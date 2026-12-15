"""H12. Exercise installed controllers and private CUDA runners on Python 3.12."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess

from benchmarks.experiments.misc.gpu_interrupt_recovery import AcceptanceSSH, trial, write

MODES = ('cancel', 'timeout', 'disconnect')
RESUME = """
import json, sys
from operator_agent.app.host_workflow import resume
from operator_agent.execute.host_task_budget import HostTaskBudget, HostTaskBudgetError
from operator_agent.core.run_contract import code_hash
from pathlib import Path
run = Path(sys.argv[1])
r = resume(run)
if sys.argv[2] == 'timeout':
    if r['phase'] != 'exhausted' or r['stop_reason'] != 'exploration_exhausted_without_correct_candidate':
        raise RuntimeError('Expected exhausted exploration')
    try:
        HostTaskBudget(run, r['contract_hash']).reserve(code_hash((run.parent/'candidate.py').read_text()))
    except HostTaskBudgetError as error:
        if error.code != 'host_verification_budget':
            raise
    else:
        raise RuntimeError('Spent final reserve on exploration')
second = resume(run)
for key in ('task_id', 'reserved', 'remaining_verifications', 'unfinished'):
    if r['host_task'][key] != second['host_task'][key]:
        raise RuntimeError('Resume changed budget')
if r['host_task']['reserved'] != 1 or r['host_task']['unfinished'] or (run/'gpu-lease.json').exists():
    raise RuntimeError('Unexpected reservation or lease')
print(json.dumps(dict(phase=r['phase'], reason=r['stop_reason'], next_action=r['next_action'],
                      reserved=r['host_task']['reserved'], remaining=r['host_task']['remaining_verifications'])))
"""


def run(root, control, python, host, gpu, modes):
    root = root.resolve()
    root.mkdir(parents=True)
    identity = subprocess.check_output(
        ['ssh', host, f'nvidia-smi -i {gpu} --query-gpu=uuid --format=csv,noheader'],
        text=True, timeout=20).strip()
    backend = AcceptanceSSH(host=host, timeout=120)
    backend.runtime = python
    backend.create_scratch()
    remote = backend.scratch
    write(root/'scratch.json', dict(path=remote, gpu=identity))
    env = dict(os.environ, ACCEPTANCE_INSTALLED_PYTHON=str(control.absolute()),
               REMOTE_WORK_DIR=remote, REMOTE_RUNNER_PATH=remote+'/run_kernel.py',
               OPERATOR_AGENT_INSTALLED_PY312='1', OPERATOR_AGENT_REQUIRED_GPU=str(gpu),
               OPERATOR_AGENT_REQUIRED_GPU_UUID=identity, OPERATOR_AGENT_REQUIRED_GPU_NAME='NVIDIA H20')
    try:
        create = shlex.join([python, '-I', '-m', 'venv', '--system-site-packages', '.venv'])
        subprocess.run(['ssh', host, f'cd {remote} && {create}'], check=True, timeout=45)
        for mode in modes:
            for tag in (mode, 'normal-after-'+mode):
                row = trial(root, tag, backend, env, gpu, identity, mode=mode if tag == mode else None,
                            limits=('--max-verifications', '2') if tag == 'timeout' else ())
                print(tag, row['accepted'], row['errors'], flush=True)
                if not row['accepted']:
                    raise RuntimeError('Unconfirmed recovery')
                state = subprocess.check_output(
                    [control.absolute(), '-I', '-c', RESUME, root/tag/'run', tag],
                    env=env, cwd=root, timeout=30)
                write(root/tag/'resume.json', json.loads(state))
    finally:
        write(root/'cleanup.json', backend.cleanup())


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--control', type=Path, required=True)
    parser.add_argument('--python', required=True)
    parser.add_argument('--host', default='h20')
    parser.add_argument('--gpu', type=int, default=2)
    parser.add_argument('--modes', nargs='+', choices=MODES, default=MODES)
    run(**vars(parser.parse_args()))
