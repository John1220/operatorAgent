"""Execute an isolated verification on H20. The network hop ends at this process."""
import json
import os
from pathlib import Path
import shutil
import sys
import uuid

ROOT = Path(__file__).resolve().parent


def main():
    sys.path.insert(0, str(ROOT))
    from operator_agent.app.mcp_server import _call_tool
    from operator_agent.execute import remote_executor
    from operator_agent.execute.backend_ownership import owned_worker_scope

    class OnDevice(remote_executor.SSHExecutor):
        # The same runner and RPC protocol, with host and runner on the same node.
        def _build_ssh_base(self):
            if self.host != 'h20' or self.work_dir != str(ROOT):
                raise ValueError('Unexpected on-device destination')
            return ['/bin/bash', '-c']

        @property
        def label(self):
            return 'H20 colocated CUDA runner'

    if sys.version_info[:2] != (3, 12):
        raise ValueError('Expected Python 3.12')
    job = json.loads((ROOT/'job.json').read_bytes())
    os.environ.update(OPERATOR_AGENT_WORKFLOW='host', OPERATOR_AGENT_REQUIRED_GPU=str(job['gpu_index']),
                      OPERATOR_AGENT_REQUIRED_GPU_UUID=job['gpu'],
                      OPERATOR_AGENT_REQUIRED_GPU_NAME='NVIDIA H20',
                      OPERATOR_AGENT_OUTPUT_DIR=str(ROOT/'output'),
                      OPERATOR_AGENT_KERNEL_DB=str(ROOT/'kernel_db.jsonl'),
                      OPERATOR_AGENT_FAILURE_DB=str(ROOT/'failure_db.jsonl'),
                      OPERATOR_AGENT_EXISTING_REMOTE_ONLY='1', OPERATOR_AGENT_INSTALLED_PY312='1',
                      REMOTE_WORK_DIR=str(ROOT), REMOTE_RUNNER_PATH=str(ROOT/'run_kernel.py'),
                      PATH=str(ROOT/'.venv/bin') + os.pathsep + os.environ['PATH'])
    remote_executor.SSHExecutor = OnDevice
    for src, dst in OnDevice(host='h20')._remote_files():
        shutil.copyfile(src, dst)

    def call(action, **fields):
        reply = _call_tool('operator_' + action, dict(run_dir=str(ROOT/'run'), **fields))
        data = json.loads(reply['content'][0]['text'])
        if reply.get('isError') or data.get('error'):
            raise RuntimeError(data.get('error', 'MCP error'))
        return data

    prepared = call('prepare', **job['declaration'], host_budget=dict(wall_clock_s=1500, max_verifications=2))
    if prepared['contract_hash'] != job['contract']:
        raise ValueError('Prepared contract drift')
    for purpose in ('explore', 'final'):
        worker = ROOT/'run'/'owned-worker'/purpose
        worker.mkdir(parents=True)
        with owned_worker_scope(worker, uuid.uuid4().hex):
            r = call('verify', code=job['source'], backend='ssh', host='h20', work_dir=str(ROOT),
                     persistent=True, timeout=480, stop_after='L2', candidate_origin='outer',
                     verification_purpose=purpose)
        print(purpose, r['levels'], flush=True)
        if r['verification_purpose'] != purpose or r['source_hash'] != job['source_hash']:
            raise ValueError('Candidate mismatch')
        if job['seed'] or r['levels'].get('L2') is not True:
            break


if __name__ == '__main__':
    main()
