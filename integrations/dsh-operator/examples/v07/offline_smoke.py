"""Exercise the installed CLI/MCP on the host path with a CPU FakeBackend.

Run with the Python environment that has operator-agent and NumPy installed.
The output directory must be new. This never selects SSH or a live model.

2026-12-08：旧内层循环退役，写核回到**外层模型** —— 于是这个例子自己就是那个外层：
它准备任务、提交一份手写的核、读回判定。工具面上不再有 `operator_run`。
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import queue
import shutil
import subprocess
import sys
import threading
import time


#: 外层模型写的候选（不是本脚本生成的 —— 这正是退役后的分工）。
CANDIDATE = 'import numpy as np\ndef kernel(X):\n    return np.maximum(X, 0)\n'


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


class Client:
    def __init__(self, entry, output):
        self.entry, self.output, self.count = entry, output, 0
        self.proc = None
        # The example chooses the installed package, independently of a checkout.
        self.env = dict(os.environ)
        self.env.pop('PYTHONPATH', None)
        if any(k.startswith('OPERATOR_AGENT_S5_DEV_') for k in self.env):
            raise ValueError('run outside an inherited S5 development-service environment')
        if entry == 'mcp':
            self.stderr = (output/'mcp-stderr.log').open('w', encoding='utf-8')
            self.proc = subprocess.Popen([sys.executable, '-I', '-m', 'operator_agent.app.mcp_server'],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.stderr,
                text=True, bufsize=1, cwd=output, env=self.env)
            self.inbox = queue.Queue()
            def read():
                for line in self.proc.stdout:
                    self.inbox.put(line)
                self.inbox.put(None)
            self.reader = threading.Thread(target=read, daemon=True)
            self.reader.start()
            try:
                self.rpc('initialize', dict(protocolVersion='2024-11-05', capabilities={},
                    clientInfo=dict(name='v09-offline-example', version='1')))
                tools = self.rpc('tools/list', {})
                names = {t['name'] for t in tools['tools']}
                required = {'operator_prepare', 'operator_verify', 'operator_status'}
                if not required <= names:
                    raise RuntimeError('installed MCP server lacks required tools')
                retired = {'operator_run', 'operator_repair', 'operator_bench'} & names
                if retired:
                    raise RuntimeError('installed MCP still exposes retired tools: '+repr(sorted(retired)))
            except Exception:
                self.close()
                raise

    def rpc(self, method, params):
        self.count += 1
        request = dict(jsonrpc='2.0', id=self.count, method=method, params=params)
        self.proc.stdin.write(json.dumps(request) + '\n')
        self.proc.stdin.flush()
        end = time.monotonic() + 15
        while True:
            raw = self.inbox.get(timeout=max(.01, end-time.monotonic()))
            if raw is None:
                raise RuntimeError('MCP server exited before returning a response')
            reply = json.loads(raw)
            if reply.get('id') == self.count:
                break
        save(self.output/('rpc-%03d.json' % self.count), dict(request=request, reply=reply))
        if 'error' in reply:
            raise RuntimeError('MCP error: ' + json.dumps(reply['error']))
        return reply['result']

    def call(self, action, args):
        if self.entry == 'mcp':
            result = self.rpc('tools/call', dict(name='operator_'+action, arguments=args))
            value = json.loads(result['content'][0]['text'])
            if result.get('isError'):
                raise RuntimeError('MCP tool failed: ' + json.dumps(value))
            return value
        command = [sys.executable, '-I', '-m', 'operator_agent', action]
        for key, value in args.items():
            if key == 'shapes':
                for shape in value:
                    command.extend(['--shapes', ','.join(map(str, shape))])
            else:
                command.extend(['--'+key.replace('_', '-'), str(value)])
        response = subprocess.run(command, cwd=self.output, env=self.env,
            capture_output=True, text=True, timeout=15)
        self.count += 1
        save(self.output/('cli-%03d.json' % self.count), dict(action=action, arguments=args,
            returncode=response.returncode, stdout=response.stdout, stderr=response.stderr))
        value = json.loads(response.stdout)
        # The production CLI uses 130 for an observed cancelled terminal state.
        if response.returncode not in (0, 130):
            raise RuntimeError('CLI failed: ' + json.dumps(value))
        return value

    def close(self):
        if self.proc:
            self.proc.stdin.close()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.terminate()
                self.proc.wait(timeout=5)
            self.stderr.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--entry', choices=('cli', 'mcp'), default='cli')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    run = output/'run'
    candidate = output/'candidate.py'
    candidate.write_text(CANDIDATE, encoding='utf-8')
    client = Client(args.entry, output)
    try:
        prepared = client.call('prepare', dict(operator='relu', precision='fp32', request='relu',
            shapes=[[4, 8]], dsl='python', run_dir=str(run)))
        if not prepared.get('ok'):
            raise RuntimeError('prepare refused: '+json.dumps(prepared))
        verified = client.call('verify', dict(run_dir=str(run), code_file=str(candidate),
            backend='fake'))
        if verified.get('levels') != dict(L1=True, L2=True, L3=False):
            raise RuntimeError('unexpected fake correctness/performance result: '
                               +json.dumps(verified.get('levels')))
        context = verified.get('execution_context') or {}
        if context.get('test_only') is not True or context.get('gpu_acceptance') is not False:
            raise RuntimeError('missing test_only provenance')
        status = client.call('status', dict(run_dir=str(run)))
        save(output/'status.json', status)
        latest = status.get('latest_verification') or {}
        if latest.get('full_l2_passed') is not True:
            raise RuntimeError('the task ledger does not record a full L2 pass')
        source = Path(latest['source']).resolve()
        if run.resolve() not in source.parents:
            raise RuntimeError('result is outside its run directory')
        exported = output/'export'
        exported.mkdir()
        shutil.copyfile(output/'status.json', exported/'status.json')
        shutil.copyfile(source, exported/'code.py')
        shutil.copyfile(Path(latest['report']), exported/'report.md')
        hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(exported.iterdir())}
        save(exported/'manifest.json', dict(test_only=True, gpu_acceptance=False,
            entry=args.entry, contract_hash=verified.get('contract_hash'), files=hashes))
        print(json.dumps(dict(ok=True, phase=status.get('phase'), test_only=True,
            gpu_acceptance=False, export=str(exported)), ensure_ascii=False))
    finally:
        client.close()


if __name__ == '__main__':
    main()
