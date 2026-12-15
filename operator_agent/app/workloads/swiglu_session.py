"""Bounded H20 development session for the Qwen elementwise DSL."""
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time

from remote_scripts.qwen.recipe import render
from .. import mcp_server as rpc


def trace(root, event):
    with (root/'ledger.jsonl').open('a') as stream:
        print(json.dumps(dict(time=time.time(), **event)), file=stream)


def verify(root, mode, recipe=None):
    cfg = json.loads((root/'job.json').read_bytes())
    if time.time() >= cfg['deadline']:
        raise ValueError('Session expired')
    sha = cfg['fixed']
    if recipe is not None:
        source = render(recipe).encode()
        sha = hashlib.sha256(source).hexdigest()
        (root/(sha+'.py')).write_bytes(source)
    trace(root, dict(mode=mode, source=sha, event='reserved'))
    command = shlex.join(['env', 'CUDA_VISIBLE_DEVICES=GPU-'+cfg['gpu'], 'HF_HUB_OFFLINE=1',
                          'TRITON_CACHE_DIR='+cfg['work']+'/jit',
                          'CUDA_CACHE_PATH='+cfg['work']+'/cuda',
                          '../env/bin/python', '-I', '-m', 'remote_scripts.qwen.swiglu', mode,
                          cfg['captures'], sha])
    proc = subprocess.run(['ssh', cfg['host'], 'cd '+shlex.quote(cfg['work'])+
                           ' && cat > recipe.json && '+command],
                          input=json.dumps(recipe), text=True, capture_output=True, timeout=150, check=True)
    row = json.loads(proc.stdout)
    if (row['gpu'] != cfg['gpu'] or row['source'] != sha or row['captures'] != cfg['captures']
            or row['mode'] != mode or len(row['cases']) != (6 if mode == 'dev' else 12)
            or row['ok'] != (all(row['cases'].values()) and all(row['negative'].values()))):
        raise ValueError('Unbound receipt')
    trace(root, dict(event='receipt', **row))
    return row


class Session:
    def __init__(self, root):
        self.root = root
        self.prepared = False
        self.passed = {}
        self.closed = False
        self.used = 0

    def call(self, name, args):
        if self.closed:
            raise ValueError('Session closed')
        if name == 'swiglu_prepare' and not self.prepared:
            (self.root/'prepared').touch(exist_ok=False)
            self.prepared = True
            trace(self.root, dict(event='prepare'))
            return dict(ready=True, attempts=2, final=1)
        if not self.prepared:
            raise ValueError('Prepare first')
        if name == 'swiglu_verify' and self.used < 2:
            self.used += 1
            row = verify(self.root, 'dev', args)
            if row['ok']:
                self.passed[row['source']] = args
            return row
        if name == 'swiglu_final' and args.get('source') in self.passed:
            self.closed = True
            row = verify(self.root, 'final', self.passed[args['source']])
            return dict(ok=row['ok'], source=row['source'], closed=True)
        raise ValueError('Budget exhausted or unverified candidate')


def serve(root):
    session = Session(root)
    props = dict(swiglu_prepare={}, swiglu_verify=dict(expr=dict(type='string'),
                 block=dict(type='integer', enum=[512,1024,2048,4096]), warps=dict(type='integer', enum=[4,8])),
                 swiglu_final=dict(source=dict(type='string')))
    tools = [dict(name=k, description=k, inputSchema=dict(type='object', properties=v,
                  required=list(v), additionalProperties=False)) for k,v in props.items()]
    for line in sys.stdin:
        msg = json.loads(line)
        if 'id' not in msg:
            continue
        if msg['method'] == 'tools/list':
            reply = rpc._jsonrpc_ok(msg['id'], dict(tools=tools))
        elif msg['method'] == 'tools/call':
            try:
                result = session.call(msg['params']['name'], msg['params'].get('arguments', {}))
            except (ValueError, OSError, SyntaxError, TypeError, subprocess.SubprocessError) as exc:
                result = dict(ok=False, error=type(exc).__name__, closed=session.closed)
            reply = rpc._jsonrpc_ok(msg['id'], rpc._text_result(result))
        else:
            reply = rpc.handle_message(msg)
            if msg['method'] == 'initialize':
                reply['result']['instructions'] = 'Use only the three swiglu tools in order.'
        print(json.dumps(reply), flush=True)


if __name__ == '__main__':
    serve(Path(sys.argv[1]))
