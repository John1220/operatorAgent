"""DSH experiment queue. Submit source only, wait for separately reviewed H20 results."""
import hashlib
import json
import sys
import time
from pathlib import Path

from operator_agent.app import mcp_server as rpc


def submit(root, code):
    digest = hashlib.sha256(code.encode()).hexdigest()
    folder = root/digest
    folder.mkdir(exist_ok=True)
    if not (folder/'kernel.py').exists():
        (folder/'kernel.py').write_text(code)
    for _ in range(600):
        path = folder/'result.json'
        if path.exists():
            data = json.loads(path.read_bytes())
            if data['source_hash'] != digest:
                raise ValueError('source mismatch')
            return data
        time.sleep(1)
    return dict(error='review timed out')


def run(root):
    tool = dict(name='swiglu_verify', description='Submit complete Triton Python source for H20 development replay',
                inputSchema=dict(type='object', properties=dict(code=dict(type='string')), required=['code']))
    for line in sys.stdin:
        msg = json.loads(line)
        if 'id' not in msg:
            continue
        method = msg.get('method')
        if method == 'tools/list':
            reply = rpc._jsonrpc_ok(msg['id'], dict(tools=[tool]))
        elif method == 'tools/call' and msg['params']['name'] == tool['name']:
            data = submit(root, msg['params']['arguments']['code'])
            reply = rpc._jsonrpc_ok(msg['id'], rpc._text_result(data))
        elif method in ('ping', 'initialize'):
            reply = rpc.handle_message(msg)
            if method == 'initialize':
                reply['result']['instructions'] = 'Use swiglu_verify only. Wait for actual measurements.'
        else:
            reply = rpc._jsonrpc_err(msg['id'], -32601, 'Unknown method')
        print(json.dumps(reply), flush=True)


if __name__ == '__main__':
    run(Path(sys.argv[1]))
