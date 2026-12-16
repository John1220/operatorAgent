"""Lab settings shared across arms. Keep all task decisions inside DSH."""
import json
import os
from pathlib import Path
import sys

from operator_agent.app.mcp_server import serve


def request(message, policy):
    if message.get('method') != 'tools/call':
        return message
    params = message['params']
    name = params['name']
    args = params.setdefault('arguments', {})
    if name == 'operator_prepare':
        args['host_budget'] = policy
    if name == 'operator_verify' and args.get('backend') == 'ssh':
        # Same transport and timeout for all models. No changes to target,
        # candidate, evidence, purpose, stop level, or acceptance criteria.
        args.update(persistent=True, timeout=480)
    return message


def lines(stream):
    budget = json.loads(os.environ['LAB_POLICY'])
    for row in stream:
        body = json.loads(row)
        for message in body if isinstance(body, list) else [body]:
            request(message, budget)
        yield json.dumps(body)+'\n'


class ResumeRecorder:
    """Retain just the first successful resume before the DSH presentation hook."""
    def __init__(self, stream, path):
        self.stream = stream
        self.path = Path(path)

    def write(self, line):
        if self.path is not None and 'resumed' in line:
            reply = json.loads(line)
            for message in reply if isinstance(reply, list) else [reply]:
                for block in (message.get('result') or {}).get('content', []):
                    text = block.get('text', '')
                    if not text.startswith('{') or 'resumed' not in text:
                        continue
                    data = json.loads(text)
                    if data.get('ok') and data.get('resumed') and data.get('workflow')=='host':
                        with self.path.open('x') as out:
                            out.write(text)
                        self.path = None
                        return self.stream.write(line)
        return self.stream.write(line)

    def flush(self):
        self.stream.flush()


class StatusRecorder:
    """Record host task status before DSH truncation. Never modify the RPC reply."""
    def __init__(self, stream, folder):
        self.stream = stream
        self.folder = Path(folder)
        self.count = 0

    def write(self, line):
        if 'latest_verification' in line:
            reply = json.loads(line)
            for message in reply if isinstance(reply, list) else [reply]:
                for block in (message.get('result') or {}).get('content', []):
                    text = block.get('text', '')
                    if text.startswith('{') and 'latest_verification' in text:
                        data = json.loads(text)
                        if data.get('workflow') == 'host' and 'latest_verification' in data and 'calls' in data:
                            self.count += 1
                            with (self.folder/f'status-{self.count}.json').open('x') as out:
                                out.write(text)
        return self.stream.write(line)

    def flush(self):
        self.stream.flush()


if __name__ == '__main__':
    receipt = os.environ.get('LAB_RESUME_RECEIPT')
    stream = ResumeRecorder(sys.stdout, receipt) if receipt else sys.stdout
    folder = os.environ.get('LAB_STATUS_DIR')
    serve(lines(sys.stdin), StatusRecorder(stream, folder) if folder else stream)
