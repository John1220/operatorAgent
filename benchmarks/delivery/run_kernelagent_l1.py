"""Run the H20 KernelAgent worker with a bounded relay to the configured DSH model."""

from __future__ import annotations

import argparse
import hashlib
import json
import secrets
import shlex
import subprocess
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import yaml

from .dsh_kernelbench import ProfileLoader


MODEL = 'GLM-5.3-Flash'
MAX_CALLS = 18
MAX_TOKENS = 16384
TOTAL_TOKENS = 196608


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *_):
        return None


class ModelRelay(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_GET(self):
        self.send_response(200 if self.path == self.server.path + '/' else 404)
        self.end_headers()

    def do_POST(self):
        if self.path != self.server.path:
            self.send_error(404)
            return
        length = int(self.headers.get('Content-Length', '0'))
        if not 0 < length <= 1024 * 1024:
            self.send_error(400)
            return
        try:
            body = json.loads(self.rfile.read(length))
            if body.get('model') != MODEL or body.get('n', 1) != 1:
                self.send_error(400)
                return
            cap = min(int(body['max_tokens']), MAX_TOKENS, self.server.remaining_tokens)
            remaining_s = self.server.deadline - time.monotonic()
            if cap <= 0 or remaining_s <= 0 or self.server.calls >= MAX_CALLS:
                self.send_error(429, 'matched model budget exhausted')
                return
        except (KeyError, TypeError, ValueError):
            self.send_error(400)
            return
        self.server.calls += 1
        self.server.remaining_tokens -= cap
        call = self.server.calls
        started = time.monotonic()
        request = dict(model=MODEL, messages=body['messages'], max_tokens=cap, reasoning_effort='low',
                       temperature=body['temperature'], top_p=body['top_p'], stream=True,
                       stream_options={'include_usage': True})
        wire = urllib.request.Request(self.server.endpoint, data=json.dumps(request).encode(), headers={
            'Authorization': f'Bearer {self.server.api_key}', 'Content-Type': 'application/json',
        })
        usage = finish = None
        output = []
        status = 'completed'
        self.server.ledger.with_name('active-model-call.json').write_text(json.dumps({'call': call, 'max_tokens': cap}))
        try:
            # Match the configured DSH connection to the approved HTTPS origin.
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
            with opener.open(wire, timeout=min(500, remaining_s)) as response:
                for raw in response:
                    if not raw.startswith(b'data:'):
                        continue
                    data = raw.removeprefix(b'data:').strip()
                    if data == b'[DONE]':
                        break
                    event = json.loads(data)
                    usage = event.get('usage') or usage
                    for choice in event.get('choices') or []:
                        output.append(choice.get('delta', {}).get('content') or '')
                        finish = choice.get('finish_reason') or finish
            payload = json.dumps([{'output': ''.join(output), 'plugboard_request_id': str(call)}]).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        except (OSError, ValueError) as error:
            status = f'{type(error).__name__}:{getattr(error, "code", "")} '
            self.send_error(502, 'configured provider request failed')
        finally:
            receipt = dict(call=call, reserved_tokens=cap, usage=usage, finish=finish, status=status.strip(),
                           wall_s=round(time.monotonic() - started, 3),
                           prompt_sha256=hashlib.sha256(json.dumps(body['messages']).encode()).hexdigest(),
                           response_chars=sum(map(len, output)))
            with self.server.ledger.open('a') as stream:
                stream.write(json.dumps(receipt) + '\n')
            self.server.ledger.with_name('active-model-call.json').unlink(missing_ok=True)


def configured_provider(profile: Path, store: Path):
    entries = yaml.load(profile.read_text(), Loader=ProfileLoader)
    providers = next(row['config']['providers'] for row in entries if row.get('id') == 'llm-pi-ai')
    config = providers['chaosuan']
    if (not any(row['id'] == MODEL for row in config['models'])
            or urlsplit(config['baseURL']).hostname != 'api.scnet.cn'
            or urlsplit(config['baseURL']).scheme != 'https'):
        raise ValueError('the authorized SCNet GLM configuration is required')
    api_key = yaml.safe_load(store.read_text())['refs'][config['apiKeyEnv']]
    return config['baseURL'].rstrip('/') + '/chat/completions', api_key


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--host', default='h20')
    parser.add_argument('--remote-root', required=True)
    parser.add_argument('--kernelbench-root', required=True)
    parser.add_argument('--remote-python', default='/data3/operator-work/.venv/bin/python')
    parser.add_argument('--gpu-uuid', required=True)
    parser.add_argument('--revision', required=True)
    parser.add_argument('--profile', type=Path, default=Path.home() / '.dsh/profiles/desktop/cordis.patch.yml')
    parser.add_argument('--credentials', type=Path, default=Path.home() / '.dsh/.credentials.yaml')
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    remote = Path(args.remote_root)
    kernelbench = Path(args.kernelbench_root)
    problem = kernelbench / 'KernelBench/level1/1_Square_matrix_multiplication_.py'
    started = time.monotonic()
    with HTTPServer(('127.0.0.1', 0), ModelRelay) as server:
        server.endpoint, server.api_key = configured_provider(args.profile, args.credentials)
        server.path = '/' + secrets.token_urlsafe(24)
        server.ledger = args.output / 'model-calls.jsonl'
        server.calls = 0
        server.remaining_tokens = TOTAL_TOKENS
        server.deadline = started + 1200
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        remote_port = 35000 + secrets.randbelow(25000)
        relay_url = f'http://127.0.0.1:{remote_port}{server.path}'
        command = shlex.join([
            'env', f'PYTHONPATH={remote}:{remote}/deps:{kernelbench}/deps',
            f'CUDA_VISIBLE_DEVICES={args.gpu_uuid}', 'NVIDIA_TF32_OVERRIDE=0',
            f'LLM_RELAY_URL={relay_url}', 'LLM_RELAY_TIMEOUT_S=520', 'NO_PROXY=127.0.0.1',
            'timeout', '--kill-after=10s', '1200s', args.remote_python, str(remote / 'kernelagent_l1_worker.py'),
            '--output', str(remote / 'run'), '--problem', str(problem), '--gpu-uuid', args.gpu_uuid,
            '--revision', args.revision,
        ])
        forward = f'127.0.0.1:{remote_port}:127.0.0.1:{server.server_port}'
        try:
            with (args.output / 'kernelagent-stdout.log').open('w') as stream:
                completed = subprocess.run([
                    'ssh', '-o', 'BatchMode=yes', '-o', 'ExitOnForwardFailure=yes',
                    '-o', 'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=4', '-R', forward, args.host,
                    command,
                ], stdout=stream, stderr=subprocess.STDOUT, check=False)
        finally:
            server.shutdown()
        print(json.dumps(dict(exit_code=completed.returncode, requests=server.calls,
                              wall_s=round(time.monotonic() - started, 3))))
        return completed.returncode


if __name__ == '__main__':
    raise SystemExit(main())
