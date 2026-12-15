"""Production supervisor/worker tests. Local fake HTTP only, no model or GPU."""
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

# 进程/截止/取消时序敏感: 并行运行时抖动, 用 -m serial 单独串行跑。
pytestmark = pytest.mark.serial

from operator_agent.app import hitl_tools as ht
from operator_agent.core import task_journal
from operator_agent.execute.task_budget import TaskBudgetConfig, snapshot
from operator_agent.execute.llm_budget import ProductionLLMCallBudget


class Server:
    def __init__(self, replies, delay=0):
        self.calls = []
        outer = self
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                outer.calls.append(body)
                time.sleep(delay)
                content = replies[min(len(outer.calls)-1, len(replies)-1)]
                data = json.dumps(dict(choices=[dict(message=dict(content=content), finish_reason='stop')],
                    usage=dict(prompt_tokens=10, completion_tokens=10, total_tokens=20))).encode()
                try:
                    self.send_response(200)
                    self.send_header('Content-Length', str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                except (BrokenPipeError, ConnectionResetError):
                    pass
            def log_message(self, *a):
                pass
        self.server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.server.daemon_threads = True

    def __enter__(self):
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *a):
        self.server.shutdown()
        self.server.server_close()


def launch(tmp_path, monkeypatch, server, **budget):
    monkeypatch.setenv('LLM_BASE_URL', f'http://127.0.0.1:{server.server.server_port}/v1')
    monkeypatch.setenv('LLM_MODEL', 'local-budget-fixture')
    monkeypatch.setenv('LLM_API_KEY', 'synthetic-budget-fixture-key')
    run = tmp_path/'run'
    response = ht.run_autonomous(dict(operator='matmul', precision='fp32', request='matmul fp32', dsl='python',
        shapes=[[8, 8, 8]], min_speedup=0), run, backend='mock', **budget)
    end = time.monotonic()+30
    while time.monotonic() < end:
        status = ht.autonomous_status(run)
        if status.get('phase') in ('done', 'failed', 'lost'):
            return run, response, status
        time.sleep(.03)
    pytest.fail('local budget supervisor did not finish')










def test_unstarted_or_unreadable_ledgers_stay_unknown(tmp_path):
    policy = TaskBudgetConfig()
    result = snapshot(tmp_path, policy, 10., now=11.)
    assert result['model_calls']['reserved'] is None
    assert result['verification'] is None
    journal = tmp_path/'model-journal'
    journal.mkdir()
    (journal/'call-001.json').write_text('invalid')
    assert snapshot(tmp_path, policy, 10., now=11.)['model_calls']['reserved'] is None


def test_unknown_task_policy_fields_are_rejected():
    with pytest.raises(ValueError):
        TaskBudgetConfig.from_dict(dict(max_callz=3))


def test_deleted_reservation_is_unknown_instead_of_zero(tmp_path):
    from operator_agent.execute.llm_budget import ProductionLLMCallBudget
    policy = TaskBudgetConfig()
    ledger = ProductionLLMCallBudget(policy.llm_limits(), tmp_path/'model-journal')
    identity = dict(model='fixture')
    ledger.bind(identity)
    ledger.reserve(identity, json.dumps(dict(max_tokens=100)), 'Coder', 1)
    assert snapshot(tmp_path, policy, time.monotonic())['model_calls']['reserved'] == 1
    (tmp_path/'model-journal/call-001.json').unlink()
    result = snapshot(tmp_path, policy, time.monotonic())
    assert result['model_calls']['reserved'] is None
    assert result['model_calls']['remaining'] is None
    assert result['model_calls']['journal_state'] == 'unknown_or_inconsistent'




