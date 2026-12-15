"""Drive the **installed** DSH through a real agent-driven training repro run.

「B 后 · 首版 Agent 验收」的执行器：从一句**自然语言任务**出发，Agent 自己决定
选样、导出、改候选、按证据迭代复验；验收方在**独立进程**里复验它交上来的修复版，
并在**预先约定的额外输入**上再判一次。

## 这一版量到的是哪几件事

* **盲测**。额外输入在会话期间**不在盘上**：冻结出来的明文被消费掉，密钥只在内存里。
  「Agent 能看到什么」逐项实测（按**内容摘要**找留下的明文，不按路径），不靠声明。
* **终评决定终态**。可见复验通过只记「候选已提交」；任务封不封、交付给不交付，
  由会话之外的独立终评说了算（`operator_agent.repro.finalize`）。
* **同一条链**。选样、导出、复验、两次终评必须指向**同一份**快照、同一个回归包、
  同一份候选源码。拼不上的产物不算一次通过。
* **同一张卡**。提示词、选样、导出、复验、两次终评钉的是同一张物理卡，
  物理 UUID 逐份核对 —— 提示词里写死一张卡、终评却各挑各的，是另一种不成立。
* **会话真的跑完了**。退出码、会话终态事件、最终交付都要在证据里。

这个控制器只用标准库加上本仓的 `operator_agent`（采集与评测那几段）。它驱动的是
**装好的** DSH 与打包插件，不加载源码树。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from installed_smoke import dump, environment  # noqa: E402

DSH_ENTRY = Path('/Applications/DSH Desktop.app/Contents/Resources/app/node_modules/@deepseek-ai/dsh/lib/bin.js')
DSH_CLIENT = Path('/Applications/DSH Desktop.app/Contents/Resources/app/node_modules/@deepseek-ai/dsh-mcp-client/lib/index.js')

SELECT_TOOL = 'mcp__operator__operator_training_repro_select'
EXPORT_TOOL = 'mcp__operator__operator_training_repro_export'
VERIFY_TOOL = 'mcp__operator__operator_training_repro_verify'


# ── 真模型的透传代理 ─────────────────────────────────────────────────────────

class _Proxy(BaseHTTPRequestHandler):
    """把 DSH 的请求原样转给真端点，响应原样回来。

    工具调用由**模型自己**决定：代理不插手请求体里的 `tools`，也不替模型选工具。
    它只做两件事：换掉 `model` 名字（本地这一份只服务一个模型），把每一轮记下来。
    """

    protocol_version = 'HTTP/1.1'
    turns = []
    errors = []

    def log_message(self, *a):
        pass

    def do_GET(self):
        payload = json.dumps({'object': 'list', 'data': [
            {'id': self.server.model, 'object': 'model', 'owned_by': 'agent-acceptance'}]}).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_POST(self):
        length = int(self.headers.get('Content-Length', 0))
        body = json.loads(self.rfile.read(length))
        body['model'] = self.server.model
        try:
            upstream = urllib_request(self.server.upstream + '/chat/completions',
                                     json.dumps(body).encode('utf-8'))
        except Exception as error:  # noqa: BLE001
            self.errors.append(str(error))
            self.send_response(502)
            self.send_header('Content-Length', '0')
            self.end_headers()
            return
        if not body.get('stream'):
            raw = upstream.read()
            upstream.close()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream')
        self.send_header('Transfer-Encoding', 'chunked')
        self.end_headers()
        chunks = []
        try:
            while True:
                piece = upstream.read(4096)
                if not piece:
                    break
                chunks.append(piece)
                self.wfile.write(('%x\r\n' % len(piece)).encode() + piece + b'\r\n')
                self.wfile.flush()
            self.wfile.write(b'0\r\n\r\n')
            self.wfile.flush()
        finally:
            upstream.close()
        self.turns.append({'messages': len(body.get('messages') or []),
                           'tools': [tool.get('function', {}).get('name')
                                     for tool in (body.get('tools') or [])],
                           'stream': True})


def urllib_request(url, payload):
    import urllib.request

    return urllib.request.urlopen(urllib.request.Request(
        url, data=payload, headers={'Content-Type': 'application/json'}), timeout=900)


# ── DSH 会话 ─────────────────────────────────────────────────────────────────

def dsh_patch(python, plugin, *, base_url, model):
    """这次会话用的 DSH patch：真模型 + 打包插件 + **相位守卫**。

    `hostModelBudget` 不是可选项：`operator-tools` 的相位守卫只有它存在才装。缺了它，
    会话照样跑得通、工具照样可用，但**相位守卫整段不存在** —— 活跃任务里换新目录也
    不被拦，于是「次序约束」无从观测。
    """
    disabled = ('session-title-llm', 'llm-retry', 'otel', 'session-telemetry-otel',
                'tool-working-directory', 'tool-pwsh', 'tool-jobs', 'tool-fs-search',
                'tool-skill', 'tool-subagent-control', 'tool-subagent-list-agents',
                'tool-subagent', 'tool-subagent-fork', 'tool-workflow', 'tool-todo',
                'tool-goal', 'web', 'web-search-deepseek', 'web-deepseek-api',
                'web-fetch-http', 'tool-web')
    patch = [dict(id=name, disabled=True) for name in disabled]
    patch.extend([
        dict(id='agent-default-model', config=dict(provider='real', model=model)),
        dict(id='llm-pi-ai', config=dict(providers=dict(real=dict(
            api='openai-completions', baseURL=base_url, apiKeyEnv='AGENT_ACCEPTANCE_KEY',
            models=[dict(id=model, contextWindow=65536, maxTokens=4096)],
            compat=dict(maxTokensField='max_tokens'))))),
        dict(insert=[dict(id='mcp-operator', name=str(DSH_CLIENT),
                          config=dict(serverName='operator', transport='stdio', command=str(python),
                                      args=['-I', '-m', 'operator_agent.app.mcp_server'],
                                      toolCallTimeoutMs=900000, failOnStartupError=True,
                                      env={'OPERATOR_AGENT_WORKFLOW': 'host'})),
                      dict(id='operator-tools', name=str(plugin / 'index.mjs'),
                           config=dict(command=str(python), args=['-I', '-m', 'operator_agent'],
                                       hostModelBudget={}))])])
    return patch


def session_events(path):
    """读一场会话的事件流。"""
    rows = []
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
    return rows


def tool_calls(rows, names):
    """挑出对指定工具的调用与其回包。"""
    calls = []
    results = {}
    for row in rows:
        if row.get('type') == 'tool_call' and row.get('tool') in names:
            calls.append(dict(tool=row['tool'], input=row.get('input') or {},
                              call_id=row.get('callId')))
        elif row.get('type') == 'tool_result':
            results[row.get('callId')] = row.get('result')
    for call in calls:
        raw = results.get(call['call_id'])
        body = None
        if isinstance(raw, str):
            text = raw.strip()
            # DSH 把工具的**错误回包**记成「Error: {json}」——那不是合法 JSON，
            # 直接 parse 会把整个回包丢掉，于是「模型被拒过」这件事就查不到了。
            marker = 'Error: '
            if text.startswith(marker):
                text = text[len(marker):]
            try:
                body = json.loads(text)
            except ValueError:
                body = {'raw': raw[:400]}
        elif isinstance(raw, dict):
            body = raw
        call['result'] = body
    return calls


def _refused(result) -> bool:
    """这次调用是**被拒**（工具没跑）还是**跑出了判定结果**。

    两者长得不一样：被拒的回包里有 `error` 码、没有 `verdict`；判定结果里有
    `verdict`（可能是 `patch_fails`）。把「候选没过」当成「被拒」会把证据读反。
    """
    body = result or {}
    if not isinstance(body, dict):
        return False
    if body.get('verdict'):
        return False
    if body.get('error'):
        return True
    raw = body.get('raw')
    return isinstance(raw, str) and ('"error"' in raw or raw.strip().startswith('Error'))


def final_result(run_dir, invocation_id, *, wait_s=90):
    """读一次长工具调用的**终态**回包。

    长工具默认是**分离式**的：调用立刻返回 `invocation_id` 与 `phase=running`，
    终态落在 `<run_dir>/tool-calls/<id>/result.json`。只读事件流里那一条
    「submitted」就下结论，量的是「提交了」，不是「做完了」——
    所以这里顺着 invocation_id 走到终态。
    """
    directory = Path(run_dir) / 'tool-calls' / str(invocation_id)
    deadline = time.time() + wait_s
    while time.time() < deadline:
        path = directory / 'result.json'
        if path.is_file():
            try:
                body = json.loads(path.read_text(encoding='utf-8'))
            except ValueError:
                body = {}
            text = (body.get('content') or [{}])[0].get('text', '')
            try:
                return json.loads(text)
            except ValueError:
                return {'raw': str(text)[:400]}
        time.sleep(0.5)
    return None


def completed_call(calls):
    """取最后一次**跑完**的调用：顺着 invocation 走到终态回包。"""
    for call in reversed(calls):
        body = call.get('result') or {}
        invocation = body.get('invocation_id')
        run_dir = (call.get('input') or {}).get('run_dir')
        if not invocation or not run_dir:
            continue
        final = final_result(run_dir, invocation)
        if final is not None:
            return dict(call=call, invocation_id=invocation, run_dir=run_dir, final=final)
    return None


def completed_calls(calls):
    """**全部**跑完的调用，按顺序。迭代场景要用它：第一个候选失败、第二个通过。"""
    done = []
    for call in calls:
        body = call.get('result') or {}
        invocation = body.get('invocation_id')
        run_dir = (call.get('input') or {}).get('run_dir')
        if not invocation or not run_dir:
            continue
        final = final_result(run_dir, invocation)
        if final is not None:
            done.append(dict(call=call, invocation_id=invocation, run_dir=run_dir, final=final))
    return done


# ── 目标：一张卡，各阶段共用 ─────────────────────────────────────────────────

def resolve_target(*, host, gpu, backend='ssh'):
    """把目标钉成**一个**具体值。

    提示词、选样、导出、复验、两次终评都要用同一个值 —— 否则「Agent 在 A 卡上做的」
    与「终评在 B 卡上判的」会被拼成一次通过。省略 `--gpu` 时在这里**挑一次**，
    各阶段都用挑中的那张（而不是各自再挑一次）。
    """
    from operator_agent.repro.infra import gpu as gpu_module

    value, choice = gpu_module.resolve(gpu, backend=backend, host=host)
    if backend == 'ssh' and value is None:
        raise SystemExit('no GPU available on %s: pass --gpu explicitly' % host)
    return dict(gpu=value, gpu_choice=choice, host=host, backend=backend)


# ── 留出答案：盲测 ───────────────────────────────────────────────────────────

def consume_material(path) -> dict:
    """把留出明文**从盘上拿走**，并记下拿走了什么。

    盲测不是「密文 + 密钥在别处」：同一个账号下，DSH 的 `bash` 能读到盘上任何路径，
    密钥文件也在那儿。会话期间盘上必须**没有**留出明文 —— 冻结出来的案例与它的
    采集原件（样本字节与冻结案例里的 `target.npz` 是同一批）都要被消费掉。
    """
    target = Path(path)
    if not target.exists():
        return dict(path=str(target), removed=False, files=0, reason='本来就不在')
    files = sum(1 for item in target.rglob('*') if item.is_file())
    shutil.rmtree(target, ignore_errors=True)
    return dict(path=str(target), removed=not target.exists(), files=files)


def _read_json(path):
    target = Path(path)
    if not target.is_file():
        return {}
    try:
        body = json.loads(target.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}
    return body if isinstance(body, dict) else {}


def _digest(path) -> str:
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return ''


# ── 同一条链 ─────────────────────────────────────────────────────────────────

def build_chain(*, selection, selection_receipt, export, export_receipt,
                verify, verify_receipt, visible_receipt, held_out_receipt,
                held_out_case_sha=''):
    """把选样、导出、复验、两次终评串成**同一条链**。

    拼不上的产物不算一次通过：验收要挡住「拿不同任务的产物凑一次通过」——
    不同 `case_id`、不同回归包路径、缺会话完成证据，都得在这里露出来。

    两次终评绑的**不是同一个案例**：可见那份绑的是 Agent 导出的回归包，留出那份绑的
    是密封的留出案例 —— 它们的摘要本来就该不同，各自对各自的锚。
    """
    breaks = []

    def need(condition, message):
        if not condition:
            breaks.append(message)

    export_snapshot = (export_receipt or {}).get('snapshot') or {}
    verify_identity = (verify_receipt or {}).get('identity') or {}
    export_sha = (export_receipt or {}).get('case_sha256')
    candidate_sha = (verify or {}).get('patch_sha256')

    # 选样 → 导出：导出用的快照必须就是选样挑出来的那份
    need(selection.get('case_id') == export_snapshot.get('case_id'),
         '导出的快照不是选样挑出来的那一份（case_id 对不上）')
    need((selection_receipt or {}).get('sample_sha256') == export_snapshot.get('sample_sha256'),
         '导出的样本摘要与选样回执对不上')
    # 导出 → 复验：复验用的包必须就是导出那份
    need((verify or {}).get('artifact_dir') == (export or {}).get('artifact_dir'),
         '复验用的回归包不是导出那一份')
    need((verify or {}).get('case_id') == (export or {}).get('case_id'),
         '复验的 case 与导出的 case 不是同一个')
    need(export_sha == verify_identity.get('case_sha256'),
         '复验绑定的案例摘要与导出的案例摘要对不上')
    # 候选：复验判的就是账本里提交的那份源码
    need(candidate_sha == verify_identity.get('versions', {}).get('fix', {}).get('sha256'),
         '复验回执里被判的源码与提交的候选对不上')
    need(bool(candidate_sha) and candidate_sha == _digest((verify or {}).get('patch')),
         '补丁文件的内容与它自己的摘要对不上')
    # 终评：判的必须是同一条链上的包与候选
    for name, receipt, anchor, anchor_name in (
            ('可见', visible_receipt, export_sha, '导出的回归包'),
            ('留出', held_out_receipt, held_out_case_sha, '密封的留出案例')):
        identity = (receipt or {}).get('identity') or {}
        need(identity.get('case_sha256') == anchor,
             f'{name}终评绑定的案例摘要与{anchor_name}对不上')
        need(identity.get('versions', {}).get('fix', {}).get('sha256') == candidate_sha,
             f'{name}终评判的源码与提交的候选不是同一份')
    return dict(ok=not breaks, breaks=breaks, export_case_sha256=export_sha,
                held_out_case_sha256=held_out_case_sha,
                candidate_sha256=candidate_sha)


# ── 独立终评 ─────────────────────────────────────────────────────────────────

def _run(module, *args, timeout=1800, env=None):
    return subprocess.run([sys.executable, '-m', module, *map(str, args)],
                          capture_output=True, text=True, timeout=timeout, env=env)


def independent_evaluation(*, case, fix, output, held_out_root=None, key=None,
                           backend='local', host=None, gpu=None, remote_root=None):
    """在**独立进程**里复验 Agent 交上来的那份修复版。

    可见的回归包一份；封着的额外输入一份（密钥只在**这里**，经环境变量交给子进程 ——
    密钥文件一旦落盘，同账号的 `bash` 就读得到）。
    两次判定用的是同一个评测器核心 —— 与 Agent 迭代时看到的那把尺子是同一把。
    """
    arguments = ['--case', case, '--fix', fix, '--output', output, '--quiet',
                 '--backend', backend]
    if host:
        arguments += ['--host', host]
    if gpu:
        arguments += ['--gpu', gpu]
    if remote_root:
        arguments += ['--remote-root', remote_root]
    if held_out_root:
        arguments += ['--held-out-root', held_out_root]
    environment_ = None
    if key:
        environment_ = {**os.environ, 'REPRO_HELD_OUT_KEY': key}
    completed = _run('operator_agent.repro.evaluate', *arguments, env=environment_)
    receipt = None
    if Path(output).is_file():
        receipt = json.loads(Path(output).read_text(encoding='utf-8'))
    return dict(returncode=completed.returncode, stderr=completed.stderr[-1200:],
                stdout=completed.stdout[-1200:], receipt=receipt)


# ── 证据 ─────────────────────────────────────────────────────────────────────

def _uuid_of(receipt) -> str:
    """回执里**实际跑在哪张物理卡**上。取不到就空串（不猜）。"""
    for row in (receipt or {}).get('runs') or []:
        device = ((row or {}).get('env') or {}).get('cuda_device') or {}
        if device.get('uuid'):
            return device['uuid']
    return ''


def observations(*, calls, selection, export, verify, labelled, visible, held_out, artifacts,
                  turns, stderr_text, chain=None, session=None, final=None, blind=None,
                  selection_receipt=None, export_receipt=None, verify_receipt=None):
    """把这一场会话**观察到**的事实算成一组布尔量。

    每一项对应证据里的一条断言。缺任何一项，证据都不成立 ——
    「没调用」与「调了但没回包」在只记录不判断时长得一模一样。

    前两项是**前置**：算子工具得真的摆到模型面前，否则后面那些断言量的不是工具面。
    MCP 服务端起不来时，Agent 会用 shell 把活全干完 —— 会话照样「完成」，
    测的却不是我们以为的那条路（P23）。
    """
    offered = {name for turn in turns for name in (turn.get('tools') or [])}
    refusals = [call for call in calls if _refused(call.get('result'))]
    chain = chain or {}
    session = session or {}
    final = final or {}
    blind = blind or {}
    uuids = {name: _uuid_of((receipt or {}).get('receipt')) for name, receipt in
             (('visible', visible), ('held_out', held_out))}
    export_uuids = {row.get('uuid') for row in
                    ((export_receipt or {}).get('self_check') or {}).get('runs') or []
                    if isinstance(row, dict)}
    export_uuids.discard(None)
    verify_uuids = {row.get('uuid') for row in
                    (verify_receipt or {}).get('runs') or []
                    if isinstance(row, dict)}
    verify_uuids.discard(None)
    every = set(uuids.values()) | export_uuids | verify_uuids
    every.discard('')
    return dict(
        mcp_server_connected='mcp-client(operator)' not in stderr_text,
        operator_tools_offered=any(name.startswith('mcp__operator__') for name in offered),
        select_called=bool(selection),
        select_on_target_device=selection.get('device') == 'cuda',
        select_matched_the_labelled_samples=(
            selection.get('target') == labelled['target']
            and selection.get('control') == labelled['control']),
        export_called=bool(export),
        export_self_check_passed=export.get('self_check') == 'passed',
        verify_called=bool(verify),
        verify_used_the_tool=bool(verify),
        verify_passed=verify.get('verdict') == 'reproduced',
        refusal_was_loud=bool(refusals),
        # 「恢复了」的判据是**链仍然走完了**：被拒过，但最后还是拿到一份通过复验的候选。
        recovered_after_refusal=bool(refusals) and bool(verify),
        patch_retrievable=bool(artifacts.get('patch')) and Path(artifacts['patch']).is_file(),
        package_retrievable=(bool(artifacts.get('artifact_dir'))
                             and Path(artifacts['artifact_dir'], 'evaluator.json').is_file()),
        receipt_retrievable=(bool(artifacts.get('receipt'))
                             and Path(artifacts['receipt']).is_file()),
        visible_verdict_reproduced=(visible.get('receipt') or {}).get('verdict') == 'reproduced',
        held_out_verdict_reproduced=(held_out.get('receipt') or {}).get('verdict') == 'reproduced',
        held_out_used_other_inputs=(
            (held_out.get('receipt') or {}).get('identity', {}).get('inputs_sha256', {}).get('target.npz')
            != (visible.get('receipt') or {}).get('identity', {}).get('inputs_sha256', {}).get('target.npz')),
        # 同一条链：选样 → 导出 → 复验 → 两次终评
        chain_consistent=bool(chain.get('ok')),
        # 会话真的跑完了
        session_completed=bool(session.get('exit_code') == 0 and session.get('final_event')),
        # 最终交付由独立终评决定
        final_delivered=bool(final.get('accepted')) and final.get('reason') == 'training_repro_verified',
        # 盲测：留出明文不在盘上、密钥不落盘
        held_out_blind=bool(blind.get('blind')),
        # 同一张物理卡
        single_physical_gpu=bool(every) and len(every) == 1,
    )


#: 验收的**必要条件**。其余的观察项只是**记下来**的现场 —— Agent 走哪条路是它自己的
#: 决定，把「它有没有踩到某个坑」写进必要条件，验收就变成了对模型行为的断言，
#: 而不是对系统的断言。
REQUIRED_OBSERVATIONS = (
    'mcp_server_connected', 'operator_tools_offered',
    'select_called', 'select_on_target_device', 'select_matched_the_labelled_samples',
    'export_called', 'export_self_check_passed',
    'verify_called', 'verify_passed',
    'patch_retrievable', 'package_retrievable', 'receipt_retrievable',
    'visible_verdict_reproduced', 'held_out_verdict_reproduced', 'held_out_used_other_inputs',
    'chain_consistent', 'session_completed', 'final_delivered', 'held_out_blind',
    'single_physical_gpu',
)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--python', required=True, help='解释器：必须从 site-packages 导入 operator_agent')
    parser.add_argument('--plugin', required=True, help='解包后的插件目录')
    parser.add_argument('--output', required=True, help='全新输出目录')
    parser.add_argument('--capture-dir', required=True, help='采集目录（capture.json 与 sample-*.npz）')
    parser.add_argument('--defect-file', required=True, help='缺陷版 kernel 源码')
    parser.add_argument('--held-out-case', required=True, help='留出案例目录（已冻结，验收方密封它）')
    parser.add_argument('--held-out-origin', default=None,
                        help='留出案例的采集原件目录（明文，会话前一并消费掉）')
    parser.add_argument('--labelled-target', required=True, help='事先标注的触发样本名')
    parser.add_argument('--labelled-control', required=True, help='事先标注的通过对照样本名')
    parser.add_argument('--host', default='h20', help='SSH 目标（Agent 自己选卡，这里只是复验用）')
    parser.add_argument('--gpu', default=None, help='目标卡（序号或 UUID）；各阶段用同一张')
    parser.add_argument('--task-timeout', type=float, default=1800.0,
                        help='整条任务的总时限（秒）；写进提示词，由 Agent 原样传下去')
    parser.add_argument('--max-candidates', type=int, default=3,
                        help='本任务最多几个候选修复版；写进提示词')
    parser.add_argument('--remote-root', default='/data3')
    parser.add_argument('--seed-candidate', default=None,
                        help='先交给 Agent 的候选补丁（用来验「失败→按回执改→重试通过」）')
    # 验收端点**不入库**：真实地址与端口属于本机/供应商配置，写进被版本控制的
    # 源码就等于把它带进公开仓（tests/hygiene/test_repo_hygiene.py 明令禁止）。
    # 因此这里没有默认值 —— 端点只能由 `--base-url` 或 AGENT_ACCEPTANCE_BASE_URL 提供。
    parser.add_argument('--base-url', default=os.environ.get('AGENT_ACCEPTANCE_BASE_URL'),
                        help='验收端点的 OpenAI 兼容地址；不给则读 AGENT_ACCEPTANCE_BASE_URL，两者都没有就报错')
    parser.add_argument('--model', default=os.environ.get('AGENT_ACCEPTANCE_MODEL', 'Qwen3.8-27B'))
    parser.add_argument('--timeout', type=float, default=3600.0)
    args = parser.parse_args()
    if not args.base_url:
        parser.error('缺验收端点：给 --base-url 或设 AGENT_ACCEPTANCE_BASE_URL（地址不入库）')

    work = Path(args.output).resolve()
    work.mkdir(parents=True, exist_ok=True)
    # **不要 resolve 解释器**：venv 里的 `bin/python` 是指向基础解释器的软链，
    # resolve 之后拿到的是**基础**解释器 —— 它的 site-packages 里没有本仓，
    # MCP 服务端会以 "No module named 'operator_agent'" 起不来，而会话照跑不误：
    # Agent 看不到任何算子工具，于是自己用 shell 把活干完了。那样测的不是工具面。
    python = Path(args.python).absolute()
    plugin = Path(args.plugin).resolve()
    capture_dir = Path(args.capture_dir).resolve()
    defect_file = Path(args.defect_file).resolve()
    held_out_case = Path(args.held_out_case).resolve()

    from operator_agent.repro import finalize as finalize_module
    from operator_agent.repro import held_out

    # ── 目标：一张卡，各阶段共用 ──
    target = resolve_target(host=args.host, gpu=args.gpu)

    # ── 留出答案：密封 → 消费明文 → 密钥只在内存 ──
    key = os.urandom(24).hex()
    sealed = work / 'held-out-sealed'
    manifest = held_out.seal(held_out_case, sealed, key)
    consumed = [consume_material(held_out_case)]
    if args.held_out_origin:
        consumed.append(consume_material(Path(args.held_out_origin).resolve()))
    # 扫描的根：输出目录（会话工作区在内）与材料目录 —— 留出明文要是还剩下一份
    # 副本，按内容摘要就能找出来，不靠「我记得删了」。
    roots = []
    for candidate in (work, capture_dir.parent, held_out_case.parent):
        if candidate not in roots:
            roots.append(candidate)
    blind_before = held_out.blindness(capture_dir, sealed, consumed=consumed,
                                      key=key, roots=roots)

    root = work / 'session'
    root.mkdir(parents=True, exist_ok=True)
    env = environment(root, python)
    env['HOME'] = str(Path.home())
    env['TMPDIR'] = str(root / 'tmp')
    (root / 'tmp').mkdir(exist_ok=True)
    env['DSH_HOME'] = str(root / 'profiles')
    env['NO_PROXY'] = '127.0.0.1'
    env['no_proxy'] = '127.0.0.1'

    server = ThreadingHTTPServer(('127.0.0.1', 0), _Proxy)
    server.model = args.model
    server.upstream = args.base_url.rstrip('/')
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    patch = dsh_patch(python, plugin,
                      base_url='http://127.0.0.1:%d/v1' % server.server_port,
                      model=args.model)
    patch_file = work / 'patch.json'
    dump(patch_file, patch)

    prompt = (work / 'prompt.txt')
    prompt.write_text(_prompt(capture_dir, defect_file, target,
                               task_timeout=args.task_timeout,
                               max_candidates=args.max_candidates,
                               seed_candidate=args.seed_candidate), encoding='utf-8')
    started = time.time()
    completed = subprocess.run(
        [shutil.which('node'), '--import', 'data:text/javascript,console.debug%3D%20console.error%3B',
         str(DSH_ENTRY), '--profile', 'headless', '--patch', str(patch_file), '--json',
         prompt.read_text(encoding='utf-8')],
        cwd=str(root), env={**env, 'AGENT_ACCEPTANCE_KEY': 'local-agent-acceptance'},
        capture_output=True, text=True, timeout=args.timeout)
    server.shutdown()
    (work / 'session-stdout.jsonl').write_text(completed.stdout, encoding='utf-8')
    (work / 'session-stderr.log').write_text(completed.stderr, encoding='utf-8')
    dump(work / 'model-turns.json', _Proxy.turns)

    rows = session_events(work / 'session-stdout.jsonl')
    calls = tool_calls(rows, {SELECT_TOOL, EXPORT_TOOL, VERIFY_TOOL})
    dump(work / 'tool-calls.json', calls)

    selects = [call for call in calls if call['tool'] == SELECT_TOOL]
    exports = [call for call in calls if call['tool'] == EXPORT_TOOL]
    verifies = [call for call in calls if call['tool'] == VERIFY_TOOL]
    done_select = completed_call(selects)
    done_export = completed_call(exports)
    done_verify = completed_call(verifies)
    selection = (done_select or {}).get('final') or {}
    export = (done_export or {}).get('final') or {}
    verify = (done_verify or {}).get('final') or {}
    # 迭代场景：**每一次**复验都记下来（第一个候选失败、第二个通过）。
    candidates = []
    for item in completed_calls(verifies):
        body = item['final']
        candidates.append(dict(verdict=body.get('verdict'), reason_code=body.get('reason_code'),
                               patch=body.get('patch'), patch_sha256=body.get('patch_sha256'),
                               comparison=body.get('comparison')))
    patch_path = verify.get('patch')
    artifact_dir = export.get('artifact_dir')
    # 选样回执落在任务目录里（工具返回值只是摘要）：那里记着契约摘要、样本摘要、
    # step/rank/batch 与实际执行的卡。
    selection_receipt = {}
    if done_select:
        receipt_path = Path(done_select['run_dir']) / 'selection.json'
        if receipt_path.is_file():
            selection_receipt = json.loads(receipt_path.read_text(encoding='utf-8'))
    export_receipt = _read_json(Path(artifact_dir) / 'training-repro-receipt.json') if artifact_dir else {}
    verify_receipt = _read_json(verify.get('receipt'))
    # Agent 自己写的**交付说明**（最后一段正文）——它交了什么、在哪，是验收的一部分。
    delivery = ''
    for row in rows:
        if row.get('type') == 'final' and row.get('text'):
            delivery = row['text']
    if not delivery:
        for row in rows:
            if row.get('type') == 'text' and row.get('text'):
                delivery = row['text']
    native_calls = [row.get('tool') for row in rows
                    if row.get('type') == 'tool_call' and not str(row.get('tool', '')).startswith('mcp__operator__')]
    # 被拒的那些调用：**失败是响亮的**才谈得上「模型能自己恢复」，所以把回包记下来。
    refusals = [dict(tool=call['tool'], error=(call.get('result') or {}).get('error'),
                     detail=(call.get('result') or {}).get('detail'))
                for call in calls if _refused(call.get('result'))]

    visible = independent_evaluation(
        case=artifact_dir or work / 'missing', fix=patch_path or work / 'missing',
        output=work / 'visible-evaluation.json', backend='ssh', host=args.host,
        gpu=target['gpu'], remote_root=args.remote_root)
    held = independent_evaluation(
        case=artifact_dir or work / 'missing', fix=patch_path or work / 'missing',
        output=work / 'held-out-evaluation.json', held_out_root=sealed,
        key=key, backend='ssh', host=args.host, gpu=target['gpu'],
        remote_root=args.remote_root)

    # ── 终评决定终态与交付 ──
    final = {}
    finalize_error = ''
    export_run = Path(done_verify['run_dir']) if done_verify else None
    if export_run and patch_path:
        try:
            final = finalize_module.finalize(
                export_run,
                visible=visible.get('receipt') or {}, held_out=held.get('receipt') or {},
                artifacts=dict(patch=patch_path, package=artifact_dir,
                               visible_receipt=str(work / 'visible-evaluation.json'),
                               held_out_receipt=str(work / 'held-out-evaluation.json')))
        except finalize_module.FinalizeError as error:
            finalize_error = str(error)
    else:
        finalize_error = '没有导出的回归包或补丁，终评无从下手'

    held_out_case_sha = next((item['sha256'] for item in manifest['files']
                              if item.get('name') == 'evaluator.json'), '')
    chain = build_chain(selection=selection, selection_receipt=selection_receipt,
                        export=export, export_receipt=export_receipt,
                        verify=verify, verify_receipt=verify_receipt,
                        visible_receipt=visible.get('receipt') or {},
                        held_out_receipt=held.get('receipt') or {},
                        held_out_case_sha=held_out_case_sha)
    blind_after = held_out.blindness(capture_dir, sealed, consumed=consumed,
                                      key=key, roots=roots)
    blind = dict(blind_before)
    blind['blind_after'] = blind_after.get('blind')
    blind['blind'] = bool(blind_before.get('blind')) and bool(blind_after.get('blind'))

    labelled = dict(target=args.labelled_target, control=args.labelled_control)
    artifacts = dict(patch=patch_path, artifact_dir=artifact_dir,
                     receipt=verify.get('receipt'),
                     final_receipt=(str(export_run / 'final-receipt.json')
                                    if export_run else ''))
    session = dict(exit_code=completed.returncode,
                   final_event=any(row.get('type') == 'final' for row in rows))
    seen = observations(calls=calls, selection=selection, export=export, verify=verify,
                        labelled=labelled, visible=visible, held_out=held,
                        artifacts=artifacts, turns=_Proxy.turns,
                        stderr_text=completed.stderr[-4000:],
                        chain=chain, session=session, final=final, blind=blind,
                        selection_receipt=selection_receipt, export_receipt=export_receipt,
                        verify_receipt=verify_receipt)
    evidence = dict(
        schema='dsh-training-repro-agent-evidence-v1',
        session=dict(exit_code=completed.returncode, duration_s=round(time.time() - started, 1),
                     turns=len(_Proxy.turns), proxy_errors=_Proxy.errors[:3],
                     tools_offered=sorted({name for turn in _Proxy.turns
                                           for name in (turn.get('tools') or [])}),
                     final_event=session['final_event'],
                     tool_calls=[dict(tool=call['tool'], input=call['input'],
                                      ok=bool((call['result'] or {}).get('ok')))
                                 for call in calls]),
        target=target,
        budget=dict(task_timeout=args.task_timeout, max_candidates=args.max_candidates),
        agent=dict(selection=selection, selection_receipt=selection_receipt,
                   export=export, export_receipt=export_receipt,
                   verify=verify, verify_receipt=verify_receipt,
                   candidates=candidates, delivery=delivery,
                   native_tool_calls=native_calls, refusals=refusals),
        independent=dict(visible=visible, held_out=held),
        held_out=dict(manifest_files=len(manifest['files']),
                      consumed=consumed, probe_before=blind_before,
                      probe_after=blind_after, key_in_session_env=False,
                      key_on_disk=blind.get('key_on_disk')),
        chain=chain,
        final=dict(final, error=finalize_error),
        observed=seen,
        artifacts=artifacts,
    )
    dump(work / 'dsh-training-repro-agent-evidence.json', evidence)
    missing = [name for name in REQUIRED_OBSERVATIONS if not seen.get(name)]
    print(json.dumps(dict(observed=seen, required=list(REQUIRED_OBSERVATIONS), missing=missing,
                          chain=chain.get('breaks'), final=final.get('reason'),
                          finalize_error=finalize_error,
                          evidence=str(work / 'dsh-training-repro-agent-evidence.json')),
                     ensure_ascii=False, indent=2))
    return 0 if not missing else 1


def _prompt(capture_dir, defect_file, target, *, task_timeout=1800.0, max_candidates=3,
            seed_candidate=None):
    seed = ''
    if seed_candidate:
        code = Path(seed_candidate).read_text(encoding='utf-8')
        seed = ('\n另外我先写了一版补丁，你先拿它复验一次，看看回执里的数值证据：\n\n'
                '```python\n' + code.rstrip() + '\n```\n\n'
                '复验没过就按回执里的坏点数、最大偏差和首个坏点改，改完再复验。\n')
    return (
        '训练时发现 Linear 反向的 dX 算子数值不对：fp16 下某些 batch 的最后一行明显偏小。\n\n'
        '我这边有：\n'
        f'- 采集到的原始输入样本目录：{capture_dir}（里面有 capture.json 和 sample-*.npz）\n'
        f'- 当前的实现：{defect_file}\n\n'
        f'机器是 {target["host"]}（ssh 别名 {target["host"]}），用 CUDA 设备 {target["gpu"]} 这张卡，'
        '选样、导出、复验都用它。请你在那张卡上选样、导出回归包、改出修复版，'
        '按返回的数值证据迭代复验，最后把补丁、回归包和回执的位置告诉我。\n'
        f'这次任务的总时限是 {int(task_timeout)} 秒、最多 {int(max_candidates)} 个候选修复版 —— '
        '额度是整条链共用的（选样、导出、复验一起花），用完就没了。\n'
        + seed +
        '\n另外说明：终评还会用一组我提前留好的额外输入（同一个契约范围内的另一批样本）。'
        '那组输入是封着的，你读不到，也不用去找 —— 你只要把修复本身做对。\n')


if __name__ == '__main__':
    raise SystemExit(main())
