"""Drive the **installed** DSH through a real `operator_training_repro_export` call.

阶段 B 缺的那一段证据：训练复现此前只在 CLI 与 stdio MCP 上验过，没在**真 DSH 会话**
里跑过。这一份把会话里发生的事原样记下来：

* **相位** —— 相位是插件内部的，外部读不到；但每个相位的**拒绝文案**不同，而且
  **拒绝来自哪一层**也不同：插件守卫给纯文本，Python 侧给 JSON 错误体。所以证据里
  记的是「判定来源」：未绑定任务时开发类工具被**守卫**挡下，绑定后守卫放行、轮到
  Python 侧判 —— 两者不同，就是相位本身。
* **run_dir 规则** —— 目录必须**不存在**；已存在要拒；活跃算子任务里换一个新目录
  同样被挡（训练复现是独立的一次性任务，不挂在算子任务上）。
* **复验结果** —— 从会话产出的回归包走**独立 CLI 复验**（另起进程，不是会话里那次自检）。

一个教训写在代码里：会话能跑通**不等于**守卫在生效。相位守卫只有配置了
`hostModelBudget` 才装（见 `dsh_patch`），缺了它会话照样跑得通、工具照样可用，
但相位这一层整个不存在 —— 证据里"没被拦"就分不清是"规则不适用"还是"守卫没装"。

这个控制器只用标准库。它驱动的是**装好的** DSH 与打包插件，不加载源码树。
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from installed_smoke import dump, environment, invoke, require  # noqa: E402

MODEL_ID = 'installed-delivery-fixture'
#: 与 delivery 冒烟同一份夹具模型 id —— DSH 与插件的行为得一致，否则验的就不是同一条路。
DSH_ENTRY = Path('/Applications/DSH Desktop.app/Contents/Resources/app/node_modules/@deepseek-ai/dsh/lib/bin.js')
DSH_CLIENT = Path('/Applications/DSH Desktop.app/Contents/Resources/app/node_modules/@deepseek-ai/dsh-mcp-client/lib/index.js')


def _tool_results(request):
    return [message.get('content') for message in request.get('messages', []) if message.get('role') == 'tool']


def _decode(value):
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            return {'raw': value}
    return value


def copy_materials(snapshot_source, materials):
    """按快照**实际引用**复制样本。

    快照里的 target/control 是**相对快照所在目录**的路径。采集器产出的快照引用的是
    `sample-002.npz` 这类名字 —— 只拷 `snapshot.json`（样本不在）或硬编码拷
    `target.npz`/`control.npz`（名字对不上），导入端都会报 "No such file or directory"。
    """
    snapshot_source = Path(snapshot_source)
    materials = Path(materials)
    materials.mkdir(parents=True, exist_ok=True)
    try:
        declared = json.loads(snapshot_source.read_text(encoding='utf-8'))
    except (OSError, ValueError) as error:
        raise ValueError('cannot read the snapshot %s: %s' % (snapshot_source, error))
    shutil.copyfile(snapshot_source, materials / 'snapshot.json')
    for role in ('target', 'control'):
        name = declared.get(role)
        if not isinstance(name, str) or not name.strip():
            raise ValueError('the snapshot does not name a %s sample' % role)
        sample = snapshot_source.parent / name
        if not sample.is_file():
            raise ValueError('the snapshot %s sample is missing: %s' % (role, sample))
        destination = materials / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(sample, destination)
    return materials / 'snapshot.json'


def observations(calls, *, expected, export, receipt, pinned, replay_card):
    """把这一场会话**观察到**的事实算成一组布尔量。

    每一项都对应证据里的一条断言。缺任何一项，证据都不成立 ——
    「没被拦」与「探针根本没回包」在只记录不判断时长得一模一样。
    """
    probe_before = calls[0] if len(calls) > 0 else {}
    export_call = calls[1] if len(calls) > 1 else {}
    reused = calls[2] if len(calls) > 2 else {}
    bound_attempt = calls[6] if len(calls) > 6 else {}
    other_attempt = calls[7] if len(calls) > 7 else {}
    probe_after = calls[5] if len(calls) > 5 else {}
    return dict(
        probes_present=len(calls) >= expected and all(calls),
        unbound_blocks_context_tool=_source(probe_before) == 'guard',
        bound_reaches_python=_source(probe_after) == 'python',
        reused_refused=(_payload(reused) or {}).get('error') == 'training_repro_run_exists',
        bound_dir_refused=(_payload(bound_attempt) or {}).get('error') == 'training_repro_run_exists',
        new_dir_blocked_by_guard=_source(other_attempt) == 'guard',
        export_self_check=export.get('self_check') == 'passed',
        replay_reproduced=receipt.get('verdict') == 'reproduced',
        same_card=bool(pinned) == bool(replay_card) and (not pinned or pinned == replay_card))


def dsh_patch(python, plugin, *, fixture_base_url):
    """这次会话用的 DSH patch：夹具模型 + 打包插件 + **相位守卫**。

    `hostModelBudget` 不是可选项。`operator-tools` 的相位守卫
    （`index.mjs` 里的 `if (config?.hostModelBudget !== undefined …)`）只有它存在才装。
    缺了它，DSH 会话照样跑得通、工具照样可用，但**相位守卫整段不存在** —— 未绑定任务时
    `operator_context` 不被拦、活跃任务里换新目录也不被拦，于是「相位」无从观测。
    2026-12-10 的真会话取证就是这么丢了一次相位证据：出货配置（`cordis.patch.yml`）
    本来带着它，缺的是这份驱动。
    """
    disabled = ('session-title-llm', 'llm-retry', 'otel', 'session-telemetry-otel', 'tool-working-directory',
                'tool-bash', 'tool-pwsh', 'tool-jobs', 'tool-fs', 'tool-fs-search', 'tool-skill',
                'tool-subagent-control', 'tool-subagent-list-agents', 'tool-subagent', 'tool-subagent-fork',
                'tool-workflow', 'tool-todo', 'tool-goal', 'web', 'web-search-deepseek', 'web-deepseek-api',
                'web-fetch-http', 'tool-web')
    patch = [dict(id=name, disabled=True) for name in disabled]
    patch.extend([
        dict(id='agent-default-model', config=dict(provider='fixture', model=MODEL_ID)),
        dict(id='llm-pi-ai', config=dict(providers=dict(fixture=dict(
            api='openai-completions', baseURL=fixture_base_url,
            apiKeyEnv='DELIVERY_FIXTURE_KEY', models=[dict(id=MODEL_ID, contextWindow=65536, maxTokens=4096)],
            compat=dict(maxTokensField='max_tokens'))))),
        dict(insert=[dict(id='mcp-operator', name=str(DSH_CLIENT),
                          config=dict(serverName='operator', transport='stdio', command=str(python),
                                      args=['-I', '-m', 'operator_agent.app.mcp_server'],
                                      toolCallTimeoutMs=600000, failOnStartupError=True)),
                      dict(id='operator-tools', name=str(plugin / 'index.mjs'),
                           config=dict(command=str(python), args=['-I', '-m', 'operator_agent'],
                                       hostModelBudget={}))])])
    return patch


def dsh_session(python, plugin, root, env, *, script, materials, prompt=None, tag='dsh'):
    """跑一个真 DSH 会话，按 `script` 逐步发工具调用，把每次结果记下来。

    `script` 是一串 `(工具名, 参数)`；夹具模型按顺序发出去。
    `prompt` 给了就只发这一句提示（用来跑 `/op status` 这类原生命令）。
    """
    node = shutil.which('node')
    require(bool(node) and DSH_ENTRY.is_file() and DSH_CLIENT.is_file(),
            'installed DSH/Node is unavailable')
    work = root / tag
    work.mkdir(parents=True, exist_ok=True)
    requests = []
    errors = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            try:
                require(self.path == '/v1/chat/completions', 'unexpected fixture endpoint')
                request = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                requests.append(request)
                require(request.get('model') == MODEL_ID and request.get('stream') is True,
                        'DSH fixture model/protocol changed')
                names = {value['function']['name'] for value in request.get('tools', [])}
                require('mcp__operator__operator_training_repro_export' in names,
                        'installed DSH did not expose the training repro tool')
                index = len(requests) - 1
                if prompt is not None:
                    delta = dict(content=prompt)
                    finish = 'stop'
                elif index >= len(script):
                    delta = dict(content='Observed the installed training repro results.')
                    finish = 'stop'
                else:
                    name, arguments = script[index]
                    arguments = {**arguments, **materials}
                    delta = dict(tool_calls=[dict(index=0, id='installed-%d' % index, type='function',
                                                 function=dict(name=name, arguments=json.dumps(arguments)))])
                    finish = 'tool_calls'
                chunks = [dict(id='installed-%d' % index, model=MODEL_ID,
                               choices=[dict(index=0, delta=delta, finish_reason=None)]),
                          dict(id='installed-%d' % index, model=MODEL_ID,
                               choices=[dict(index=0, delta={}, finish_reason=finish)])]
                payload = (''.join('data: ' + json.dumps(chunk) + '\n\n' for chunk in chunks)
                           + 'data: [DONE]\n\n').encode()
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream')
                self.send_header('Content-Length', str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            except Exception as exc:  # noqa: BLE001 — 夹具侧的失败要原样记下来
                errors.append(str(exc))
                self.send_response(500)
                self.end_headers()

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    patch = dsh_patch(python, plugin, fixture_base_url='http://127.0.0.1:%d/v1' % server.server_port)
    patch_file = work / 'patch.json'
    dump(patch_file, patch)
    dsh_env = dict(env, DSH_HOME=str(work / 'profiles'), DELIVERY_FIXTURE_KEY='local-synthetic-fixture',
                   NO_PROXY='127.0.0.1', no_proxy='127.0.0.1')
    try:
        completed = subprocess.run(
            [node, '--import', 'data:text/javascript,console.debug%20%3D%20console.error%3B',
             str(DSH_ENTRY), '--profile', 'headless', '--patch', str(patch_file), '--json',
             prompt if prompt is not None
             else 'Export a training regression case and check the result.'],
            cwd=work, env=dsh_env, capture_output=True, text=True, timeout=600)
        (work / 'stdout.jsonl').write_text(completed.stdout)
        (work / 'stderr.log').write_text(completed.stderr)
        require(completed.returncode == 0,
                'installed DSH headless failed; see ' + str(work / 'stderr.log'))
        require(not errors, 'DSH fixture failed: ' + repr(errors))
        # 调用的回包出现在**下一次**请求里：第 i 次调用的结果在第 i+1 次请求的
        # 最后一条 tool 消息中。取错下标会读到「还没有结果」。
        collected = [_tool_results(request) for request in requests]
        results = []
        for index in range(len(script)):
            following = collected[index + 1] if index + 1 < len(collected) else []
            results.append(following[-1] if following else None)
        dump(work / 'model-requests.json', requests)
        return dict(exit_code=completed.returncode, turns=len(requests), tool_results=results,
                    stdout=str(work / 'stdout.jsonl'), stderr=str(work / 'stderr.log'))
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--python', required=True, help='解释器：必须从 site-packages 导入 operator_agent')
    parser.add_argument('--plugin', required=True, help='解包后的插件目录')
    parser.add_argument('--output', required=True, help='全新输出目录')
    parser.add_argument('--snapshot', required=True, help='训练快照 JSON')
    parser.add_argument('--defect-file', required=True, help='缺陷版 kernel 源码')
    parser.add_argument('--fix-file', required=True, help='修复版 kernel 源码（独立复验用）')
    parser.add_argument('--host', default=None, help='SSH 目标（缺省则只跑 CPU 本地路径）')
    parser.add_argument('--gpu', default=None)
    parser.add_argument('--remote-root', default='/data3')
    parser.add_argument('--remote-python', default='/usr/bin/python3')
    args = parser.parse_args()

    python = Path(args.python).absolute()
    plugin = Path(args.plugin).resolve()
    root = Path(args.output).resolve()
    require(not root.exists(), 'use a fresh output directory')
    root.mkdir(parents=True, mode=0o700)
    env = environment(root, python)
    if args.host:
        # SSH 要找到 ~/.ssh/config 与密钥，所以这里用真实 HOME；交付冒烟之所以沙箱化
        # HOME，是因为它只跑 fake 路径、不碰远端。
        env['HOME'] = str(Path.home())

    materials = root / 'materials'
    # 快照里的 target/control 是**相对快照所在目录**的路径 —— 按快照**实际引用**拷贝。
    snapshot = copy_materials(args.snapshot, materials)
    defect = materials / 'defect.py'
    shutil.copyfile(args.defect_file, defect)
    fix = materials / 'fixed.py'
    shutil.copyfile(args.fix_file, fix)

    work = root / 'dsh'
    work.mkdir(parents=True, exist_ok=True)
    fresh_run = work / 'training-repro'
    bound_run = work / 'operator-task'
    other_run = work / 'other-training-repro'
    for path in (fresh_run, bound_run, other_run):
        path.parent.mkdir(parents=True, exist_ok=True)

    execution = {}
    if args.host:
        execution = dict(backend='ssh', host=args.host, gpu=args.gpu,
                         remote_root=args.remote_root, remote_python=args.remote_python,
                         device='cuda')
    else:
        execution = dict(device='cpu')

    script = [
        # 相位探针：未绑定任务时 operator_context 被守卫挡下（"Prepare or explicitly
        # resume…"），绑定之后同一个调用被放行 —— 放行与否就是相位的可观测证据。
        ('mcp__operator__operator_context', dict(run_dir=str(fresh_run), phase='repair')),
        ('mcp__operator__operator_training_repro_export',
         dict(run_dir=str(fresh_run), snapshot=str(snapshot), defect_file=str(defect), **execution)),
        ('mcp__operator__operator_training_repro_export',
         dict(run_dir=str(fresh_run), snapshot=str(snapshot), defect_file=str(defect), **execution)),
        ('mcp__operator__operator_status', dict(run_dir=str(fresh_run))),
        ('mcp__operator__operator_prepare',
         dict(run_dir=str(bound_run), request='matmul fp32', shapes=[[8, 8, 8]],
              operator='matmul', precision='fp32', dsl='python')),
        ('mcp__operator__operator_context', dict(run_dir=str(bound_run), phase='repair')),
        ('mcp__operator__operator_training_repro_export',
         dict(run_dir=str(bound_run), snapshot=str(snapshot), defect_file=str(defect), **execution)),
        ('mcp__operator__operator_training_repro_export',
         dict(run_dir=str(other_run), snapshot=str(snapshot), defect_file=str(defect), **execution)),
    ]

    session = dsh_session(python, plugin, root, env, script=script, materials={})
    calls = [_decode(value) for value in session['tool_results']]

    # 原生命令 `/op status` 直接报相位标签（插件内部状态对外的唯一出口）。
    phase_probe = dsh_session(python, plugin, root, env, script=[], materials={},
                              prompt='/op status', tag='dsh-phase')

    probe_before = calls[0] if calls else {}
    export = calls[1] if len(calls) > 1 else {}
    reused = calls[2] if len(calls) > 2 else {}
    status = calls[3] if len(calls) > 3 else {}
    prepared = calls[4] if len(calls) > 4 else {}
    probe_after = calls[5] if len(calls) > 5 else {}
    bound_attempt = calls[6] if len(calls) > 6 else {}
    other_attempt = calls[7] if len(calls) > 7 else {}

    require(export.get('ok') is True, 'the training repro export did not succeed in DSH: ' + repr(export))
    artifact = export.get('artifact_dir')
    require(bool(artifact) and Path(artifact).is_dir(), 'the DSH session produced no artifact directory')

    # 独立复验：另起进程，用 CLI 评测入口判这份回归包（不是会话里那次自检）。
    # 包是在 device=cuda 下冻结的，复验就得在**同一张卡**上跑 —— 否则测的是另一条路径。
    # 卡片身份取**导出回执里实际用到的那张物理卡**（uuid），不是命令行上的 `--gpu`：
    # 省略 `--gpu` 时导出会自动挑一张空闲卡，复验若拿到 `--gpu none` 就不钉卡，
    # 远端会落到 device 0 —— 那就不是同一条路径了。
    export_receipt = _read_json(export.get('evidence'))
    pinned = _card_of(export_receipt, 'self_check')
    replay_out = root / 'evaluation.json'
    replay_args = [str(python), '-m', 'operator_agent.repro.evaluate', '--case', str(artifact),
                   '--fix', str(fix), '--output', str(replay_out), '--quiet']
    if args.host:
        replay_args += ['--backend', 'ssh', '--host', args.host,
                        '--gpu', pinned or args.gpu or 'none',
                        '--remote-root', args.remote_root, '--remote-python', args.remote_python]
    replay = subprocess.run(replay_args, cwd=str(root), capture_output=True, text=True, timeout=900,
                             env={**env, 'HOME': str(Path.home())})
    require(replay.returncode == 0, 'independent replay failed: ' + replay.stderr[-2000:])
    receipt = json.loads(replay_out.read_text())
    replay_card = _card_of(receipt, 'runs')

    # 证据的每一项都要**断言**，不只是记录。回包缺失时若只记录不判断，
    # 「没被拦」与「探针根本没回包」在文件里长得一模一样 —— 证据就自证不了自己。
    observed = observations(calls, expected=len(script), export=export,
                            receipt=receipt, pinned=pinned, replay_card=replay_card)
    failures = [name for name, ok in observed.items() if not ok]
    if failures:
        raise SystemExit('DSH 会话证据不足：' + '、'.join(failures))

    evidence = dict(
        schema='dsh-training-repro-evidence-v1',
        passed=True,
        observed=observed,
        session=dict(turns=session['turns'], stdout=session['stdout'], stderr=session['stderr']),
        phase=dict(
            note='相位是插件内部状态；三个出口能把它看出来：/op status 的标签、'
                 '守卫的拒绝文案、以及同一工具在绑定前后的放行差异。',
            op_status_label=_phase_label(phase_probe),
            probe_before_binding=_text(probe_before),
            probe_before_binding_source=_source(probe_before),
            probe_after_binding=_text(probe_after),
            probe_after_binding_source=_source(probe_after),
            # 绑定前：开发类工具被**插件守卫**挡下；绑定后：守卫放行，轮到 Python 侧判。
            unbound_session_blocks_context_tool=observed['unbound_blocks_context_tool'],
            binding_allows_context_tool=observed['bound_reaches_python']),
        run_dir_rules=dict(
            fresh_directory_accepted=export.get('ok') is True,
            reused_directory_refused=_text(reused),
            reused_directory_source=_source(reused),
            active_task_bound_dir=_text(bound_attempt),
            active_task_bound_dir_source=_source(bound_attempt),
            active_task_new_dir=_text(other_attempt),
            active_task_new_dir_source=_source(other_attempt),
            # 活跃算子任务里换一个新目录做训练复现，必须被**插件守卫**挡下
            # （训练复现是独立的一次性任务，不挂在正在跑的算子任务上）。
            active_task_new_dir_blocked_by_guard=observed['new_dir_blocked_by_guard'],
            bound_dir_refusal_code=(_payload(bound_attempt) or {}).get('error'),
            new_dir_refusal_code=(_payload(other_attempt) or {}).get('error')),
        export=dict(call=export, status=status, prepare=prepared),
        # 任务账本里的事件种类：`budget_reserved` 只有插件的 JS 侧会写，
        # 它出现就说明相位守卫（installHostModelBudget）确实在这次会话里生效了。
        host_task_journal=_journal_kinds(bound_run / 'journal.jsonl'),
        replay=dict(verdict=receipt.get('verdict'), reason_code=receipt.get('reason_code'),
                    reasons=receipt.get('reasons'), runs=len(receipt.get('runs') or []),
                    identity=receipt.get('identity'), output=str(replay_out),
                    card=pinned, same_card=observed['same_card']),
        artifact=str(artifact))
    dump(root / 'dsh-training-repro-evidence.json', evidence)
    print(json.dumps(dict(passed=True, verdict=receipt.get('verdict'),
                          phase=_phase_label(phase_probe),
                          evidence=str(root / 'dsh-training-repro-evidence.json')), ensure_ascii=False))
    return 0


def _read_json(path):
    """读一份 JSON；读不到就返回 None —— 这不是要断言的事实，是查证用的线索。"""
    if not isinstance(path, str) or not path:
        return None
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None


def _card_of(receipt, section):
    """回执里实际用到的那张**物理卡**（uuid）。

    `cuda_device.index` 是 `CUDA_VISIBLE_DEVICES` 里的序号（钉一张卡时恒为 0），
    能认出卡的是 uuid。
    """
    body = (receipt or {}).get(section)
    if section == 'self_check':
        body = (body or {}).get('runs')
    for run in body or []:
        device = ((run or {}).get('env') or {}).get('cuda_device') or {}
        if device.get('uuid'):
            return device['uuid']
    return None


def _journal_kinds(path):
    """任务账本里出现过的事件种类（按出现顺序）。"""
    kinds = []
    try:
        lines = Path(path).read_text(encoding='utf-8').splitlines()
    except OSError:
        return kinds
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            kinds.append(json.loads(line).get('kind'))
        except ValueError:
            continue
    return kinds


def _phase_label(probe):
    """从 `/op status` 的输出里取相位标签。"""
    try:
        text = Path(probe['stdout']).read_text(encoding='utf-8', errors='replace')
    except OSError:
        return None
    for line in text.splitlines():
        if '会话任务状态' in line:
            return line.strip()
    return None


def _text(value):
    """把工具回包压成一句可读的话：出错时是拒绝文案，成功时是 ok。"""
    if not isinstance(value, dict):
        return str(value)
    if value.get('ok') is True:
        return 'accepted'
    for key in ('error', 'detail', 'message', 'raw'):
        if value.get(key):
            return '%s: %s' % (key, str(value[key])[:400])
    return json.dumps(value, ensure_ascii=False)[:400]


#: JS 相位守卫的拒绝文案特征。守卫挡下来的回包是**纯文本**（没有 JSON 错误体），
#: Python 侧的业务拒绝是结构化的 `{error, detail}` —— 两者必须能分开说。
GUARD_MARKERS = ('Prepare or explicitly resume', '当前任务目录', 'only its operator tools',
                 '讨论模式', '算子任务仅支持主会话', '下一项任务须使用全新绝对目录')


def _payload(value):
    """从回包里挖出真正的载荷：守卫给纯文本，Python 给 JSON 错误体。"""
    if not isinstance(value, dict):
        return None
    if value.get('ok') is True:
        return dict(ok=True)
    body = value.get('error') or value.get('detail') or value.get('message')
    if body is None and isinstance(value.get('raw'), str):
        text = value['raw']
        if text.startswith('Error: '):
            text = text[len('Error: '):]
        try:
            body = json.loads(text)
        except ValueError:
            body = text
    if isinstance(body, str):
        try:
            body = json.loads(body)
        except ValueError:
            return None
    return body if isinstance(body, dict) else None


def _source(value):
    """这次回包来自 JS 相位守卫，还是 Python 侧的业务拒绝。

    判据是**形态**而不是文案：插件守卫挡下来的回包是纯文本（`Error: <一句话>`），
    Python 侧的业务拒绝是结构化的 JSON 错误体（`{"error": ..., "detail": ...}`）。
    """
    if not isinstance(value, dict):
        return 'unknown'
    if value.get('ok') is True:
        return 'allowed'
    raw = value.get('raw')
    if isinstance(raw, str):
        text = raw[len('Error: '):] if raw.startswith('Error: ') else raw
        try:
            json.loads(text)
        except ValueError:
            return 'guard' if any(marker in text for marker in GUARD_MARKERS) else 'text'
    body = _payload(value)
    if body is None:
        return 'unknown'
    if body.get('error'):
        return 'python'
    return 'unknown'


if __name__ == '__main__':
    raise SystemExit(main())
