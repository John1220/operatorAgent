"""整链验收：声明 → 生成(给定候选) → 验证 → 独立终评 → 框架验收 → 封账 → 读回。

为什么要有这个脚本：上面各步各自都有单测，但它们**串起来**过不过，是另一件事 ——
2026-12-07 那个 DSH 会话把这条链跑到第 15 步才发现「框架决定写进去了、终态还停在
待验收」。所以验收标准写成一句可执行的话：给一个 run_dir，六步在**真实工具面**上连续
跑完，`resume` 能读回同一个结果。

口径（三条，写死在这里，免得下次又靠叙述）：

* 走 `mcp_server._call_tool` —— 与 DSH 调的是同一批处理器。它不是 GUI 里那个长连
  MCP 进程（那个要重启才拿得到新 schema），这一点在文档里明写，不含糊。
* 测量全部 `backend=ssh` 到有卡的机器；判据与账本留在本机。
* 每一步的回包原样落盘到 `<run_dir>/../steps/`，结论靠这些文件复核。

**断言**（2026-12-08 起；任何一条不成立就返回非 0，不再「汇总后返回 0」）：

1. 候选**实际进入整层**：`candidate.call_site.reached` 且 `candidate_calls >= 1`；
2. 决定属于**同一终评轮**：回执与读回的决定在轮次 / 源码 / 契约三格上与终评一致；
3. **封账与恢复读回一致**：`status` 与 `resume` 给同一决定，完整回执在 run_dir 里且摘要
   对得上，封账事件带的 framework 事实与读回一致。

功能闭环允许得出 `keep_reference`（候选更慢也是判过的结论）。`insufficient_evidence`
不算通过 —— 那一步的下一步是用原候选重测，任务不封账。

用法：
    PYTHONPATH=. .venv/bin/python -m benchmarks.delivery.v09_e2e_accept \\
        --run-dir debug/e2e-20261208/run \\
        --candidate <candidate.py> --inputs benchmarks/drivers/adapters/softmax_head-inputs.json

    # 分三段跑：每段一个新进程 = 中途重启一次（读回必须与不重启时一致）
    ... --phase chain      # ① 声明 ② 探索轮 L2 ③ 独立终评
    ... --phase accept     # ④ 框架验收（用上一段落盘的回包，不重新声明）
    ... --phase readback   # ⑤ 封账 + status/resume 读回 + 断言

    # 任务已经跑完、只想重跑读回与断言（不重新测量）
    ... --readback-only

发版口径（wheel + 插件同一提交、隔离 DSH 会话）见
`docs/design/v09-model-integration-acceptance.md`；本脚本只负责**可执行的那一半**。
"""
import argparse
import hashlib
import json
import os
import pathlib
import sys
import time

HOST_DEFAULT = os.environ.get('E2E_ACCEPT_HOST', 'algorithm-h20')
PYTHON_DEFAULT = os.environ.get('E2E_ACCEPT_REMOTE_PYTHON', '/opt/venvs/vllm/bin/python')
GPU_DEFAULT = os.environ.get('E2E_ACCEPT_REMOTE_GPU', '7')
ADAPTER = 'operator_agent.framework.adapters.softmax_head:make'
BASELINE = 'torch.nn.functional.softmax'
WARMUP, REPEAT, MIN_GAIN = 5, 30, 1
PHASES = ('all', 'chain', 'accept', 'readback')
#: 步骤号是固定的：分段跑时后一段按号读前一段的回包，不靠目录里有几个文件。
STEP = dict(prepare='01', verify='02', final='03', accept='04', status='05', resume='06')


def _arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--run-dir', required=True, help='任务目录（prepare 会写在这里）')
    parser.add_argument('--candidate', required=True, help='候选源码文件')
    parser.add_argument('--inputs', required=True, help='框架输入清单（sha256 进冻结契约）')
    parser.add_argument('--host', default=HOST_DEFAULT, help='backend=ssh 的目标')
    parser.add_argument('--gpu', default=GPU_DEFAULT, help='远端 CUDA_VISIBLE_DEVICES')
    parser.add_argument('--remote-python', default=PYTHON_DEFAULT)
    parser.add_argument('--phase', choices=PHASES, default='all',
                        help='all=一次跑完；chain/accept/readback=分段跑（每段一个新进程）')
    parser.add_argument('--readback-only', action='store_true',
                        help='--phase readback 的别名：只重跑 ⑤ 与断言，不重新测量')
    parser.add_argument('--no-seal', action='store_true',
                        help='不写封账事件（插件在真实会话里自己写；这里默认替它写一次以便断言）')
    return parser.parse_args(argv)


def main(argv=None):
    args = _arguments(sys.argv[1:] if argv is None else argv)
    os.environ.setdefault('OPERATOR_AGENT_WORKFLOW', 'host')
    from operator_agent.app import mcp_server as mcp

    run = pathlib.Path(args.run_dir).resolve()
    candidate = pathlib.Path(args.candidate).read_text(encoding='utf-8')
    inputs = pathlib.Path(args.inputs).resolve()
    steps = run.parent / 'steps'
    steps.mkdir(parents=True, exist_ok=True)
    phase = 'readback' if args.readback_only else args.phase

    def redact(arguments):
        out = dict(arguments)
        if 'code' in out:                     # 它已经在 verify-N/candidate.py 里了
            out['code'] = f'<{len(out["code"])} chars>'
        return out

    def call(step, name, **arguments):
        started = time.time()
        reply = mcp._call_tool(name, arguments)
        body = json.loads(reply['content'][0]['text'])
        elapsed = round(time.time() - started, 1)
        (steps / f'{STEP[step]}-{name}.json').write_text(
            json.dumps(dict(name=name, arguments=redact(arguments), elapsed_s=elapsed,
                            reply=body), ensure_ascii=False, indent=2), encoding='utf-8')
        ok = body.get('ok') is not False and not reply.get('isError')
        print(f'  {name}: {elapsed}s  {"ok" if ok else "ERR " + str(body.get("error"))}',
              flush=True)
        if not ok:
            print(json.dumps(body, ensure_ascii=False)[:800], flush=True)
            raise SystemExit(f'{name} 失败: {body.get("error")}')
        return body

    def recorded(step):
        matches = sorted(steps.glob(f'{STEP[step]}-*.json'))
        if not matches:
            raise SystemExit(f'缺少第 {STEP[step]} 步的落盘回包（先跑 --phase chain/accept）')
        return json.loads(matches[0].read_text(encoding='utf-8'))['reply']

    print(f'run_dir = {run}')
    print(f'inputs  = {inputs}  (sha256 进冻结契约)')
    print(f'phase   = {phase}')
    inputs_sha = hashlib.sha256(inputs.read_bytes()).hexdigest()

    if phase in ('all', 'chain'):
        print('① 声明 + 冻结契约')
        contract = call(
            'prepare', 'operator_prepare', run_dir=str(run),
            request='整链验收：softmax 分类头，走真实 MCP 工具面，测量全部在卡上',
            operator='softmax', precision='fp16', shapes=[[512, 1024]], min_speedup=1.0,
            complexity='low', dsl='triton', framework='pytorch', hardware='h20',
            required_caps=['real_device'],
            framework_accept=dict(adapter=ADAPTER, baseline=BASELINE, warmup=WARMUP,
                                  repeat=REPEAT, min_forward_gain_pct=MIN_GAIN,
                                  inputs_sha256=inputs_sha),
            host_budget=dict(max_verifications=4, wall_clock_s=2400))
        print('   契约哈希:', contract.get('contract_hash'))

        print('② 验证（L1/L2）')
        verified = call('verify', 'operator_verify', run_dir=str(run), code=candidate,
                        backend='ssh', host=args.host, stop_after='L2', timeout=900,
                        candidate_origin='outer')
        print(f'   第 {verified["round"]} 轮 L2: {verified.get("levels")}')

        print('③ 独立终评（L1/L2/L3）')
        final = call('final', 'operator_verify', run_dir=str(run), code=candidate,
                     backend='ssh', host=args.host, verification_purpose='final', timeout=900,
                     candidate_origin='outer')
        print(f'   终评第 {final["round"]} 轮 | levels={final.get("levels")} '
              f'| validity={final.get("validity")}')
        step = final.get('next_context') or {}
        print(f'   终评给出的下一步: {final.get("next_action")} '
              f'| missing={step.get("missing")}')
        if phase == 'chain':
            print('（--phase chain 到此结束；下一步用 --phase accept 接上）')
            return 0
    else:
        contract = recorded('prepare')
        verified = recorded('verify')
        final = recorded('final')

    if phase in ('all', 'accept'):
        print('④ 框架验收（同一份源码，测量在卡上，判据在本地）')
        receipt = call('accept', 'operator_framework_accept', run_dir=str(run),
                       verification_round=final['round'], inputs=str(inputs), adapter=ADAPTER,
                       warmup=WARMUP, repeat=REPEAT, min_forward_gain_pct=MIN_GAIN,
                       backend='ssh', host=args.host, python=args.remote_python,
                       cuda_visible_devices=args.gpu, timeout=900)
        decision = receipt['decision']
        print(f'   决定: {decision.get("decision")} | 整层 p50 变化: '
              f'{decision.get("forward_gain_pct")}% | 有效性: '
              f'{(receipt.get("measurement") or {}).get("overall_validity")}')
        if phase == 'accept':
            print('（--phase accept 到此结束；下一步用 --phase readback 接上）')
            return 0
    else:
        receipt = recorded('accept')

    decision = receipt['decision']
    measurement = receipt.get('measurement') or {}

    print('⑤ 读回（status / resume）—— 封账要能跨调用读出来')
    status = call('status', 'operator_status', run_dir=str(run))
    # 恢复用的后端跟着终评证据走：证据是哪个后端跑的，恢复就得用哪个（否则 resume 以
    # 「绑定漂移」拒绝 —— 脚本不该比证据更知道后端）。
    resume_backend = final.get('backend') or 'ssh'
    resumed = call('resume', 'operator_resume', run_dir=str(run), backend=resume_backend)

    def build_summary():
        return dict(
            run_dir=str(run),
            contract_hash=contract.get('contract_hash'),
            inputs_sha256=inputs_sha,
            l2_round=verified.get('round'), final_round=final.get('round'),
            final_levels=final.get('levels'), final_validity=final.get('validity'),
            decision=decision.get('decision'),
            forward_gain_pct=decision.get('forward_gain_pct'),
            kernel_p50_ms=decision.get('candidate_kernel_p50_ms'),
            forward_p50_ms=decision.get('candidate_forward_p50_ms'),
            measurement_validity=measurement.get('overall_validity'),
            measurement_gauges_missing=((decision.get('measurement') or {})
                                        .get('gauges_not_established')),
            call_site=(receipt.get('candidate') or {}).get('call_site'),
            measured_device=((measurement.get('pairing') or {}).get('labels')),
            remote_inputs_sha256=(receipt.get('candidate') or {}).get('inputs_sha256'),
            status_phase=status.get('phase'),
            resume_next_action=resumed.get('next_action'),
            resume_framework_decision=(resumed.get('framework_decision') or {}).get('decision'),
            resume_framework_round=(resumed.get('framework_decision') or {}).get('verification_round'),
            resume_terminal=(resumed.get('host_task') or {}).get('terminal'),
            resume_terminal_deferred=(resumed.get('host_task') or {}).get('terminal_deferred'),
            resume_stop_reason=(resumed.get('host_task') or {}).get('stop_reason'))

    # **先断言、后封账**（评审 2026-12-08 的 P1）：以前是先写 task_closed 再查断言，于是
    # `insufficient_evidence` 这类「不该封账」的结果也会把账本关掉 —— 之后即使重测得到
    # keep_reference 也写不进决定。封账是「这条流走完了」的断言，前提不成立就不许写。
    rows = _assertions(run, receipt, final, contract, status, resumed, None, inputs_sha)
    failed = [row for row in rows if not row[1]]
    print('\n=== 断言（封账前）===')
    for name, ok, detail in rows:
        print(f'  {"PASS" if ok else "FAIL"}  {name}' + (f' — {detail}' if detail else ''))
    if failed:
        print(f'\n验收未通过：{len(failed)}/{len(rows)} 条断言不成立 —— **不写封账事件**，'
              '任务保持打开，可按 next_context 重测。')
        (steps / 'summary.json').write_text(json.dumps(build_summary(),
                                                       ensure_ascii=False, indent=2),
                                            encoding='utf-8')
        return 1

    if not args.no_seal:
        from operator_agent.core import task_journal
        events = task_journal.read_events(run)
        if task_journal.fold(events)['task']['phase'] != 'closed':
            task_journal.append(run, 'task_closed', outcome='completed',
                                reason='host_closed_final_verification')
        sealed = [event for event in task_journal.read_events(run)
                  if event['kind'] == 'task_closed'][-1]
        print('   封账事件已写入（插件在真实会话里写的是同一类事件）')
        # 封账之后还要再读一次：封账不许把结论读没了。
        before = dict(decision=(resumed.get('framework_decision') or {}).get('decision'),
                      round=(resumed.get('framework_decision') or {}).get('verification_round'),
                      source=(resumed.get('framework_decision') or {}).get('source_hash'))
        status = call('status', 'operator_status', run_dir=str(run))
        resumed = call('resume', 'operator_resume', run_dir=str(run), backend=resume_backend)
        after = dict(decision=(resumed.get('framework_decision') or {}).get('decision'),
                     round=(resumed.get('framework_decision') or {}).get('verification_round'),
                     source=(resumed.get('framework_decision') or {}).get('source_hash'))
        rows += [row for row in _assertions(run, receipt, final, contract, status, resumed,
                                            sealed, inputs_sha) if row[0].startswith('封账事件')]
        rows.append(('封账后读回与封账前一致', before == after,
                     f'封账前 {before} / 封账后 {after}'))

    print('\n=== 汇总 ===')
    print(json.dumps(build_summary(), ensure_ascii=False, indent=2))
    (steps / 'summary.json').write_text(json.dumps(build_summary(), ensure_ascii=False, indent=2),
                                        encoding='utf-8')
    print('\n=== 断言 ===')
    for name, ok, detail in rows:
        print(f'  {"PASS" if ok else "FAIL"}  {name}' + (f' — {detail}' if detail else ''))
    failed = [row for row in rows if not row[1]]
    if failed:
        print(f'\n验收未通过：{len(failed)}/{len(rows)} 条断言不成立。')
        return 1
    print(f'\n验收通过：{len(rows)} 条断言全部成立。')
    return 0


def _assertions(run, receipt, final, contract, status, resumed, sealed, inputs_sha):
    """逐条判，返回 (名称, 是否成立, 说明)。**不抛**：全部跑完再报。"""
    from operator_agent.app import framework_accept as tool

    rows = []
    candidate = receipt.get('candidate') or {}
    call_site = candidate.get('call_site') or {}
    source = receipt.get('candidate_source') or {}
    decision = (receipt.get('decision') or {}).get('decision')
    final_round = final.get('round')
    final_source = final.get('source_hash')
    contract_hash = contract.get('contract_hash')
    final_evidence = final.get('evidence')
    final_source_hash = final_source
    if isinstance(final_evidence, str) and pathlib.Path(final_evidence).is_file():
        recorded = json.loads(pathlib.Path(final_evidence).read_text(encoding='utf-8'))
        final_source_hash = recorded.get('source_hash') or final_source

    rows.append(('候选实际进入整层',
                 call_site.get('reached') is True and (call_site.get('candidate_calls') or 0) >= 1,
                 f"call_site={json.dumps(call_site, ensure_ascii=False)}"))
    rows.append(('决定不是「证据不足」',
                 decision in ('adopt_candidate', 'keep_reference'),
                 f'decision={decision!r}（insufficient_evidence 的下一步是用原候选重测）'))
    rows.append(('回执绑在终评那一轮',
                 source.get('verification_round') == final_round
                 and source.get('source_hash') == final_source_hash
                 and source.get('contract_hash') == contract_hash,
                 f"回执 round={source.get('verification_round')} source={source.get('source_hash')} "
                 f"contract={source.get('contract_hash')}；终评 round={final_round} "
                 f"source={final_source_hash} contract={contract_hash}"))
    rows.append(('输入清单哈希三处一致',
                 candidate.get('inputs_sha256') == inputs_sha,
                 f"回执 {candidate.get('inputs_sha256')} vs 本地 {inputs_sha}"))

    status_decision = status.get('framework_decision') or {}
    resume_decision = resumed.get('framework_decision') or {}
    for label, row in (('status', status_decision), ('resume', resume_decision)):
        rows.append((f'{label} 读回同一终评决定',
                     row.get('decision') == decision
                     and row.get('verification_round') == final_round
                     and row.get('source_hash') == final_source_hash
                     and row.get('contract_hash') == contract_hash,
                     f"decision={row.get('decision')} round={row.get('verification_round')} "
                     f"source={row.get('source_hash')}"))

    status_file = run / 'framework-accept.json'
    # 按**账本决定的身份**取回执，不是取最后一次尝试（评审 2026-12-08 的 P2：
    # 封账后再验收一次会把已封账那条决定的回执覆盖掉）。三格之外再带上账本那条
    # `job_id` —— 同一终评轮上重测过（三格全同）时只有它能把两次分开。
    bound_receipt = tool.receipt_for(run, verification_round=final_round,
                                     source_hash=final_source_hash,
                                     contract_hash=contract_hash,
                                     job_id=resume_decision.get('job_id'))
    rows.append(('完整回执落进 run_dir 且摘要对得上',
                 bound_receipt == receipt
                 and (resumed.get('framework_receipt') or {}).get('receipt_sha256')
                 == tool._receipt_digest(receipt),
                 f'path={status_file}'))

    host_task = resumed.get('host_task') or {}
    rows.append(('恢复读回是终态（封账已成立）',
                 host_task.get('terminal') is True
                 and host_task.get('terminal_deferred') is None
                 and resumed.get('next_action') == 'report_final',
                 f"terminal={host_task.get('terminal')} "
                 f"deferred={host_task.get('terminal_deferred')} "
                 f"next_action={resumed.get('next_action')}"))
    if sealed is not None:
        rows.append(('封账事件带的 framework 事实与读回一致',
                     sealed.get('framework_expected') is True
                     and sealed.get('framework_bound') is True
                     and sealed.get('framework_decision') == decision
                     and sealed.get('framework_verification_round') == final_round,
                     f"bound={sealed.get('framework_bound')} "
                     f"decision={sealed.get('framework_decision')} "
                     f"round={sealed.get('framework_verification_round')}"))
    return rows


if __name__ == '__main__':
    raise SystemExit(main())
