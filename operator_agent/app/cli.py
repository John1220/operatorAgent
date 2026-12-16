"""命令行壳：`python -m operator_agent prepare|verify|capabilities`

为什么要有 CLI（`docs/dsh-plugin-evaluation.md` §6.2 Phase 0）：

外层（DSH 插件 / MCP server / 任何脚本）需要一个**稳定的进程契约**，而不是 import 本仓
的内部对象。这个入口只保证三件事：

1. **stdout 只有一行 JSON**（判定层的进度输出被 `hitl_tools` 收进 run 目录）；
2. **退出码**：0 = 判完了（哪怕候选没过），2 = 被拒绝（可归因的 `error`），1 = 意外；
3. **不猜**：拒绝时给 `error` + `detail`，不给「看起来像成功」的空壳。

用法：

    python -m operator_agent capabilities
    op_workspace=$(mktemp -d)
    python -m operator_agent prepare --request "把 64x64x64 的 fp32 矩阵乘法写成算子" \\
        --shapes 64,64,64 --run-dir "$op_workspace/run"
    python -m operator_agent verify --run-dir "$op_workspace/run" --code-file cand.py --stop-after L2
    # 六环节人时表（阶段 A「人在哪些环节出现」的当场读数，与机器秒分列）
    python -m operator_agent ledger-new  --run-dir "$op_workspace/run"
    python -m operator_agent ledger-fill --run-dir "$op_workspace/run" \\
        --stage analyze --involved yes --action-taken "读 L3 回执并判是否值得再跑" \\
        --reason "门槛在 ±3% 刀刃上" --minutes-band 5-15
    python -m operator_agent ledger-report --run-dir "$op_workspace/run"

子命令：capabilities / prepare / preflight / verify / training-repro / status / cancel /
usage-reconcile / ledger-{new,fill,report}。

与 `benchmarks/demos/demo_hitl_chain.py` 的关系：那个演示给人看；这个 CLI 给程序调。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ..app.hitl_tools import (CANDIDATE_ORIGINS, ToolError, autonomous_status, cancel_task, capabilities,
                         noise_preflight, prepare, reconcile_usage)
from ..core import human_ledger
from ..core.human_ledger import LedgerError


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="operator_agent", allow_abbrev=False,
                                description="算子开发判定层的一次一回合 CLI")
    sub = p.add_subparsers(dest="action", required=True)

    model = sub.add_parser("model", help="复算模型策略和安装态性能")
    operations = model.add_subparsers(dest="operation", required=True)
    analysis = operations.add_parser("windows", help="复算 H20 独立窗口噪声和启动成本")
    analysis.add_argument("--root", type=Path, required=True)
    analysis.add_argument("--json-out")
    replay = operations.add_parser("replay")
    replay.add_argument("--bundle", required=True, type=Path)
    replay.add_argument("--sha256", help="核对示例包整体摘要")
    replay.add_argument("--json-out")

    cap = sub.add_parser("capabilities", help="不跑活：这台机器上这个壳能做什么")
    cap.add_argument("--json-out", help="同时写一份 JSON 到文件")

    pf = sub.add_parser("preflight", help="一条命令：这个窗口能不能给出可判的性能读数（不判候选）")
    pf.add_argument("--reps", type=int, default=5,
                    help="同一参照核连跑几次（>=3）；回执里记原始读数")
    pf.add_argument("--repeat", type=int, default=8,
                    help="每个 episode 内采样几次（--shape 时有效，默认 8）")
    pf.add_argument("--dtype", default="fp16", choices=["fp16", "fp32"],
                    help="--shape 时探针的 dtype（默认 fp16）")
    pf.add_argument("--op", default="matmul",
                    choices=["matmul", "layernorm", "attention", "fused_layernorm_residual"],
                    help="--shape 时的探针算子（默认 matmul；layernorm 用 M,N；attention 用 B,H,S,D）")
    pf.add_argument("--causal", action="store_true",
                    help="attention 探针用因果 mask（默认全注意力）")
    pf.add_argument("--shape", default=None,
                    help="M,N,K（matmul）/ B,H,S,D（attention）：用目标尺寸的 triton 探针"
                         "（仅 backend=ssh），走与候选核同一条 CUDA event 通道")
    pf.add_argument("--planned-effect-pct", type=float, default=None,
                    help="你打算判别的效应（百分点，如 5 表示 5%%）；给了才能回答"
                         "「这次配对看不看得出这么大」")
    pf.add_argument("--backend", default="local", choices=["mock", "local", "ssh", "fake"])
    pf.add_argument("--host", help="ssh 后端的主机（~/.ssh/config 别名即可）")
    pf.add_argument("--port", type=int, default=None)
    pf.add_argument("--user", default=None)
    pf.add_argument("--key-path", default=None)
    pf.add_argument("--work-dir", default=None)
    pf.add_argument("--timeout", type=int, default=300)
    pf.add_argument("--persistent", action="store_true")
    pf.add_argument("--json-out", help="同时写一份 JSON 到文件")

    rec = sub.add_parser("usage-reconcile",
                         help="对账两臂的模型计量：插件侧读账本，另一侧读声明的 arm log")
    rec.add_argument("--run-dir", required=True,
                     help="插件侧臂的 run 目录（含 host-task-policy.json 与 host-model-budget.json）")
    rec.add_argument("--a", required=True, dest="arm_a_path",
                     help="另一臂的 arm log（JSON；契约见 docs/testing/v08-arm-metering.md）")
    rec.add_argument("--plugin-arm", default='B',
                     help="插件侧账本属于哪个臂（默认 B；A/C 工作流轮用 C）。只改回执里的臂名，"
                          "不改任何判据")
    rec.add_argument("--json-out", help="同时写一份 JSON 到文件")

    pre = sub.add_parser("prepare", help="把一份声明冻结成可复算的回合")
    pre.add_argument("--request", help="自然语言请求")
    pre.add_argument("--declaration", help="声明 JSON 文件（与上面的参数二选一/覆盖）")
    pre.add_argument("--shapes", action="append", default=[],
                     help="形状，可重复；如 --shapes 64,64,64")
    pre.add_argument("--operator", default=None,
                     help="算子类型（闭合词表）；不给则由 request 在**本层**起草")
    pre.add_argument("--hardware", default=None)
    pre.add_argument("--dsl", default=None)
    pre.add_argument("--precision", default=None)
    pre.add_argument("--min-speedup", type=float, default=None)
    pre.add_argument("--require-cap", action="append", default=[],
                     help="执行侧必须具备的能力，可重复（如 real_device）")
    pre.add_argument("--framework", default=None)
    pre.add_argument("--run-dir", required=True, help="回合目录（调用方拥有布局）")
    # 2026-12-08：`legacy` 工作流模式退役后，**验证必须有界** —— verify 要求这个目录
    # 是一个带预算的 host 任务。所以 CLI 的 prepare 与 MCP 的 `operator_prepare`
    # 对齐：默认就建一个有界任务，额度可用命令行改。
    pre.add_argument("--max-verifications", type=int, default=6,
                     help="本任务允许的验证次数（含预留的独立终评那一次）")
    pre.add_argument("--wall-clock-s", type=float, default=600.0,
                     help="本任务的墙钟上限（秒）")
    pre.add_argument("--json-out", help="同时写一份 JSON 到文件")

    ver = sub.add_parser("verify", help="对一份候选源码做判定（不生成、不修复、不搜索）")
    ver.add_argument("--run-dir", required=True)
    ver.add_argument("--code-file", help="候选源码文件")
    ver.add_argument("--code", help="候选源码（短片段用）")
    ver.add_argument("--code-stdin", action="store_true", help="从 stdin 读候选源码")
    ver.add_argument("--candidate-origin", choices=list(CANDIDATE_ORIGINS), default=None,
                     help="候选来源（归因，不进判据）；不给则回包记 undeclared")
    ver.add_argument("--stop-after", choices=["L1", "L2", "L3"], default=None)
    ver.add_argument("--backend", default="mock", choices=["mock", "local", "ssh", "fake"])
    ver.add_argument("--host", help="ssh 后端的主机（~/.ssh/config 别名即可）")
    ver.add_argument("--port", type=int, default=None)
    ver.add_argument("--user", default=None)
    ver.add_argument("--key-path", default=None)
    ver.add_argument("--work-dir", default=None)
    ver.add_argument("--timeout", type=int, default=300)
    ver.add_argument("--persistent", action="store_true",
                     help="SSH 常驻会话（doc 62）；默认关")
    ver.add_argument("--target-gflops", type=float, default=0.0)
    ver.add_argument("--json-out", help="同时写一份 JSON 到文件")

    train = sub.add_parser('training-repro', help='从训练快照导出单卡 Linear dX 回归包')
    train.add_argument('--snapshot', required=True, help='训练快照 JSON 路径')
    train.add_argument('--defect-file', required=True, help='缺陷版 kernel(dY, W) 源码')
    train.add_argument('--run-dir', required=True, help='新的任务目录')
    train.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    train.add_argument('--backend', choices=['local', 'ssh'], default='local')
    train.add_argument('--host', help='SSH 目标主机或 ~/.ssh/config 别名')
    train.add_argument('--port', type=int)
    train.add_argument('--user')
    train.add_argument('--key-path')
    train.add_argument('--gpu', help='SSH 执行的 GPU 编号或 UUID')
    train.add_argument('--remote-python')
    train.add_argument('--remote-root')
    train.add_argument('--timeout', type=float, default=60)
    train.add_argument('--json-out')

    # 选样与复验是 Agent 侧的两步，CLI 同样给得出 —— 人要走同一条链时不必绕开工具面。
    select = sub.add_parser('training-repro-select',
                            help='在目标设备上从采集目录选样，产出可导入的快照')
    select.add_argument('--capture-dir', required=True, help='采集目录（capture.json 与 sample-*.npz）')
    select.add_argument('--defect-file', required=True, help='缺陷版 kernel(dY, W) 源码')
    select.add_argument('--run-dir', required=True, help='新的任务目录')
    select.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    select.add_argument('--backend', choices=['local', 'ssh'], default='local')
    select.add_argument('--host', help='SSH 目标主机或 ~/.ssh/config 别名')
    select.add_argument('--port', type=int)
    select.add_argument('--user')
    select.add_argument('--key-path')
    select.add_argument('--gpu', help='SSH 执行的 GPU 编号或 UUID')
    select.add_argument('--remote-python')
    select.add_argument('--remote-root')
    select.add_argument('--timeout', type=float, default=60)
    select.add_argument('--json-out')

    verify = sub.add_parser('training-repro-verify',
                            help='用导出的回归包复验一份候选修复版')
    verify.add_argument('--run-dir', required=True, help='导出训练复现的任务目录')
    verify.add_argument('--code-file', required=True, help='候选修复版 kernel(dY, W) 源码')
    verify.add_argument('--artifact-dir', help='回归包目录；省略时取本任务最后一次导出')
    verify.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    verify.add_argument('--backend', choices=['local', 'ssh'], default='local')
    verify.add_argument('--host', help='SSH 目标主机或 ~/.ssh/config 别名')
    verify.add_argument('--port', type=int)
    verify.add_argument('--user')
    verify.add_argument('--key-path')
    verify.add_argument('--gpu', help='SSH 执行的 GPU 编号或 UUID')
    verify.add_argument('--remote-python')
    verify.add_argument('--remote-root')
    verify.add_argument('--timeout', type=float, default=60)
    verify.add_argument('--json-out')

    finalize = sub.add_parser('training-repro-finalize',
                               help='独立终评给训练复现任务封账并产出最终交付')
    finalize.add_argument('--run-dir', required=True, help='导出训练复现的任务目录')
    finalize.add_argument('--visible-receipt', required=True,
                           help='可见回归包的独立终评回执 JSON')
    finalize.add_argument('--held-out-receipt', required=True,
                           help='预留额外输入的独立终评回执 JSON')
    finalize.add_argument('--json-out')

    st = sub.add_parser("status", help="查任务/工具调用状态（含 cancelled/lost）")
    st.add_argument("--run-dir", required=True)
    st.add_argument("--invocation-id")
    st.add_argument("--json-out", help="同时写一份 JSON 到文件")
    cancel = sub.add_parser('cancel', help='按 run/invocation 请求取消，再用 status 确认终态')
    cancel.add_argument('--run-dir', required=True)
    cancel.add_argument('--invocation-id', required=True)
    cancel.add_argument('--json-out')

    jmig = sub.add_parser('journal-migrate',
                          help='把「账本之前」的旧相位文件搬进任务账本（只搬已发生的事实）')
    jmig.add_argument('--run-dir', required=True)
    jmig.add_argument('--dry-run', action='store_true', help='只报要搬什么，不写')
    jmig.add_argument('--json-out')

    japp = sub.add_parser('journal-append',
                          help='（插件用）往任务账本追加一条事件：stdin 给 JSON，回一条已写入的事件')
    japp.add_argument('--run-dir', required=True)
    japp.add_argument('--event', help='事件 JSON；缺省从 stdin 读。kind 必填')
    japp.add_argument('--json-out')

    led_new = sub.add_parser('ledger-new', help='在一个 run 目录里建一张六环节人时表（全部 unknown）')
    led_new.add_argument('--run-dir', required=True)
    led_new.add_argument('--json-out')
    led_fill = sub.add_parser('ledger-fill', help='填一格：人是否介入 / 做了什么 / 为什么 / 量级档')
    led_fill.add_argument('--run-dir', required=True)
    led_fill.add_argument('--stage', required=True,
                          help='| '.join(human_ledger.STAGES))
    led_fill.add_argument('--involved', choices=list(human_ledger.INVOLVED_VALUES),
                          help='不传表示「没问过」——保持 unknown，不等于 no')
    led_fill.add_argument('--action-taken', dest='action_taken', help='人具体做了什么')
    led_fill.add_argument('--reason', help='为什么必须人出手（干预原因单独记）')
    led_fill.add_argument('--minutes-band', dest='minutes_band',
                         choices=list(human_ledger.MINUTE_BANDS),
                         help='自报量级档，只准填档不准填分钟')
    led_fill.add_argument('--json-out')
    led_rep = sub.add_parser('ledger-report', help='打印人自报档与机器秒两列（不合算，不折叠）')
    led_rep.add_argument('--run-dir', required=True)
    led_rep.add_argument('--machine-wall-json', dest='machine_wall_json',
                         help='按环节给的机器秒数 JSON；缺则整列留空而不是补 0')
    led_rep.add_argument('--json-out')
    return p


def _declaration_from_args(args) -> dict:
    decl: dict = {}
    if args.declaration:
        decl.update(json.loads(Path(args.declaration).read_text(encoding="utf-8")))
    if args.request is not None:
        decl["request"] = args.request
    if args.shapes:
        shapes = []
        for item in args.shapes:
            parts = [p for p in item.replace("x", ",").split(",") if p.strip()]
            shapes.append([int(p) for p in parts])
        decl["shapes"] = shapes
    if getattr(args, "operator", None) is not None:
        decl["operator"] = args.operator
    for key, value in (("hardware", args.hardware), ("dsl", args.dsl),
                       ("precision", args.precision),
                       ("min_speedup", args.min_speedup),
                       ("framework", args.framework)):
        if value is not None:
            decl[key] = value
    if args.require_cap:
        decl["required_caps"] = list(args.require_cap)
    # CLI 是**宿主适配层**：自然语言理解发生在这里，不发生在冻结路径里。
    # 补出来的值以显式字段写进声明（落在 declaration.json，可审计）—— `build_task`
    # 只认显式字段，它不知道这些值是怎么来的，也不需要知道。
    missing = [k for k in ("operator", "precision") if k not in decl]
    if missing and decl.get("request"):
        from .hitl_tools import draft_from_request
        draft = draft_from_request(decl["request"])
        for key in missing:
            decl[key] = draft[key]
    return decl


def _read_code(args) -> str:
    sources = [bool(args.code_file), bool(args.code), bool(args.code_stdin)]
    if sum(sources) != 1:
        raise ToolError("code_source_ambiguous",
                        "code-file / code / code-stdin 里必须且只能给一个")
    if args.code_file:
        return Path(args.code_file).read_bytes().decode("utf-8")
    if args.code:
        return args.code
    return sys.stdin.read()


def _journal_append(args):
    """唯一的跨进程追加入口：**`rev` 的分配与落盘只在 `task_journal.append` 一处**。

    为什么要一个 CLI 入口而不是让插件自己写文件：`rev` 是「读当前最大值 + 1」，两侧
    各读各的会撞号；而且 JS 的目录锁（`mkdir`）与 Python 的 `flock` 不是同一个互斥
    协议，同名的 `.lock` 提供不了共同互斥。所以写入这件事只有 Python 能做，插件提交。

    拒绝时回 `ok:false` + 稳定 code（CLI 退出码 2），不静默变成空操作。
    """
    from ..core import task_journal as journal
    raw = args.event if args.event is not None else sys.stdin.read()
    try:
        event = json.loads(raw or "")
    except ValueError as exc:
        return dict(ok=False, error='invalid_event', detail=f'事件不是合法 JSON: {exc}')
    if not isinstance(event, dict) or not isinstance(event.get('kind'), str):
        return dict(ok=False, error='invalid_event', detail='事件必须是带 kind 的对象')
    fields = dict(event)
    kind = fields.pop('kind')
    job_id = fields.pop('job_id', '')
    invocation = fields.pop('invocation', '')
    task_id = fields.pop('task_id', '')
    operation = fields.pop('operation', '')
    if any(not isinstance(value, str) for value in (job_id, invocation, task_id, operation)):
        return dict(ok=False, error='invalid_event',
                    detail='job_id / invocation / task_id / operation 必须是字符串')
    try:
        written = journal.append(args.run_dir, kind, task_id=task_id, job_id=job_id,
                                 invocation=invocation, operation=operation, **fields)
    except journal.JournalError as exc:
        return dict(ok=False, error=exc.code, detail=exc.detail, run_dir=args.run_dir)
    return dict(ok=True, event=written, run_dir=args.run_dir)


def _emit(payload: dict, json_out: str | None) -> None:
    text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True)
    if json_out:
        Path(json_out).write_text(text + "\n", encoding="utf-8")
    print(text)


def _read_receipt(path) -> dict:
    """读一份终评回执。读不出来就报错 —— 不拿空回执去封账。"""
    target = Path(path)
    if not target.is_file():
        raise ToolError("receipt_missing", f"终评回执不存在: {target}")
    try:
        body = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ToolError("receipt_unreadable", f"终评回执读不出来: {error}") from error
    if not isinstance(body, dict):
        raise ToolError("receipt_unreadable", f"终评回执不是一个对象: {target}")
    return body


def _ledger(args) -> dict:
    """六环节人时表的新建 / 填格 / 打印。表在 run 目录里，路径知识只有一处。"""
    path = Path(args.run_dir) / human_ledger.LEDGER_FILENAME
    if args.action == "ledger-new":
        if path.exists():
            raise ToolError("ledger_exists",
                            "%s 已有表：请编辑它而不是覆盖——已答的格子一旦被重写，"
                            "「问过并答了」就退化成「没问过」" % path)
        ledger = human_ledger.new_ledger(Path(args.run_dir).name)
        human_ledger.write_ledger(path, ledger)
        return dict(ok=True, ledger=str(path), **human_ledger.counts(ledger))
    if args.action == "ledger-fill":
        ledger = human_ledger.read_ledger(path)
        human_ledger.record(ledger, args.stage, involved=args.involved,
                            action=args.action_taken, reason=args.reason,
                            minutes_band=args.minutes_band)
        human_ledger.write_ledger(path, ledger)
        return dict(ok=True, ledger=str(path), stage=args.stage,
                    entry=ledger["entries"][args.stage], **human_ledger.counts(ledger))
    ledger = human_ledger.read_ledger(path)
    machine = None
    if args.machine_wall_json:
        machine = json.loads(Path(args.machine_wall_json).read_text(encoding="utf-8"))
    return dict(ok=True, ledger=str(path), counts=human_ledger.counts(ledger),
                rows=human_ledger.as_report_rows(ledger, machine),
                columns=("human_minutes_band", "machine_wall_s"),
                note="两列分开印：本命令不提供把量级档与秒合算的入口")


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.action == "model" and args.operation == "windows":
            from ..decide.workloads.windows import report
            try:
                payload = dict(ok=True, lengths=report(args.root))
            except (ValueError, OSError, KeyError, TypeError, AttributeError, ArithmeticError, IndexError) as exc:
                payload = dict(ok=False, error="invalid_windows", detail=str(exc),
                               outcome="insufficient_evidence")
        elif args.action == "model":
            from ..decide.workloads.bundle import replay
            try:
                payload = replay(args.bundle, args.sha256)
            except ValueError as exc:
                payload = dict(ok=False, error="invalid_model_bundle", detail=str(exc),
                               outcome="insufficient_evidence")
        elif args.action == "capabilities":
            payload = capabilities()
        elif args.action == "preflight":
            shape = ([int(part) for part in args.shape.split(",")]
                     if args.shape else None)
            payload = noise_preflight(backend=args.backend, reps=args.reps,
                                      planned_effect_pct=args.planned_effect_pct,
                                      shape=shape, op=args.op, dtype=args.dtype, repeat=args.repeat,
                                      causal=args.causal,
                                      host=args.host, port=args.port, user=args.user,
                                      key_path=args.key_path, work_dir=args.work_dir,
                                      timeout=args.timeout, persistent=args.persistent)
        elif args.action == "usage-reconcile":
            payload = reconcile_usage(args.run_dir, args.arm_a_path,
                                      plugin_arm=args.plugin_arm)
        elif args.action == "prepare":
            payload = prepare(_declaration_from_args(args), args.run_dir,
                              host_budget=dict(max_verifications=args.max_verifications,
                                               wall_clock_s=args.wall_clock_s))
        elif args.action == "status":
            payload = autonomous_status(args.run_dir, args.invocation_id)
        elif args.action == 'cancel':
            payload = cancel_task(args.run_dir, args.invocation_id)
        elif args.action == 'journal-append':
            payload = _journal_append(args)
        elif args.action == 'journal-migrate':
            from ..execute.legacy_migration import MigrationRefused, migrate
            try:
                payload = migrate(args.run_dir, dry_run=args.dry_run)
            except MigrationRefused as exc:
                payload = dict(ok=False, error=exc.code, detail=exc.detail,
                               run_dir=str(args.run_dir))
        elif args.action in ("ledger-new", "ledger-fill", "ledger-report"):
            payload = _ledger(args)
        elif args.action == 'training-repro':
            from .tool_calls import TRAINING_REPRO_TOOL, run_tool_call

            arguments = {key: value for key, value in vars(args).items()
                         if key not in ('action', 'json_out') and value is not None}
            payload = run_tool_call(TRAINING_REPRO_TOOL, arguments)
        elif args.action == 'training-repro-select':
            from .tool_calls import TRAINING_REPRO_SELECT_TOOL, run_tool_call

            arguments = {key: value for key, value in vars(args).items()
                         if key not in ('action', 'json_out') and value is not None}
            payload = run_tool_call(TRAINING_REPRO_SELECT_TOOL, arguments)
        elif args.action == 'training-repro-verify':
            from .tool_calls import TRAINING_REPRO_VERIFY_TOOL, run_tool_call

            arguments = {key: value for key, value in vars(args).items()
                         if key not in ('action', 'json_out', 'code_file') and value is not None}
            # 候选源码**内联**传过去：工具面上只有一种提交候选的方式，
            # CLI 与 Agent 走的是同一条路。
            arguments['code'] = Path(args.code_file).read_text(encoding='utf-8')
            payload = run_tool_call(TRAINING_REPRO_VERIFY_TOOL, arguments)
        elif args.action == 'training-repro-finalize':
            # 终评在**会话之外**做：可见复验通过只记「候选已提交」，封账由这里决定。
            from ..repro import finalize as finalize_module

            payload = finalize_module.finalize(
                args.run_dir,
                visible=_read_receipt(args.visible_receipt),
                held_out=_read_receipt(args.held_out_receipt))
        else:
            from ..app.tool_calls import run_tool_call
            arguments = dict(run_dir=args.run_dir, code=_read_code(args),
                             stop_after=args.stop_after, backend=args.backend,
                             target_gflops=args.target_gflops,
                             host=args.host, port=args.port, user=args.user,
                             key_path=args.key_path, work_dir=args.work_dir,
                             timeout=args.timeout, persistent=args.persistent,
                             candidate_origin=args.candidate_origin)
            # argparse uses None for omitted options. Omit them on the wire too.
            payload = run_tool_call('operator_verify', {k: v for k, v in arguments.items() if v is not None})
    except ToolError as exc:
        _emit(exc.as_dict(), getattr(args, "json_out", None))
        return 2
    except LedgerError as exc:
        # 人时表的拒绝要能自我纠正：消息里带合法取值，调用方不用猜
        _emit({"ok": False, "error": "ledger_refused", "detail": str(exc)},
              getattr(args, "json_out", None))
        return 2
    except (OSError, json.JSONDecodeError) as exc:
        _emit({"ok": False, "error": "io_error", "detail": repr(exc)},
              getattr(args, "json_out", None))
        return 2
    _emit(payload, getattr(args, "json_out", None))
    if payload.get('phase') == 'cancelled':
        return 130
    # 判完了就是 0 —— 候选没过不是 CLI 的失败（那在 payload 里）。
    return 0 if payload.get("ok") else 2


if __name__ == "__main__":
    sys.exit(main())
