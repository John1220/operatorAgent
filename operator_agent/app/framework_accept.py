"""框架验收的 MCP 和 CLI 入口。

两者共用证据绑定、冻结判据检查和结论入账。测量驱动随 `operator_agent.framework`
发行，本地测量可安装 `[framework]` 依赖，SSH 后端在远端执行测量。

2026-12-08 起这一层还负责三件**可查**的事：

* 尝试状态落 `run_dir/framework-accept.json`：先写 `in_flight`（含全部调用参数），
  再按结果改成 `completed` / `refused` / `timeout` / `cancelled` / `failed`。
  超时或取消于是**留得下状态**，而不是进程一断就只剩一句「没有决定」。
* 完整回执原样落进同一个文件（`receipt` + `receipt_sha256`），`status` 与 `resume`
  据此查回 —— 以前回执只活在一次工具回包里，会话一断就没了。
* 输入清单按内容寻址封存（`framework-inputs-<sha16>.json`），重测时不必再向宿主
  要一遍「当初那份清单」，恢复给出的下一步因此是**可执行**的。
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Optional

#: 尝试状态与完整回执的落点。`status` / `resume` / `plan` 读的都是这一份。
STATUS_FILE = 'framework-accept.json'
STATUS_SCHEMA = 'operator-framework-accept-status-v1'
#: 输入清单按内容寻址封存：同一份清单恒定落在同一个文件，重测不会「拿错版本」。
INPUTS_PREFIX = 'framework-inputs-'
DEFAULT_ADAPTER = "operator_agent.framework.adapters.sdpa_mha:make"
#: 执行目标（测量在哪台机器、用哪个解释器、选哪张卡）。缺的就是宿主必须补的。
TARGET_KEYS = ('backend', 'host', 'user', 'port', 'key_path', 'work_dir',
               'python', 'timeout', 'cuda_visible_devices')
#: 尝试终态词表（闭合）。`in_flight` 不是终态 —— 进程被杀掉时它就是最后一条记录。
ATTEMPT_STATES = ('in_flight', 'completed', 'refused', 'timeout', 'cancelled', 'failed')


def _import_driver():
    """取出测量驱动。分成一个函数是为了让测试能替换它（而不是靠 import 魔法）。

    2026-12-07 起驱动随包发行（`operator_agent.framework.from_run`），所以「发行环境里
    没有驱动」不再是常态。它当初是个真问题：`benchmarks/` 是研究场，不进 wheel，于是装
    出来的包里这个工具**永远**回 `framework_driver_unavailable` —— 一个只在仓库树里存在
    的能力，不能算产品能力。

    现在剩下的真实缺口只有一个：这一层要 torch 才能真的跑模型前向，而控制面是零第三方
    依赖的。装不装由用户决定，缺了要说清楚装什么（见 `accept` 里的 `ImportError` 分支）。
    """
    from operator_agent.framework import from_run as driver
    return driver


def _receipt_digest(receipt) -> str:
    """完整回执的摘要：按规范化 JSON 算，读回时用同一函数重算即可核对。"""
    try:
        payload = json.dumps(receipt, ensure_ascii=False, sort_keys=True,
                             separators=(',', ':'), allow_nan=False)
    except (TypeError, ValueError):
        payload = json.dumps(receipt, ensure_ascii=False, sort_keys=True,
                             separators=(',', ':'), default=str)
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()


def _status_path(run) -> Path:
    return Path(run) / STATUS_FILE


def _legacy_job_id(run, source, decision, inputs_sha) -> Optional[str]:
    """旧格式（顶层 `receipt`）那条回执，能**唯一确认**是账本哪一次尝试就返回它的 `job_id`。

    为什么要确认：迁移进来的旧记录没有 `attempt_id`，读回按账本 `job_id` 查不到，就会退回
    「三格取最新」——同一终评轮上重测过时，那一步会拿到后来那份回执（评审 2026-12-08
    复现：账本 `keep_reference`、回执 `adopt_candidate`）。

    确认不了（账本里不止一条三格全同、或决定性字段也对得上）就返回 None：迁移记录标成
    未绑定，读回按「回执缺失」处理，不拿后来的尝试顶替。
    """
    from ..core import task_journal
    try:
        rows = task_journal.framework_decisions(run)
    except task_journal.JournalError:
        return None
    matches = [row for row in rows
               if row.get('verification_round') == source.get('verification_round')
               and row.get('source_hash') == source.get('source_hash')
               and row.get('contract_hash') == source.get('contract_hash')
               and row.get('decision') == decision
               and (not inputs_sha or row.get('inputs_sha256') in (None, inputs_sha))]
    if len(matches) != 1:
        return None
    job_id = matches[0].get('job_id')
    return job_id if isinstance(job_id, str) and job_id else None


def _read_status(run) -> Optional[dict]:
    """读尝试状态与回执。读不出来就 None —— 不猜、不替它补一份。"""
    path = _status_path(run)
    if path.is_symlink() or not path.is_file():
        return None
    try:
        value = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    if not isinstance(value, dict) or value.get('schema') != STATUS_SCHEMA:
        return None
    return value


def _write_status(run, status) -> bytes:
    """原子替换整个状态文件，返回写下去的那份字节（`receipt_sha256` 就按它算）。"""
    path = _status_path(run)
    if path.is_symlink():
        raise OSError('framework status file must not be a symlink')
    try:
        payload = json.dumps(status, ensure_ascii=False, sort_keys=True,
                             separators=(',', ':'), allow_nan=False).encode('utf-8')
    except (TypeError, ValueError):
        # 回执里出现 NaN / 非 JSON 类型：照实写下去（与 MCP 回包同一口径），
        # 摘要按**实际字节**算，读回时不会对不上。
        payload = json.dumps(status, ensure_ascii=False, sort_keys=True,
                             separators=(',', ':'), default=str).encode('utf-8')
    staging = path.with_name(f'.{STATUS_FILE}.{os.getpid()}.tmp')
    descriptor = os.open(staging, os.O_CREAT | os.O_WRONLY | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
    try:
        os.write(descriptor, payload)
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    os.replace(staging, path)
    return payload


def _seal_inputs(run, inputs_bytes: bytes) -> dict:
    """把这次真正测量的输入清单按内容寻址封进 run_dir。"""
    digest = hashlib.sha256(inputs_bytes).hexdigest()
    path = Path(run) / f'{INPUTS_PREFIX}{digest[:16]}.json'
    if not path.exists():
        from ..core.run_layout import write_once_artifact
        try:
            write_once_artifact(path, inputs_bytes)
        except FileExistsError:
            pass
    # 落盘后核一次：宁可报「封存失败」，也不拿一份读不回来的清单去重测。
    if path.is_symlink() or path.read_bytes() != inputs_bytes:
        raise OSError(f'sealed inputs do not match the measured bytes: {path}')
    return dict(path=str(path), sha256=digest)


def _sealed_inputs(run, frozen_sha: Optional[str], recorded: Optional[dict]) -> Optional[dict]:
    """run_dir 里可用的那份封存清单：优先冻结哈希，其次上次尝试记下的那份。

    2026-12-08：prepare 也可以登记清单（`operator_prepare(framework_inputs=…)`），那时
    还没有任何尝试记录 —— 所以这里**扫目录**，按内容核哈希，不依赖状态文件里的记录。
    """
    candidates = []
    if isinstance(frozen_sha, str):
        candidates.append(frozen_sha)
    if isinstance(recorded, dict) and isinstance(recorded.get('sha256'), str):
        candidates.append(recorded['sha256'])
    for digest in candidates:
        path = Path(run) / f'{INPUTS_PREFIX}{digest[:16]}.json'
        if path.is_symlink() or not path.is_file():
            continue
        try:
            data = path.read_bytes()
        except OSError:
            continue
        if hashlib.sha256(data).hexdigest() == digest:
            return dict(path=str(path), sha256=digest)
    # 既没冻结哈希、也没有尝试记录：prepare 登记的那份只能在目录里找。
    # **只在恰好一份时**才认 —— 多份就是「不知道该用哪份」，那要宿主明确给。
    found = []
    for path in sorted(Path(run).glob(f'{INPUTS_PREFIX}*.json')):
        if path.is_symlink() or not path.is_file():
            continue
        try:
            data = path.read_bytes()
        except OSError:
            continue
        digest = hashlib.sha256(data).hexdigest()
        if path.name == f'{INPUTS_PREFIX}{digest[:16]}.json':
            found.append(dict(path=str(path), sha256=digest))
    return found[0] if len(found) == 1 else None


def _check_inputs_identity(sealed, receipt, *, required: bool) -> None:
    """回执报出的输入清单哈希必须等于**封存那份**。

    评审复现（2026-12-08）：封存之后把调用方传入的原文件换掉，SSH 分支仍上传原路径，
    远端量的是另一份输入，回执的输入哈希与契约不同，任务却照样封账。修法两条：
    上传**封存字节**（上面那一行），以及入账前**再核一次**回执报出的哈希 —— 路上被换
    也好、远端读错也好，都在这一格被拦住。
    """
    from .hitl_tools import ToolError
    reported = (receipt.get('candidate') or {}).get('inputs_sha256')
    if not isinstance(reported, str):
        if required:
            raise ToolError(
                'framework_inputs_unverified',
                '回执没有报出输入清单哈希 —— 无法证明测的是封存那份输入，拒判',
                extra={'sealed_sha256': sealed['sha256']})
        return
    if reported != sealed['sha256']:
        raise ToolError(
            'framework_inputs_mismatch',
            '回执报出的输入清单哈希与封存那份不同 —— 测的不是同一份输入，拒判',
            extra={'sealed_sha256': sealed['sha256'], 'reported': reported})


def _attempt_record(state, *, verification_round, arguments, inputs=None, error=None,
                    started_at=None, finished_at=None) -> dict:
    record = dict(state=state, verification_round=verification_round,
                  arguments={key: value for key, value in arguments.items()
                             if key not in ('run_dir',)},
                  started_at=started_at, finished_at=finished_at)
    if inputs is not None:
        record['inputs'] = dict(inputs)
    if error is not None:
        record['error'] = dict(error)
    return record


def _begin_attempt(run, verification_round, arguments, inputs) -> Optional[str]:
    """先落「在飞」：状态文件 + 账本 queued/started。返回 job_id（落不了就 None）。

    顺序是刻意的 —— 远端测量要跑几十秒到几分钟，这段时间里进程可能被杀。开始之前
    就把「正在进行、参数是什么」写下去，超时/取消/崩溃之后 `status` 与 `resume` 才有
    东西可查；否则只剩一句「没有决定」，谁也说不清是还没做还是做失败了。
    """
    from ..core import task_journal
    import uuid
    started_at = time.time()
    try:
        status = _read_status(run) or {}
        status.update(schema=STATUS_SCHEMA, updated_at=started_at, inputs=dict(inputs))
        status['attempt'] = _attempt_record('in_flight', verification_round=verification_round,
                                            arguments=arguments, inputs=inputs,
                                            started_at=started_at)
        _write_status(run, status)
    except (OSError, ValueError, TypeError):
        pass                                    # 状态文件写不进去不阻断验收；账本仍会记
    try:
        events = task_journal.read_events(run)
        if not events:
            return None
        phase = task_journal.fold(events)['task']['phase']
        if phase == 'closed':
            return None
        if phase == 'prepared':
            task_journal.append(run, 'task_activated')
        job_id = uuid.uuid4().hex
        task_journal.append(run, 'job_queued', job_id=job_id, invocation=job_id,
                            operation='framework_accept', tool='operator_framework_accept')
        task_journal.append(run, 'job_started', job_id=job_id, invocation=job_id,
                            operation='framework_accept')
        return job_id
    except task_journal.JournalError:
        return None


def _finish_attempt(run, job_id, *, outcome, result='none', result_reason=None,
                    framework=None, budget=None, stopped_reason=None) -> None:
    """把这次尝试收成账本里的一个终态。记账被拒不阻断验收（沿用原纪律）。"""
    if job_id is None:
        return
    from ..core import task_journal
    fields = {}
    if framework is not None:
        fields['framework'] = framework
    if budget is not None:
        fields['budget'] = {'host_task': budget}
    if result_reason is not None:
        fields['result_reason'] = result_reason
    if stopped_reason is not None:
        fields['stopped_reason'] = stopped_reason
    try:
        task_journal.append(run, 'job_finished', job_id=job_id, invocation=job_id,
                            operation='framework_accept', outcome=outcome,
                            result=result, **fields)
    except task_journal.JournalError:
        pass


def _end_attempt(run, *, state, verification_round, arguments, inputs, error,
                 started_at, job_id, outcome, result='none', result_reason=None,
                 stopped_reason=None, receipt=None) -> None:
    """把终态写进状态文件并收账本。记录失败**不掩盖**原始错误（调用方照原样抛）。"""
    finished_at = time.time()
    try:
        status = _read_status(run) or {}
        status.update(schema=STATUS_SCHEMA, updated_at=finished_at)
        if inputs is not None:
            status['inputs'] = dict(inputs)
        status['attempt'] = _attempt_record(state, verification_round=verification_round,
                                            arguments=arguments, inputs=inputs, error=error,
                                            started_at=started_at, finished_at=finished_at)
        if receipt is not None:
            status['receipt'] = receipt
        _write_status(run, status)
    except (OSError, ValueError, TypeError):
        pass
    _finish_attempt(run, job_id, outcome=outcome, result=result,
                    result_reason=result_reason, stopped_reason=stopped_reason)



def accept(run_dir, verification_round, inputs, *, adapter: Optional[str] = None,
           warmup: int = 3, repeat: int = 20, min_forward_gain_pct: float = 1.0,
           backend: str = 'local', host: Optional[str] = None, user: Optional[str] = None,
           port: Optional[int] = None, key_path: Optional[str] = None,
           work_dir: Optional[str] = None, python: str = 'python3',
           timeout: int = 600, cuda_visible_devices: Optional[str] = None) -> dict:
    """从冻结证据跑一次框架验收，返回决定与下一步。

    `adapter` 是 `module:factory`；缺省是仓库内那份 MHA 适配器。第二个调用点
    （softmax 头）只需换这个值，其余一行不改 —— 槽集由适配器自己声明。

    `min_forward_gain_pct` 与**可分辨带宽**是两件事：门槛是契约声明的「要达到多少」，
    带宽是这一档测量能分辨的最小差异（`measurement.NOISE_BAND`：valid 0.1% / degraded
    0.4%）。采用要求**同时**满足两者。因此把门槛声明得比带宽还窄的契约（例如 0.01%）
    在这台机器上永远判不出 `adopt_candidate` —— 这是有意的（噪声比门槛宽时没有可用的
    收益结论），写契约时要照这个口径填。
    """
    from .hitl_tools import ToolError

    driver = _import_driver()
    run = Path(run_dir)
    if not run.is_dir():
        raise ToolError("run_dir_missing", f"run 目录不存在: {run}")
    inputs_path = Path(inputs)
    if not inputs_path.is_file():
        raise ToolError("inputs_missing", f"框架输入清单不存在: {inputs_path}")
    spec = adapter or DEFAULT_ADAPTER
    # 判据不可改：契约冻结了框架验收判据 ⇒ 运行时参数与输入清单哈希必须与它一致，否则拒判。
    # 放在测量之前 —— 不要为一份已经漂了的判据白跑一次真机测量。参考臂身份只有跑完才观测
    # 得到，留给测量后的 _check_baseline_identity。
    # **清单只读一次**：这里读到的字节既用于核对冻结哈希，也原样交给测量。
    # 以前是「检查读一遍、驱动再读一遍」，两次之间文件被换掉，就会拿 A 的哈希去给 B
    # 的读数作保（2026-12-07 实测：检查时 12f3c278…、测量时 b57f2977…，无人发现）。
    inputs_bytes = inputs_path.read_bytes()
    arguments = dict(run_dir=str(run), verification_round=verification_round,
                     inputs=str(inputs_path), adapter=spec, warmup=warmup, repeat=repeat,
                     min_forward_gain_pct=min_forward_gain_pct, backend=backend, host=host,
                     user=user, port=port, key_path=key_path, work_dir=work_dir,
                     python=python, timeout=timeout,
                     cuda_visible_devices=cuda_visible_devices)
    started_at = time.time()

    def refuse(error, *, state='refused', outcome='failed', result='none',
               result_reason=None, stopped_reason=None, sealed=None, job_id=None):
        """把这次尝试的终态写下去，再把**原始**错误照原样抛出去。"""
        _end_attempt(run, state=state, verification_round=verification_round,
                     arguments=arguments, inputs=sealed,
                     error=dict(code=getattr(error, 'code', type(error).__name__),
                                detail=getattr(error, 'detail', str(error))),
                     started_at=started_at, job_id=job_id, outcome=outcome,
                     result=result, result_reason=result_reason,
                     stopped_reason=stopped_reason or getattr(error, 'code', None))
        return error

    try:
        frozen = _check_framework_contract(run, adapter=spec, warmup=warmup, repeat=repeat,
                                           min_forward_gain_pct=min_forward_gain_pct,
                                           inputs_path=inputs_path, inputs_bytes=inputs_bytes)
    except ToolError as error:
        raise refuse(error) from error

    try:
        sealed = _seal_inputs(run, inputs_bytes)
    except OSError as error:
        raise ToolError('framework_inputs_unsealed',
                        f'输入清单封不进 run_dir，重测会拿不到同一份：{error}') from error

    job_id = _begin_attempt(run, verification_round, arguments, sealed)

    try:
        source = driver.load_candidate(run, verification_round)
        if backend == 'ssh':
            # 上传**封存那份**，不再上传调用方传入的原路径：原文件在封存之后被换掉时，
            # 远端量到的就不是契约冻结的那份输入（评审 2026-12-08 复现）。
            receipt = _accept_on_host(source, Path(sealed['path']), spec=spec, warmup=warmup,
                                      repeat=repeat, min_forward_gain_pct=min_forward_gain_pct,
                                      host=host, user=user, port=port, key_path=key_path,
                                      work_dir=work_dir, python=python, timeout=timeout,
                                      cuda_visible_devices=cuda_visible_devices)
        elif backend == 'local':
            receipt = driver.run_from_source(source, Path(sealed['path']), adapter=spec,
                                             warmup=warmup,
                                             repeat=repeat, inputs_bytes=inputs_bytes,
                                             min_forward_gain_pct=min_forward_gain_pct)
        else:
            raise ToolError("framework_backend",
                            f"unknown backend {backend!r}; use 'local' or 'ssh'")
    except driver.CandidateLoadError as error:
        # 证据侧与接缝侧的拒绝都用**它自己的 code** 透出（evidence_drift /
        # contract_drift / l2_not_passed / candidate_runtime_mismatch），
        # 宿主据此决定是重跑、重新准备，还是先修候选。
        mapped = ToolError(error.code, error.detail, extra=error.as_dict())
        raise refuse(mapped, sealed=sealed, job_id=job_id) from error
    except ToolError as error:
        # 远端超时/传输失败/回执对不上都属于这一支。超时**不是**「候选不行」：
        # 远端可能还在跑，所以账本记 `unknown` + `stopped_before_receipt`，
        # 状态文件记 `timeout` —— 恢复时看得到「上次没等到回执」，而不是「没有决定」。
        timed_out = error.code in ('remote_timeout',)
        raise refuse(error, sealed=sealed, job_id=job_id,
                     state='timeout' if timed_out else 'failed',
                     outcome='failed', result='unknown' if timed_out else 'none',
                     result_reason='stopped_before_receipt' if timed_out else None) from error
    except ImportError as error:
        # 这一层要真的跑一遍模型前向，所以它要 torch；而 `operator_agent` 的控制面是零
        # 第三方依赖的。「装不装 torch」是用户的选择，缺了就得给一个照着做就能好的 code，
        # 而不是把 ImportError 混进「测量失败」——那会让宿主以为证据或源码有问题。
        missing = getattr(error, "name", "") or ""
        root = missing.split(".")[0]
        if root in ("torch", "triton"):
            mapped = ToolError(
                "framework_runtime_unavailable",
                f"框架验收需要 {root}，当前 Python 环境里没有（{error}）。"
                "装 `dsh-operator-agent[framework]`（或在该环境装 torch）后重试；"
                "算子级的验证不需要它，不受影响。",
                extra={"missing_module": missing},
            )
        else:
            # 其余 ImportError（典型：老契约里的 `benchmarks.drivers.adapters.*`）落进下面的
            # 兜底 —— **不要 `raise`**。2026-12-07 这里写成重新抛出，结果「缺 torch」分得清、
            # 「缺别的模块」照样把 MCP 打死了一遍。
            mapped = ToolError(
                "framework_execution_failed",
                f"框架验收在当前 Python 运行环境失败。{type(error).__name__}: {error}",
                extra={"exception_type": type(error).__name__},
            )
        raise refuse(mapped, state='failed', sealed=sealed, job_id=job_id) from error
    except Exception as error:                        # noqa: BLE001 — 见下
        # **兜底要兜全部，不能按异常类型枚举**。2026-12-07 两次实测各撞到一个漏网的：
        # CUDA 分配失败抛 `AssertionError`，拼错的适配器工厂名抛 `AttributeError`
        # —— 后者直接从 `serve()` 穿出去，进程退出，连后续 `ping` 都不应答。
        # 验收跑在 MCP 主进程里，任何没被映射的异常都不是「这次验收失败」，是**整个工具面
        # 掉线**。所以这里按「一律转成可归因的回执」处理，类型只作为事实记下来。
        mapped = ToolError(
            "framework_execution_failed",
            f"框架验收在当前 Python 运行环境失败。{type(error).__name__}: {error}",
            extra={"exception_type": type(error).__name__},
        )
        raise refuse(mapped, state='failed', sealed=sealed, job_id=job_id) from error
    except BaseException as error:
        # 取消（KeyboardInterrupt / CancelledError）不许被转成「测量失败」：
        # 那是宿主或用户按了停。留下 `cancelled` 状态与账本终态，再原样抛出去。
        import asyncio
        cancelled = isinstance(error, (KeyboardInterrupt, asyncio.CancelledError))
        _end_attempt(run, state='cancelled' if cancelled else 'failed',
                     verification_round=verification_round, arguments=arguments,
                     inputs=sealed, error=dict(code=type(error).__name__, detail=str(error)),
                     started_at=started_at, job_id=job_id,
                     outcome='cancelled' if cancelled else 'failed',
                     result='unknown', result_reason='stopped_before_receipt',
                     stopped_reason='cancelled' if cancelled else type(error).__name__)
        raise

    try:
        _check_baseline_identity(frozen, receipt)
        # 入账前再核一次输入身份：远端回执必须报出**封存那份**的哈希（ssh 必须是必填 ——
        # 字节是送出去再取回执的，路上可能被换；local 把同一份字节直接交给驱动，缺报不算错）。
        _check_inputs_identity(sealed, receipt, required=(backend == 'ssh'))
    except ToolError as error:
        raise refuse(error, sealed=sealed, job_id=job_id) from error

    # 回执先落盘再入账：没有回执可查的决定不该进账本（`status` / `resume` 要能查回它）。
    # **按尝试追加**，不覆盖：评审复现过「封账后再验收一次，账本决定还是第 2 轮
    # keep_reference，完整回执却变成第 1 轮 adopt_candidate」—— 读回必须按账本决定的三格
    # 身份去取对应那份，而不是取最后一次。
    try:
        status = _read_status(run) or {}
        previous_updated_at = status.get('updated_at')
        finished_at = time.time()
        status.update(schema=STATUS_SCHEMA, updated_at=finished_at, inputs=dict(sealed))
        status['attempt'] = _attempt_record(
            'completed', verification_round=verification_round, arguments=arguments,
            inputs=sealed, started_at=started_at, finished_at=finished_at)
        source = receipt.get('candidate_source') or {}
        entry = dict(attempt_id=job_id or '', finished_at=finished_at,
                     verification_round=source.get('verification_round', verification_round),
                     source_hash=source.get('source_hash'),
                     contract_hash=source.get('contract_hash'),
                     decision=(receipt.get('decision') or {}).get('decision'),
                     receipt=receipt, receipt_sha256=_receipt_digest(receipt))
        history = [row for row in (status.get('receipts') or []) if isinstance(row, dict)]
        # **旧格式那份要迁进历史**（评审 2026-12-08 复现）：升级前的完整回执只存在顶层
        # `receipt`，而读回只看 `receipts` —— 追加第一条新记录之后，旧的已封账回执就再也
        # 查不回了。迁移放在追加处而不是读回处，因为读回的兼容分支是「`receipts` 为空才看
        # 顶层」，追加一次之后它就不再生效。按摘要判重，已经迁过的不再重复。
        legacy = status.get('receipt')
        if isinstance(legacy, dict) and not any(
                row.get('receipt_sha256') == _receipt_digest(legacy) for row in history):
            legacy_source = legacy.get('candidate_source') or {}
            legacy_decision = (legacy.get('decision') or {}).get('decision')
            legacy_job = _legacy_job_id(run, legacy_source, legacy_decision,
                                        (legacy.get('candidate') or {}).get('inputs_sha256'))
            history.insert(0, dict(
                attempt_id=legacy_job or '', finished_at=previous_updated_at,
                verification_round=legacy_source.get('verification_round'),
                source_hash=legacy_source.get('source_hash'),
                contract_hash=legacy_source.get('contract_hash'),
                decision=legacy_decision,
                receipt=legacy, receipt_sha256=_receipt_digest(legacy),
                # `identity` 说明这条的 `attempt_id` 是怎么来的：`journal` = 账本唯一确认过，
                # 读回按它精确匹配；`unbound` = 确认不了 —— 读回宁可报缺失，不猜。
                identity='journal' if legacy_job else 'unbound',
                migrated_from='legacy_top_level'))
        history.append(entry)
        status['receipts'] = history
        # 迁完之后顶层那份是重复的：留着就会有两个「当前回执」，读回迟早读到旧的那个。
        status.pop('receipt', None)
        status.pop('receipt_sha256', None)
        _write_status(run, status)
    except (OSError, ValueError, TypeError) as error:
        raise ToolError('framework_receipt_unpersisted',
                        f'完整回执写不进 run_dir（{error}）—— 决定不入账，重跑一次') from error
    _journal_decision(run, verification_round, receipt, job_id=job_id)
    return receipt


def _accept_on_host(source, inputs_path, *, spec, warmup, repeat, min_forward_gain_pct,
                    host, user, port, key_path, work_dir, python, timeout,
                    cuda_visible_devices=None) -> dict:
    """把测量送到有卡的那台机器，只把回执带回来。判据仍在上面的本地流程里。

    回执回来之后**再核一次身份**：远端测的必须是本地这份证据。少了这一核，
    「远端跑的是别的东西」会以「测量结果」的样子进账本。
    """
    from operator_agent.framework import remote
    from .hitl_tools import ToolError
    try:
        receipt = remote.run_remote(
            host=host, run_dir=source.run_dir, verification_round=source.verification_round,
            inputs=inputs_path, adapter=spec, warmup=warmup, repeat=repeat,
            min_forward_gain_pct=min_forward_gain_pct, user=user, port=port,
            key_path=key_path, work_dir=work_dir, python=python, timeout=timeout,
            cuda_visible_devices=cuda_visible_devices)
    except remote.RemoteError as error:
        raise ToolError(error.code, error.detail) from error
    returned = receipt.get('candidate_source') or {}
    if (returned.get('source_hash') != source.source_hash
            or returned.get('contract_hash') != source.contract_hash):
        raise ToolError(
            'framework_evidence_mismatch',
            '远端测的不是本地这份证据：源码或契约哈希对不上，回执不能用',
            extra={'expected': {'source_hash': source.source_hash,
                                'contract_hash': source.contract_hash},
                   'returned': {'source_hash': returned.get('source_hash'),
                                'contract_hash': returned.get('contract_hash')}})
    # 回执里的 `run_dir` / `evidence_dir` 是**远端**的临时路径，对本机读者没有意义，
    # 而「给一个 run_dir 就能查到终评源码」是这条链的验收标准。改成本地路径，把远端
    # 自己说的那份原样留在 `remote.reported` 里 —— 两边都留，谁也不覆盖谁。
    normalized = dict(receipt)
    normalized['candidate_source'] = dict(returned, run_dir=str(source.run_dir),
                                          evidence_dir=str(source.evidence_dir))
    normalized['remote'] = dict(host=host, python=python,
                                cuda_visible_devices=cuda_visible_devices,
                                reported=dict(run_dir=returned.get('run_dir'),
                                              evidence_dir=returned.get('evidence_dir')))
    return normalized


def _check_framework_contract(run, *, adapter, warmup, repeat, min_forward_gain_pct,
                              inputs_path, inputs_bytes=None) -> Optional[dict]:
    """冻结契约声明了框架验收判据 ⇒ 运行时参数与输入清单哈希必须与它一致，否则拒判。

    与 `judge_tolerance_drift` 同族（判据不可改），但方向相反：容差**不进 hash**（它是
    声明×判据实现版本的函数），框架验收判据**进 hash**（纯声明的尺子）。这里只比对
    **声明过的子键** —— 没声明的子键由运行时决定（同「空声明不进」的纪律，落到子键粒度）。
    未声明（None / 无契约记录）⇒ 沿用运行时参数，向后兼容。

    `baseline`（参考臂实现身份）只有跑完才观测得到，不在这里比 —— 返回冻结块交给
    `_check_baseline_identity` 在测量后核对。返回 None = 未声明 / 无契约记录。
    """
    from .hitl_tools import ToolError
    contract_path = run / "contract.json"
    if not contract_path.is_file():
        return None  # 没有契约记录 ⇒ 不替它伪造判据；证据绑定由 driver.load_candidate 自己拒
    frozen = (json.loads(contract_path.read_text(encoding="utf-8"))
              .get("contract", {}).get("framework_accept"))
    if not frozen:
        return None
    effective = {"adapter": adapter, "warmup": warmup, "repeat": repeat,
                 "min_forward_gain_pct": min_forward_gain_pct}
    if "inputs_sha256" in frozen:
        # 输入清单哈希覆盖 batches + model 规格 + atol/rtol + p95 上限 —— 全是判据。
        # 用调用方给的那份字节（若给了），保证「核过的」与「量过的」是同一份。
        raw = inputs_bytes if inputs_bytes is not None else inputs_path.read_bytes()
        effective["inputs_sha256"] = hashlib.sha256(raw).hexdigest()
    drift = {}
    for key, frozen_value in frozen.items():
        if key == "baseline":
            continue  # 参考臂身份测量后才可知，留给 _check_baseline_identity
        current = effective.get(key)
        if key == "min_forward_gain_pct":
            match = current is not None and float(current) == float(frozen_value)
        else:
            match = current == frozen_value
        if not match:
            drift[key] = {"frozen": frozen_value, "current": current}
    if drift:
        raise ToolError(
            "framework_contract_drift",
            "运行时框架验收判据与冻结契约不一致 —— 判据被改写过，拒判",
            extra={"drift": drift})
    return frozen


def _check_baseline_identity(frozen, receipt) -> None:
    """参考臂的实现身份必须与冻结的 `baseline` 一致 —— 比的不是同一把尺就拒判。

    基线身份此前隐含在适配器里（参考臂走哪条原生实现），换适配器/换参考实现都不改契约
    哈希。声明了 `baseline` ⇒ 它进 hash，这里核对参考回执报出的实现身份
    （`reference.adapter.identity.candidate_kernel`，参考臂上这一格就是基线实现名）。
    未声明 ⇒ 不核对（向后兼容）。读不出参考身份也算漂移（失败关闭）。
    """
    from .hitl_tools import ToolError
    if not frozen or "baseline" not in frozen:
        return
    identity = ((receipt.get("reference") or {}).get("adapter") or {}).get("identity") or {}
    current = identity.get("candidate_kernel")
    if current != frozen["baseline"]:
        raise ToolError(
            "framework_contract_drift",
            "参考臂实现身份与冻结契约的 baseline 不一致 —— 比的不是同一把尺，拒判",
            extra={"drift": {"baseline": {"frozen": frozen["baseline"], "current": current}}})


def _journal_decision(run, verification_round, receipt, *, job_id=None) -> None:
    """把框架决定记进任务账本（`operation=framework_accept` 的 Job）。

    沿用账本两条纪律（见 `tool_calls._JobJournal`）：**无账本不写**——不替一个没有
    契约记录的目录伪造「已准备」；**记账被拒不阻断验收**——任务封账/账本损坏时验收
    回包照常返回，拒绝只是没记上账，不是验收失败。

    Job 的 `outcome` 回答「这次验收跑没跑成」，`framework.decision` 回答「采用/保留/
    证据不足」——两者正交：一次跑成的验收完全可以给出「保留参考」的决定。

    `job_id` 由 `_begin_attempt` 在**测量之前**就分配并落账；这里只收终态。拿不到它
    （没有账本 / 任务已封账）就整条不写 —— 不补一条「从未开始过」的 Job。
    """
    from ..core import task_journal
    if job_id is None:
        return
    try:
        cs = receipt.get('candidate_source') or {}
        cand = receipt.get('candidate') or {}
        decision = receipt.get('decision') or {}
        measurement = receipt.get('measurement') or {}
        framework = dict(
            verification_round=verification_round,
            source_hash=cs.get('source_hash'),
            contract_hash=cs.get('contract_hash'),
            inputs_sha256=cand.get('inputs_sha256'),
            call_site=cand.get('call_site'),
            decision=decision.get('decision'),
            reasons=decision.get('reasons'),
            next_action=(receipt.get('next_action') or {}).get('action'),
            # 结论为什么是「待重测」也必须在账本里可查：测量协议、窗口与有效性。
            measurement_protocol=measurement.get('protocol'),
            measurement_window=measurement.get('window'),
            measurement_samples=measurement.get('samples'),
            measurement_validity=measurement.get('overall_validity'),
            measurement_reasons=measurement.get('overall_reasons'),
            # 「多大的差异才算差异」也得进账本：不然「no_forward_gain」与「更慢」之间的
            # 分界在事后只剩一句判据，读数（0.2% 究竟是不是噪声）无从复核。
            measurement_noise_band=measurement.get('noise_band'),
            measurement_device_match=(measurement.get('pairing') or {}).get('device_match'),
            measurement_device_scope=(measurement.get('pairing') or {}).get('device_scope'),
        )
        # 决定入账的这**同一条事件**里带上刷新过的预算快照：否则决定写进去了、账本里
        # 的终态还停在上一份（`terminal=false` + `framework_accept_pending`），而「谁来
        # 写下一个快照」没有答案 —— 任务于是永远悬着，或者等下一个工具调用把它带回去。
        budget = None
        try:
            from ..execute.host_task_budget import HostTaskBudget
            # 用**即将写入的这条决定**算终态：快照与决定必须是同一刻的答案，
            # 否则账本里会是「决定已经有了、终态还说待验收」。三格身份一起传：
            # 轮次 / 源码 / 契约 —— 绑不上终评的决定不会把这条流带回终态。
            body = HostTaskBudget(run, cs.get('contract_hash')).journal_body(
                pending_decision=dict(decision=decision.get('decision'),
                                      source_hash=cs.get('source_hash'),
                                      contract_hash=cs.get('contract_hash'),
                                      verification_round=verification_round))
            if isinstance(body, dict):
                budget = body
        except Exception:                                    # noqa: BLE001 — 记账不阻断验收
            budget = None
        _finish_attempt(run, job_id, outcome='completed', result='received',
                        framework=framework, budget=budget)
    except task_journal.JournalError:
        pass


def _stored_receipts(status) -> list:
    """状态文件里按尝试保存的完整回执（早 → 晚）。

    兼容只写了单个 `receipt` 的老状态文件（本次改动之前落盘的那些）。
    """
    rows = []
    for row in status.get('receipts') or []:
        if isinstance(row, dict) and isinstance(row.get('receipt'), dict):
            rows.append(row)
    if not rows and isinstance(status.get('receipt'), dict):
        source = (status['receipt'].get('candidate_source') or {})
        rows.append(dict(attempt_id='', finished_at=status.get('updated_at'),
                         verification_round=source.get('verification_round'),
                         source_hash=source.get('source_hash'),
                         contract_hash=source.get('contract_hash'),
                         decision=(status['receipt'].get('decision') or {}).get('decision'),
                         receipt=status['receipt'], identity='unbound',
                         receipt_sha256=status.get('receipt_sha256')))
    return rows


def receipt_for(run_dir, *, verification_round=None, source_hash=None, contract_hash=None,
                job_id=None):
    """与账本决定**绑定**的那份完整回执；不给绑定时给最近一份。没有就 None。

    三格一起比（轮次 / 源码 / 契约）——与封账判据同一套身份。评审复现过：封账之后再验收
    一次，最后一次会把「已封账那条决定」对应的回执覆盖掉，读回于是变成另一轮的决定。

    三格**不够**：同一轮、同一份源码、同一个契约上重测一次（`keep_reference` 之后又测得
    `adopt_candidate`），两条记录三格全同 —— 按三格取「最新一条」仍会取错。持久化记录里
    有 `attempt_id`（就是账本那条 `job_finished` 的 `job_id`），账本决定也带着 `job_id`，
    所以给了 `job_id` 就先按它精确匹配。

    给了 `job_id` 却匹配不上时（典型：从旧格式迁进来、确认不了身份的那份没有
    `attempt_id`），只接受「三格唯一命中」的那一份；多份都对得上就返回 None —— 报「回执
    缺失」，而不是拿后来的尝试顶替（评审 2026-12-08 复现过这一格）。
    """
    rows = _stored_receipts(_read_status(run_dir) or {})
    if not rows:
        return None
    if isinstance(job_id, str) and job_id:
        for row in reversed(rows):
            if row.get('attempt_id') == job_id:
                return row['receipt']
    if verification_round is None:
        return rows[-1]['receipt']
    matches = [row for row in rows
               if (row.get('verification_round') == verification_round
                   and row.get('source_hash') == source_hash
                   and row.get('contract_hash') == contract_hash)]
    if isinstance(job_id, str) and job_id:
        return matches[0]['receipt'] if len(matches) == 1 else None
    return matches[-1]['receipt'] if matches else None


def receipt_summary(run_dir, *, binding=None) -> Optional[dict]:
    """`status` / `resume` 查回的那一格：尝试状态 + 回执身份 + 回执文件位置。

    不把完整回执塞进回包：真机回执约 18 KB，`resume` 是 compact 回包（48k 上限），
    塞进去会把「下一步」挤掉。给的是**可核的身份**（决定 / 轮次 / 源码 / 契约 /
    清单哈希 / 整层是否真的调到候选 / 测量有效性）加上文件路径与摘要 —— 需要全文时
    按路径读 `run_dir/framework-accept.json`，摘要对得上就是同一份。

    `binding` 是账本里那条决定的身份（轮次 / 源码 / 契约，有 `job_id` 时一并给）；
    给了就只读**它对应的那份**回执（见 `receipt_for`），不给才退回最近一次尝试。
    """
    run = Path(run_dir)
    status = _read_status(run)
    if status is None:
        return None
    summary = dict(path=str(_status_path(run)), schema=status.get('schema'),
                   updated_at=status.get('updated_at'),
                   attempt=status.get('attempt'), inputs=status.get('inputs'),
                   attempts=len(_stored_receipts(status)))
    receipt = receipt_for(run, **(binding or {}))
    if isinstance(receipt, dict):
        cs = receipt.get('candidate_source') or {}
        cand = receipt.get('candidate') or {}
        decision = receipt.get('decision') or {}
        measurement = receipt.get('measurement') or {}
        summary.update(
            # 摘要按文件里那份回执**重算**，不抄写进去的那个字段：读回因此是核对，
            # 而不是「文件自己说自己对」。
            receipt_sha256=_receipt_digest(receipt),
            decision=decision.get('decision'), reasons=decision.get('reasons'),
            next_action=(receipt.get('next_action') or {}).get('action'),
            verification_round=cs.get('verification_round'),
            source_hash=cs.get('source_hash'), contract_hash=cs.get('contract_hash'),
            inputs_sha256=cand.get('inputs_sha256'), call_site=cand.get('call_site'),
            forward_gain_pct=decision.get('forward_gain_pct'),
            measurement_validity=measurement.get('overall_validity'))
    elif binding:
        # 绑不上就不假装有：账本那条决定的回执在历史里确认不了身份（典型：迁移来的旧回执
        # 没有 `attempt_id`，之后又在同一轮重测过）。宿主据此知道「该重跑一次验收」，
        # 而不是拿一份别的尝试的回执当结论。
        summary['receipt_missing'] = 'bound_receipt_ambiguous'
    return summary


def _evidence_target(evidence) -> dict:
    """终评证据里记着的执行目标：后端与（有卡那台机器的）host。"""
    try:
        payload = json.loads(Path(evidence).read_text(encoding='utf-8'))
    except (OSError, ValueError, TypeError):
        return {}
    if not isinstance(payload, dict):
        return {}
    target = {}
    backend = payload.get('backend')
    if backend in ('local', 'ssh'):
        target['backend'] = backend
    resolution = payload.get('backend_resolution')
    environment = payload.get('environment')
    labels = [resolution.get('resolved') if isinstance(resolution, dict) else None,
              environment.get('backend') if isinstance(environment, dict) else None]
    for label in labels:
        if isinstance(label, str) and label.startswith('SSHExecutor@'):
            host = label[len('SSHExecutor@'):].split('(', 1)[0].strip()
            if host:
                target['host'] = host
                break
    return target


def plan(run_dir, *, target=None) -> Optional[dict]:
    """终评之后那一步：**可执行的** `operator_framework_accept` 调用。

    终评回包与 `resume` 共用这一份 —— 两处必须给出同一个下一步，否则宿主在终评后读到
    「可以交付」，恢复后读到的是另一套参数（2026-12-08 的缺口就在这里）。

    带齐四样：已冻结的输入清单（封存路径 + 哈希）、适配器、测量参数、执行目标。缺哪样
    就列进 `missing`，`executable` 如实为假 —— 不替宿主猜一个「看起来能用」的值。
    证据不足时 `remeasure=True`：用**原候选**重测，不改源码。
    """
    from ..core import task_journal
    from ..execute.host_task_budget import (HostTaskBudget, _verification_round,
                                            host_task_enabled)
    run = Path(run_dir)
    try:
        recorded = json.loads((run / 'contract.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    frozen = (recorded.get('contract') or {}).get('framework_accept')
    contract_hash = recorded.get('hash')
    if not frozen or not isinstance(contract_hash, str) or not host_task_enabled(run):
        return None
    try:
        snapshot = HostTaskBudget(run, contract_hash).snapshot(readonly=True)
    except Exception:                                    # noqa: BLE001 — 读不出账本就不给下一步
        return None
    final = snapshot.get('final_verification') or {}
    if (snapshot.get('phase') != 'final_complete' or final.get('status') != 'completed'
            or type(_verification_round(final)) is not int):
        return None
    round_number = _verification_round(final)
    status = _read_status(run) or {}
    if target:
        # 终评刚刚跑完：把这次实际用的执行目标记下来，恢复时才能给出同一份。
        merged = dict(status.get('target') or {})
        merged.update({key: value for key, value in target.items()
                       if key in TARGET_KEYS and value is not None})
        status = dict(status, schema=STATUS_SCHEMA, target=merged,
                      updated_at=time.time())
        try:
            _write_status(run, status)
        except (OSError, ValueError, TypeError):
            pass
    attempt = status.get('attempt') if isinstance(status.get('attempt'), dict) else {}
    attempt_arguments = attempt.get('arguments') if isinstance(attempt.get('arguments'), dict) else {}
    recorded_target = status.get('target') if isinstance(status.get('target'), dict) else {}
    resolved = _evidence_target(final.get('evidence') or '')
    resolved.update({key: value for key, value in recorded_target.items()
                     if value is not None})
    resolved.update({key: attempt_arguments.get(key) for key in TARGET_KEYS
                     if attempt_arguments.get(key) is not None})
    if target:
        resolved.update({key: value for key, value in target.items()
                         if key in TARGET_KEYS and value is not None})

    def chosen(key, default=None):
        if key in frozen:
            return frozen[key]
        return attempt_arguments.get(key, default)

    sealed = _sealed_inputs(run, frozen.get('inputs_sha256'),
                            status.get('inputs') or attempt.get('inputs'))
    inputs_path = sealed['path'] if sealed else None
    if inputs_path is None:
        previous = attempt_arguments.get('inputs')
        if isinstance(previous, str) and Path(previous).is_file():
            digest = hashlib.sha256(Path(previous).read_bytes()).hexdigest()
            if not frozen.get('inputs_sha256') or digest == frozen['inputs_sha256']:
                inputs_path, sealed = previous, dict(path=previous, sha256=digest)
    backend = resolved.get('backend')
    if backend not in ('local', 'ssh'):
        backend = None
    arguments = dict(run_dir=str(run), verification_round=round_number,
                     adapter=chosen('adapter', DEFAULT_ADAPTER),
                     warmup=chosen('warmup', 3), repeat=chosen('repeat', 20),
                     min_forward_gain_pct=chosen('min_forward_gain_pct', 1.0))
    if inputs_path is not None:
        arguments['inputs'] = inputs_path
    if backend is not None:
        arguments['backend'] = backend
    for key in ('host', 'user', 'port', 'key_path', 'work_dir', 'python',
                'cuda_visible_devices'):
        if resolved.get(key) is not None:
            arguments[key] = resolved[key]
    if resolved.get('timeout') is not None:
        arguments['timeout'] = resolved['timeout']
    # 选卡不能靠「远端默认」：输入清单里的 device 是逻辑 0 号，不显式选卡就落到物理 0 号
    # （那通常是别人的训练任务）。评审复现过：OPERATOR_AGENT_REQUIRED_GPU=7 时计划标成
    # executable=true 却没带 cuda_visible_devices。这里从同一个环境变量继承 —— 它本来就是
    # 这台机器上验证路径钉的那张卡。
    inherited = None
    if backend == 'ssh' and not arguments.get('cuda_visible_devices'):
        pinned = os.environ.get('OPERATOR_AGENT_REQUIRED_GPU', '').strip()
        if pinned:
            arguments['cuda_visible_devices'] = pinned
            resolved['cuda_visible_devices'] = pinned
            inherited = 'env:OPERATOR_AGENT_REQUIRED_GPU'

    missing = []
    if inputs_path is None:
        missing.append('inputs')
    if backend is None:
        missing.append('backend')
    elif backend == 'ssh' and not arguments.get('host'):
        missing.append('host')
    if backend == 'ssh' and not arguments.get('python'):
        # ssh 后端缺省是远端 `python3`，而多数 GPU 机器上它没有 torch —— 不显式给就会在
        # 远端报一个看不懂的错。计划里**列出来**，由宿主补（它知道那台机器用哪个解释器），
        # 而不是替它猜一个默认值然后失败。
        missing.append('python')

    binding = dict(verification_round=round_number, source_hash=final.get('source_hash'),
                   contract_hash=contract_hash)
    try:
        bound = task_journal.bound_framework_decision(run, **binding)
    except task_journal.JournalError:
        bound = None
    remeasure = bool(bound and bound.get('decision') == 'insufficient_evidence')
    return dict(
        action='run_framework_accept', tool='operator_framework_accept',
        reason=('insufficient_evidence_remeasure_same_candidate' if remeasure
                else 'framework_decision_pending'),
        remeasure=remeasure,
        executable=not missing,
        arguments=arguments, missing=missing,
        frozen=dict(frozen),
        candidate=dict(verification_round=round_number, source_hash=final.get('source_hash'),
                       contract_hash=contract_hash,
                       source=str(run / f'verify-{round_number}' / 'candidate.py'),
                       evidence=final.get('evidence')),
        inputs=dict(frozen_sha256=frozen.get('inputs_sha256'),
                    sealed_path=(sealed or {}).get('path'),
                    sealed_sha256=(sealed or {}).get('sha256')),
        target=dict(resolved), target_inherited=inherited,
        previous_decision=bound,
        last_attempt=(attempt or None),
        note=('证据不足时用**同一份候选**重测，不要改源码；'
              '缺的那几格由宿主补齐后调用，判据仍以冻结契约与账本为准。'))


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description="从冻结证据取候选，做整层框架验收，并给出采用/保留/待重测")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--verification-round", type=int, required=True)
    parser.add_argument("--inputs", required=True)
    parser.add_argument("--adapter", default="operator_agent.framework.adapters.sdpa_mha:make")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeat", type=int, default=20)
    parser.add_argument("--min-forward-gain-pct", type=float, default=1.0)
    parser.add_argument("--out")
    args = parser.parse_args(argv)

    from ..framework.from_run import CandidateLoadError, DECISION_INSUFFICIENT
    from .hitl_tools import ToolError

    try:
        receipt = accept(args.run_dir, args.verification_round, args.inputs,
                         adapter=args.adapter, warmup=args.warmup, repeat=args.repeat,
                         min_forward_gain_pct=args.min_forward_gain_pct)
    except CandidateLoadError as error:
        print(json.dumps(error.as_dict(), ensure_ascii=False))
        return 2
    except ToolError as error:
        payload = dict(error.extra or {})
        payload.update(ok=False, error=error.code, detail=error.detail)
        print(json.dumps(payload, ensure_ascii=False))
        return 2
    decision = receipt["decision"]
    action = receipt["next_action"]
    candidate = receipt["candidate"]
    if args.out:
        output = Path(args.out)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(dict(decision=decision["decision"], reasons=decision["reasons"],
                          next_action=action["action"],
                          forward_gain_pct=decision.get("forward_gain_pct"),
                          candidate_calls=(candidate.get("call_site") or {}).get("candidate_calls"),
                          out=args.out), ensure_ascii=False))
    return 0 if decision["decision"] != DECISION_INSUFFICIENT else 3


if __name__ == "__main__":
    raise SystemExit(main())
