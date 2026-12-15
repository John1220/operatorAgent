"""Host adapter for the one-shot training snapshot export."""
from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
import time
import uuid
from pathlib import Path

from ..core import task_journal
from ..core.run_contract import audit_value
from ..core.run_layout import write_once_artifact
from ..execute.task_cancellation import publish_json, read_json
from ..repro import capture as capture_module
from ..repro import evaluator, training
from ..repro.export import self_check_case
from . import tool_calls
from .hitl_tools import ToolError
from .repro_tools import _execution, _remaining

_CASE = 'frozen-case'
_RECEIPT = evaluator.TRAINING_EXPORT_RECEIPT
_SELECTION = 'selection.json'
_SELECTION_SCHEMA = 'training-repro-selection-receipt-v1'

# ── 任务额度 ─────────────────────────────────────────────────────────────────

#: 额度的落盘位置。**开局冻结一次**，之后选样 / 导出 / 复验共同消耗它。
_BUDGET = 'training-repro-budget.json'
_BUDGET_SCHEMA = 'training-repro-budget-v1'

#: 整条链的总时限（秒）。它不是某一次调用的超时 —— 是**这次任务**还剩多少。
DEFAULT_TASK_TIMEOUT = 1800.0

#: 为独立终评预留的秒数。终评在会话**之外**跑，它不占工具面的调用，但要用同一份预算：
#: 工具面把额度全花光，终评就没有位置判了。
DEFAULT_RESERVED_FINAL_S = 300.0

#: 最多提交多少个候选修复版。失败的候选留着让 Agent 改 —— 但改的次数得有上限，
#: 否则一次任务可以无限次地试到碰巧蒙对。
DEFAULT_MAX_CANDIDATES = 3


def budget_path(run) -> Path:
    return Path(run) / _BUDGET


def read_budget(run) -> dict | None:
    """这份任务的额度；没有就 None（老任务没有这个文件）。"""
    path = budget_path(run)
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) and payload.get('schema') == _BUDGET_SCHEMA else None


def open_budget(run, *, total_s=DEFAULT_TASK_TIMEOUT, max_candidates=DEFAULT_MAX_CANDIDATES,
                reserved_final_s=DEFAULT_RESERVED_FINAL_S) -> dict:
    """在任务目录里**冻结**这份额度。

    只在开局写一次：额度是**这次任务**的，不是**这次调用**的。重开不算数 ——
    每次复验都拿一份新的完整超时，等于没有上限。
    """
    existing = read_budget(run)
    if existing is not None:
        return existing
    payload = dict(schema=_BUDGET_SCHEMA,
                   total_s=float(total_s),
                   reserved_final_s=float(reserved_final_s),
                   max_candidates=int(max_candidates),
                   opened_at=time.time())
    path = budget_path(run)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + '\n',
                    encoding='utf-8')
    return payload


def adopt_budget(run, source_snapshot) -> dict | None:
    """导出这一步**接着**选样那一步的额度。

    同一条链共用一份额度：快照就住在选样任务目录里，那份额度就在快照旁边。
    沿用选样的开局时间，所以选样花掉的时间也算在总额里。
    """
    if not source_snapshot:
        return None
    source = Path(source_snapshot).expanduser().parent / _BUDGET
    if not source.is_file():
        return None
    try:
        payload = json.loads(source.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    if not isinstance(payload, dict) or payload.get('schema') != _BUDGET_SCHEMA:
        return None
    path = budget_path(run)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + '\n',
                    encoding='utf-8')
    return payload


def allowance(run, *, now=None) -> float | None:
    """工具面还能用多少秒。没有额度文件就返回 None（不限）。"""
    payload = read_budget(run)
    if payload is None:
        return None
    moment = time.time() if now is None else now
    end = float(payload['opened_at']) + float(payload['total_s']) - float(payload['reserved_final_s'])
    return max(0.0, end - moment)


def candidate_room(run) -> int | None:
    """还能提交几个候选；None 表示不限。"""
    payload = read_budget(run)
    if payload is None:
        return None
    limit = int(payload.get('max_candidates') or 0)
    return max(0, limit - len(list((Path(run) / 'fixes').glob('fix-*.py'))))


def check_candidate_room(run) -> None:
    """候选额度用尽就拒。理由写进回包，让 Agent 知道是**额度**而不是**做错了**。"""
    room = candidate_room(run)
    if room is not None and room <= 0:
        raise ToolError('training_repro_budget_exhausted',
                        'This task has used up its candidate budget; start a new task '
                        'or raise task_timeout/max_candidates explicitly.')


def prepare(run, *, snapshot, defect_file, device, task_timeout=DEFAULT_TASK_TIMEOUT,
            max_candidates=DEFAULT_MAX_CANDIDATES):
    """Reserve a new run only after the snapshot and its task record are ready."""
    if run.exists() or run.is_symlink():
        raise ToolError('training_repro_run_exists', 'Choose a new run_dir for this snapshot export.')
    run.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.training-repro-', dir=run.parent) as directory:
        staging = Path(directory)
        try:
            case_sha = training.freeze_case(snapshot, defect_file, staging / _CASE, device=device)
        except (OSError, ValueError) as exc:
            raise ToolError('training_repro_input_invalid', str(exc)) from exc
        task_journal.append(staging, 'task_prepared', task_id=uuid.uuid4().hex,
                            contract_hash=case_sha, work_type='training_repro')
        try:
            run.mkdir(mode=0o700)
        except FileExistsError as exc:
            raise ToolError('training_repro_run_exists', 'Choose a new run_dir for this snapshot export.') from exc
        staging.rename(run)
    # 导出接着选样的额度（快照就在选样任务目录里）；接不上才自己开一份。
    if adopt_budget(run, snapshot) is None:
        open_budget(run, total_s=task_timeout, max_candidates=max_candidates)
    return case_sha


def _checked_case(directory, case_sha):
    case = evaluator.load_case(directory, expected_sha256=case_sha)
    evaluator.frozen_files(directory, case)
    return case


def export(run_dir, **options):
    run = Path(run_dir)
    context = tool_calls.repro_context(run)
    if context is None or not context.get('case_sha256'):
        raise ToolError('repro_supervisor_required', 'Dispatch training repro through the tool supervisor.')
    case_dir = run / _CASE
    case_sha = context['case_sha256']
    directory = run / 'tool-calls' / context['invocation_id']
    evidence = directory / _RECEIPT
    try:
        case = _checked_case(case_dir, case_sha)
        snapshot = read_json(case_dir / 'snapshot.json')
        execution = _execution(options, context)
        gpu_choice = execution.pop('gpu_choice', None)
        check = self_check_case(case_dir, case, case_dir / case['test'],
                                deadline=context['deadline'], **execution)
        _remaining(context)
        receipt = audit_value(dict(schema='training-repro-export-v1', case_sha256=case_sha,
                                   snapshot=snapshot, backend=execution.get('backend', 'local'),
                                   host=execution.get('host'), gpu=execution.get('gpu'),
                                   gpu_choice=gpu_choice, self_check=check))
        publish_json(evidence, receipt)
        if check['status'] != 'passed':
            # 「参考装不下」与「缺陷版出错」在自检里都是 error，但归因完全不同：
            # 前者是采集端拿到的量级超出了所选精度，后者才是被测实现的问题。
            # 混成一条 self_check_failed 会把补采集的活儿错记到算子头上。
            overflow = [reason for reason in check['reasons']
                        if training.REFERENCE_OVERFLOW in reason]
            if overflow:
                raise ToolError('training_repro_reference_overflow',
                                'The captured gradient does not fit the reference precision; '
                                'capture the same step in fp32 or rescale the tensors.',
                                extra=dict(evidence=str(evidence), self_check=check['status'],
                                           reasons=['参考实现溢出，被测实现未被判定：' + reason
                                                    for reason in overflow]))
            raise ToolError('training_repro_self_check_failed', 'The defect did not pass the export self-check.',
                            extra=dict(evidence=str(evidence), self_check=check['status'],
                                       reasons=check['reasons']))
        artifact = directory / 'training-repro-export'
        with tempfile.TemporaryDirectory(prefix='training-export-', dir=directory) as staging:
            bundle = Path(staging) / 'bundle'
            shutil.copytree(case_dir, bundle)
            _checked_case(bundle, case_sha)
            publish_json(bundle / _RECEIPT, receipt)
            _remaining(context)
            bundle.rename(artifact)
    except ToolError:
        raise
    except (OSError, ValueError) as exc:
        raise ToolError('training_repro_case_invalid', str(exc)) from exc
    return dict(ok=True, run_dir=str(run), case_id=case['case_id'], case_sha256=case_sha,
                origin=snapshot['origin'], device=snapshot['device'], call_site=snapshot['call_site'],
                self_check='passed',
                artifact_dir=str(artifact), evidence=str(artifact / _RECEIPT))


# ── 选样 ─────────────────────────────────────────────────────────────────────

def _selection_contract(capture_dir, defect_file):
    """这次选样的契约摘要：采集清单与缺陷版源码的字节摘要。

    选样事实与它对不上，就不是同一件事 —— 换一份采集或换一份缺陷版，选样结果不能接着用。
    """
    directory = Path(capture_dir).expanduser()
    capture_path = directory / 'capture.json'
    if not capture_path.is_file():
        raise ToolError('training_repro_input_invalid', f'{capture_path} is missing.')
    defect = Path(defect_file).expanduser()
    if not defect.is_file():
        raise ToolError('training_repro_input_invalid', f'{defect} is missing.')
    digest = hashlib.sha256()
    digest.update(capture_path.read_bytes())
    digest.update(b'\0')
    digest.update(defect.read_bytes())
    return digest.hexdigest()


def prepare_selection(run, *, capture_dir, defect_file, task_timeout=DEFAULT_TASK_TIMEOUT,
                      max_candidates=DEFAULT_MAX_CANDIDATES):
    """为一次选样任务预留新目录。

    目录必须全新 —— 旧目录里的快照不能冒充这次选样的结果。
    """
    if run.exists() or run.is_symlink():
        raise ToolError('training_repro_run_exists', 'Choose a new run_dir for this selection.')
    run.parent.mkdir(parents=True, exist_ok=True)
    contract = _selection_contract(capture_dir, defect_file)
    with tempfile.TemporaryDirectory(prefix='.training-select-', dir=run.parent) as directory:
        staging = Path(directory)
        try:
            task_journal.append(staging, 'task_prepared', task_id=uuid.uuid4().hex,
                                contract_hash=contract, work_type='training_repro_select')
            staging.rename(run)
        except OSError as exc:
            raise ToolError('training_repro_run_exists',
                            f'Could not reserve the selection directory: {exc}') from exc
    # 额度在**选样**这一步就冻结：导出与复验接着它用（导出那份是继承来的）。
    open_budget(run, total_s=task_timeout, max_candidates=max_candidates)
    return contract


def select(run, *, capture_dir, defect_file, device='cpu', **options):
    """在目标设备上选样：挑出触发样本与通过对照，落成一份可导入的快照。

    判据与最终判定是**同一把尺子**（`core/tolerance.py` 按字节带过去），参考实现
    也是同一份字节 —— 所以不存在「选样说触发、导出说不触发」这种事。
    """
    context = tool_calls.repro_context(run)
    if context is None or not context.get('selection_sha256'):
        raise ToolError('repro_supervisor_required',
                        'Dispatch training selection through the tool supervisor.')
    run = Path(run)
    directory = Path(capture_dir).expanduser()
    backend = options.get('backend', 'local')
    try:
        if backend == 'ssh':
            capture, facts, snapshot = capture_module.select_remote_facts(
                directory, defect_file, device=device, host=options.get('host'),
                port=options.get('port'), user=options.get('user'),
                key_path=options.get('key_path'),
                remote_python=options.get('remote_python', '/usr/bin/python3'),
                remote_root=options.get('remote_root', '/data3/repro-select'),
                timeout=_remaining(context), gpu=options.get('gpu'))
        else:
            capture, facts, snapshot = capture_module.select_facts(
                directory, defect_file, device=device)
    except capture_module.CaptureError as exc:
        raise ToolError('training_repro_select_failed', str(exc)) from exc
    # 记**实际钉住**的那张卡，不是模型传进来的字符串。
    placement = facts.get('placement') or {}
    try:
        capture_module.materialize_selection(directory, snapshot, run)
    except OSError as exc:
        raise ToolError('training_repro_select_failed', str(exc)) from exc
    receipt = audit_value(dict(
        schema=_SELECTION_SCHEMA,
        selection_sha256=context['selection_sha256'],
        case_id=snapshot['case_id'], origin=snapshot['origin'],
        call_site=snapshot['call_site'], device=facts['device'],
        backend=backend, host=options.get('host') if backend == 'ssh' else None,
        gpu=placement.get('gpu'), gpu_choice=placement.get('gpu_choice'),
        target=facts['target'], control=facts['control'],
        triggered=facts['triggered'], matched=facts['matched'],
        sample_sha256=snapshot['sample_sha256'],
        batch_size=snapshot.get('batch_size'), step=snapshot.get('step'),
        rank=snapshot.get('rank')))
    evidence = run / _SELECTION
    publish_json(evidence, receipt)
    return dict(ok=True, run_dir=str(run), snapshot=str(run / 'snapshot.json'),
                evidence=str(evidence), target=facts['target'], control=facts['control'],
                triggered=facts['triggered'], matched=facts['matched'],
                device=facts['device'], backend=backend, origin=snapshot['origin'],
                case_id=snapshot['case_id'])


# ── 候选复验 ─────────────────────────────────────────────────────────────────

def _export_bundle(run, artifact_dir=None):
    """找到这次导出留下的回归包。"""
    root = Path(run)
    if artifact_dir:
        candidate = Path(artifact_dir).expanduser().resolve()
        if not candidate.is_relative_to(root.resolve()):
            raise ToolError('training_repro_input_invalid',
                            'The regression package must live inside the task directory.')
        if not (candidate / 'evaluator.json').is_file():
            raise ToolError('training_repro_input_invalid',
                            f'{candidate} is not an exported regression package.')
        return candidate
    calls = root / 'tool-calls'
    bundles = sorted(calls.glob('*/training-repro-export')) if calls.is_dir() else []
    bundles = [bundle for bundle in bundles if (bundle / 'evaluator.json').is_file()]
    if not bundles:
        raise ToolError('training_repro_export_missing',
                        'This task has no exported regression package yet.')
    if len(bundles) > 1:
        raise ToolError('training_repro_export_ambiguous',
                        'This task exported more than one package; pass artifact_dir.')
    return bundles[0]


def require_export(run):
    """复验之前先确认这个任务目录里确实有一份导出的回归包。"""
    if not Path(run).is_dir():
        raise ToolError('training_repro_run_missing', 'The task directory does not exist.')
    return _export_bundle(run)


def verify(run, *, code, **options):
    """用导出的回归包复验一份候选修复版。

    判定走的是**评测器核心**（`evaluator.evaluate`）—— 与独立终评同一把尺子、
    同一个判定函数。所以 Agent 在迭代里看到的结论，与终评会给出的结论不会分叉；
    两边不可能「一个说通过、一个说不通过」却都自称正确。
    """
    context = tool_calls.repro_context(run)
    if context is None:
        raise ToolError('repro_supervisor_required',
                        'Dispatch training verification through the tool supervisor.')
    run = Path(run)
    artifact = _export_bundle(run, options.get('artifact_dir'))
    source = (code or '').encode('utf-8')
    if not source.strip():
        raise ToolError('training_repro_input_invalid', 'The candidate source is empty.')
    execution = _execution(options, context)
    gpu_choice = execution.pop('gpu_choice', None)
    fixes = run / 'fixes'
    fixes.mkdir(parents=True, exist_ok=True)
    fix_path = fixes / f"fix-{context['invocation_id']}.py"
    try:
        write_once_artifact(fix_path, source)
    except OSError as exc:
        raise ToolError('training_repro_input_invalid', str(exc)) from exc
    receipt_path = run / 'tool-calls' / context['invocation_id'] / 'verification-receipt.json'
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        receipt = evaluator.evaluate(
            artifact, case_dir=artifact, submission_test=None, fix_path=fix_path,
            backend=execution.get('backend', 'local'), host=execution.get('host'),
            port=execution.get('port'), user=execution.get('user'),
            key_path=execution.get('key_path'),
            remote_python=execution.get('remote_python', '/usr/bin/python3'),
            remote_root=execution.get('remote_root', '/tmp'), repeats=None,
            timeout=execution.get('timeout', 1800.0),
            per_test_timeout=execution.get('per_test_timeout', 300.0),
            gpu=execution.get('gpu'), gpu_choice=gpu_choice,
            output=str(receipt_path), keep=False, log=lambda message: None)
    except (evaluator.CaseError, OSError, ValueError) as exc:
        raise ToolError('training_repro_verify_failed', str(exc)) from exc
    verdict = receipt['verdict']
    comparison = {}
    for run_row in receipt.get('runs') or []:
        if run_row.get('version') != 'fix':
            continue
        for test_id, records in (run_row.get('calls') or {}).items():
            record = (records or [{}])[0]
            comparison[test_id] = dict(
                n_bad=record.get('n_bad'), n_compared=record.get('n_compared'),
                max_abs=record.get('max_abs'), first_bad=record.get('first_bad'),
                matched_ratio=record.get('matched_ratio'))
    return dict(ok=verdict == evaluator.REPRODUCED, verdict=verdict,
                reason_code=receipt['reason_code'], reasons=receipt['reasons'],
                patch=str(fix_path), patch_sha256=hashlib.sha256(source).hexdigest(),
                artifact_dir=str(artifact), receipt=str(receipt_path),
                case_id=receipt['case_id'], comparison=comparison,
                backend=execution.get('backend', 'local'),
                host=execution.get('host'), gpu=execution.get('gpu'))
