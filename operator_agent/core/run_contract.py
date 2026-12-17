"""Durable run identity. Hashes detect drift, not hostile same-UID forgery.

Old FrozenContract payloads/hashes are unchanged. The separate manifest binds
actual caller inputs and the evaluator implementation, which that schema does
not describe. Checkpoints are sealed only after immutable sidecars are durable.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
import uuid
from pathlib import Path

from ..core.contract import freeze_from_task, load_dict
from ..decide.input_fidelity import describe_inputs

CONTRACT = "contract.json"
MANIFEST = "run_manifest.json"
SCHEMA = "frozen-run-v1"


class RunBindingError(ValueError):
    """Unknown/HOLD, never a candidate failure or a restart instruction."""


def digest(value):
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True,
                     separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def code_hash(code):
    return hashlib.sha256(code.encode("utf-8")).hexdigest()


def stable_task_id(run) -> str:
    """这一轮 run 的**稳定任务 ID** (prepare 定的那一个); 认不出 ⇒ **空串**。

    为什么不能直接用 `task.task_id`: `build_task` 每次都新建一份 `TaskSchema`, 而它的
    `task_id` 是 `default_factory` 现生成的 uuid ⇒ 同一任务里连烧三轮修复会被记成
    **三个任务**, 复发门 (跨 ≥3 个不同任务) 当场烧穿 —— 而那正是复发门要挡的方向
    (doc 45: 「同一任务里连烧三轮修复 = 同一次失败被观测三次」)。

    两个来源, 都取「整轮不变」的那个:
    1. **run.json** —— prepare 写下的;
    2. **任务账本** (`core/task_journal`) —— 它的每一条事件都带着这个 task_id, 所以
       run.json 没了 (临时目录被清理 / 老 run) 也能认出来 (评审 P2: 去掉 run.json
       之后三轮同签名失败又被算成三个任务 ⇒ 复发门被**一个**任务烧穿)。

    ⚠️ **两个来源都没有 ⇒ 空串 (身份未知)**, 不退回调用方手上的 `task.task_id` ——
    那个正是每轮现生成的 uuid, 拿它当身份等于「每轮一个新任务」。身份未知时, 这条
    记录**不参与跨任务复发计数** (见 `FailureDatabase.recurrence`): 说不出来属于哪个
    任务, 就不能算成「一个任务」。

    写侧 (失败库) 与读侧 (生成上下文) 必须用**同一个**来源, 否则同任务的记录在读侧
    认不出来 (跨任务那条路是默认关的, 认不出来 = 什么都不给)。
    """
    try:
        data = json.loads((Path(run) / "run.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = None
    if isinstance(data, dict):
        task_id = str(data.get("task_id") or "")
        if task_id:
            return task_id
    # 回退到**任务账本**: 它记着 prepare 建立的那个身份 (每条事件都带着它)。
    try:
        from .task_journal import fold, read_events
        projection = fold(read_events(run))
    except Exception:                                   # noqa: BLE001 — 账本读不出来就是认不出
        return ""
    return str((projection.get("task") or {}).get("task_id") or "")


def semantics_id(contract) -> str:
    """契约**数值语义 + 能力要求**的指纹 (空串 = 算不出)。

    为什么要有它: 同一段源码在 tf32 与 fp32 下错的不是同一件事; 语义不同的两次观测
    之间, 失败**不可迁移** —— 而「修它」的起点本身就得建立在同一个语义上。

    写侧 (记一条失败) 与读侧 (取一份资产) 必须用**同一个**指纹, 否则读侧永远匹配不上
    (那看起来像「隔离生效了」, 其实是「一条都没发出去」)。
    """
    try:
        from dataclasses import asdict
        return digest(dict(dtype_semantics=asdict(contract.dtype_semantics),
                           required_caps=sorted(contract.required_caps or ()),
                           target_metric=str(contract.target_metric or "")))
    except Exception:                                   # noqa: BLE001 — 算不出就是算不出
        return ""


def json_value(value):
    # FrozenContract uses tuples in memory; comparisons must use the same JSON
    # normal form in this process and after a round trip through disk.
    return json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))


def audit_value(value):
    """Nonfinite diagnostics stay explicit in standard JSON, never become zero.

    Only checkpoint/confirmation audit data use this representation. Manifest
    declarations remain strict (NaN thresholds cannot acquire an identity).
    Old observations are never restored as live verification credentials.
    """
    if isinstance(value, float) and not math.isfinite(value):
        return {"$nonfinite": "nan" if math.isnan(value) else
                ("+inf" if value > 0 else "-inf")}
    if isinstance(value, dict):
        return {k: audit_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [audit_value(v) for v in value]
    return value


def protocol_identity():
    """Version the *implementation*, not just a handwritten protocol label.

    路径按**包目录**解析（而不是 cwd，也不是硬编码的仓库根）：源码树里
    `operator_agent/` 与 `remote_scripts/` 是兄弟目录，`pip install` 之后它们在
    site-packages 里**仍是兄弟**（`remote_scripts/__init__.py` 就是为了这个）。
    缺文件时给一句能查的话，而不是让 `FileNotFoundError` 埋在几十条哈希中间。
    """
    root = Path(__file__).resolve().parents[2]
    files = (
        # 2026-12-08：旧内层循环退役，`app/conductor.py`、`app/autonomous.py` 与
        # `generate/` 里的 planner / coder_pipeline / agents / fixer / repair_loop /
        # bandit / selection / optimization_planner / triton_opt_rules 一并删除，
        # 它们从这份身份清单里**同批**消失（清单是路径清单：文件没了、条目也必须没了，
        # 否则写证据时会在几十条哈希中间埋一个 FileNotFoundError）。
        "operator_agent/core/run_contract.py", "operator_agent/core/contract.py",
        "operator_agent/core/schemas.py",
        "operator_agent/decide/verifier.py",
        "operator_agent/decide/measurement.py", "operator_agent/decide/correctness.py",
        "operator_agent/decide/correctness_profiles.py", "operator_agent/decide/reference_contract.py",
        "operator_agent/decide/builtin_layernorm.py",
        "operator_agent/decide/builtin_fused_layernorm_residual.py",
        "operator_agent/decide/bench_cases.py",
        "operator_agent/decide/input_fidelity.py", "operator_agent/decide/anticheat.py",
        "operator_agent/decide/reference.py", "operator_agent/execute/remote_executor.py",
        "operator_agent/decide/remote_input_fidelity.py", "operator_agent/core/confirm.py",
        "operator_agent/decide/session_inputs.py",
        "operator_agent/decide/cuda_calibration.py",
        "operator_agent/decide/cuda_ruler_profile.py",
        "operator_agent/core/corpus_journal.py", "operator_agent/core/corpus_admission.py",
        "operator_agent/core/kernel_db.py", "operator_agent/core/artifact_store.py",
        "operator_agent/decide/oracle.py", "operator_agent/core/backend_caps.py",
        "operator_agent/core/workload.py",
        "operator_agent/generate/search_objective.py",
        "operator_agent/core/tolerance.py", "operator_agent/decide/eligibility.py",
        "operator_agent/decide/correctness_boundaries.py", "operator_agent/core/source_lang.py",
        "operator_agent/decide/resource_check.py", "operator_agent/core/hardware_caps.py",
        "operator_agent/core/candidates.py",
        "operator_agent/execute/exec_guard.py", "operator_agent/execute/budget.py",
        "operator_agent/decide/calibration.py",
        "operator_agent/execute/task_budget.py",
        "operator_agent/execute/fake_backend/backend.py",
        "operator_agent/execute/fake_backend/config.py", "operator_agent/execute/fake_backend/model.py",
        "operator_agent/execute/llm_client.py", "operator_agent/execute/llm_budget.py",
        "operator_agent/execute/llm_transport.py", "operator_agent/generate/single_candidate_coder.py",
        "operator_agent/generate/bounded_repair.py",
        "operator_agent/generate/repair_diagnoser.py",
        "operator_agent/generate/repair_stride_diagnoser.py",
        "operator_agent/generate/repair_scalar_diagnoser.py", "operator_agent/decide/compile_evidence.py",
        "operator_agent/generate/generation_spec.py", "operator_agent/generate/generation_context.py",
        "operator_agent/generate/prompt_manager.py",
        "operator_agent/decide/tool_evidence.py", "operator_agent/app/hitl_tools.py",
        "operator_agent/decide/verdict_cache.py",
        "operator_agent/core/report.py",
        "operator_agent/core/run_layout.py",
        "operator_agent/execute/task_cancellation.py", "operator_agent/app/tool_calls.py",
        "operator_agent/execute/task_clock.py",
        "operator_agent/core/execution_audit.py", "operator_agent/execute/backend_ownership.py",
        "operator_agent/execute/s5_shared_budget.py", "operator_agent/execute/s5_inner_budget.py",
        # 2026-12-08：探针传输、远端路径处理与受信任 worker 的进程监督下沉到执行层。
        # 探针代码的身份由这三条承担；`decide/quality_preflight.py` 只剩回执校验，
        # 继续由 `quality_evaluation.evaluator_identity()` 覆盖。
        "operator_agent/execute/ssh/preflight.py", "operator_agent/execute/ssh/paths.py",
        "operator_agent/execute/worker_supervision.py",
        "operator_agent/execute/host_task_budget.py",
        "operator_agent/execute/search_policy/__init__.py",
        "operator_agent/execute/search_policy/search_identity.py",
        "operator_agent/execute/search_policy/shared_gpu.py",
        "remote_scripts/run_kernel.py", "remote_scripts/runner_server.py",
        "remote_scripts/run_kernel_xpu.py",
    )
    out = {}
    for name in files:
        path = root / name
        if not path.is_file():
            raise FileNotFoundError(
                f"protocol_identity: 缺 {name}（包不完整？root={root}）")
        out[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return out


def declaration(task, input_sets, controls=None):
    contract = freeze_from_task(task)
    task_dict = task.to_dict()
    task_dict.pop("created_at", None)
    task_dict.pop("task_id", None)
    # TaskSchema.to_dict deliberately omits source paths/reference source.
    # Reference text affects both L2 semantics and L3 baseline selection.
    task_dict["source"]["reference_source"] = task.source.reference_source
    task_dict["source"]["code_path"] = task.source.code_path
    if task.source.code_path:
        task_dict["source"]["code_hash"] = code_hash(
            Path(task.source.code_path).read_text(encoding="utf-8"))
    inputs = [describe_inputs(item) for item in input_sets]
    reference = contract.reference_contract
    suite = contract.correctness_suite
    return json_value(contract.as_dict()), json_value({
        "task_id": task.task_id,
        "contract_hash": contract.hash,
        "reference_hash": reference.digest() if reference is not None else None,
        "suite_hash": suite.digest() if suite is not None else None,
        "task": task_dict, "task_hash": digest(task_dict),
        "inputs": inputs, "workload_hash": digest(inputs),
        "measurement_protocol": protocol_identity(),
        "controls": controls or {},
    })


def create(task, input_sets, environment, controls=None):
    contract, identity = declaration(task, input_sets, controls)
    manifest = dict(identity, schema=SCHEMA, run_id=uuid.uuid4().hex,
                    environment=environment)
    manifest["hash"] = digest(manifest)
    return {"contract": contract, "manifest": manifest}


def atomic_json(path, data, *, readonly=False):
    """Same-directory unique temporary + fsync + replace + directory fsync."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise RunBindingError("refuse symlink: " + path.name)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
            if readonly:
                os.fchmod(f.fileno(), 0o444)
        os.replace(tmp, path)
        directory = os.open(str(path.parent), os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def _read(path):
    path = Path(path)
    if path.is_symlink() or path.parent.is_symlink():
        raise RunBindingError("symlink sidecar/checkpoint")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise RunBindingError("expected JSON object: " + path.name)
    return data


def write(directory, binding):
    """Never bless an existing different/corrupt sidecar by overwriting it."""
    for name, key in ((CONTRACT, "contract"), (MANIFEST, "manifest")):
        path = Path(directory) / name
        if path.exists() or path.is_symlink():
            # Python equality conflates True/1 and False/0; canonical JSON
            # hashes must notice type changes as well as value changes.
            if digest(_read(path)) != digest(binding[key]):
                raise RunBindingError("immutable sidecar drift: " + name)
        else:
            atomic_json(path, binding[key], readonly=True)


def seal(snapshot, binding):
    m = binding["manifest"]
    state = dict(snapshot)
    state.pop("run_binding", None)
    snapshot["run_binding"] = {
        "schema": SCHEMA, "run_id": m["run_id"], "manifest_hash": m["hash"],
        "contract_hash": m["contract_hash"], "workload_hash": m["workload_hash"],
        "protocol_hash": digest(m["measurement_protocol"]),
        "candidate_hash": code_hash(snapshot["current_code"]),
        "pending_fix_hash": (code_hash(snapshot["pending_fix"])
                             if snapshot["pending_fix"] is not None else None),
        "checkpoint_hash": digest(state),
    }
    return snapshot


def load_checkpoint(path, task, input_sets, controls=None):
    """Validate all durable evidence BEFORE provisioning, routing or generation."""
    try:
        path = Path(path)
        snapshot = _read(path)
        binding = {"contract": _read(path.parent / CONTRACT),
                   "manifest": _read(path.parent / MANIFEST)}
        m = binding["manifest"]
        body = dict(m)
        claimed = body.pop("hash", None)
        if m.get("schema") != SCHEMA or claimed != digest(body):
            raise RunBindingError("manifest schema/hash mismatch")
        if not isinstance(m.get("run_id"), str) or len(m["run_id"]) != 32:
            raise RunBindingError("invalid run_id")
        contract, expected = declaration(task, input_sets, controls)
        loaded = load_dict(binding["contract"])
        if loaded.hash != m.get("contract_hash") or binding["contract"] != contract:
            raise RunBindingError("frozen contract mismatch")
        for key, value in expected.items():
            if m.get(key) != value:
                raise RunBindingError("resume identity mismatch: " + key)
        if (snapshot.get("schema_version") != 1
                or snapshot.get("task_id") != task.task_id
                or type(snapshot.get("round_done")) is not int
                or snapshot["round_done"] < 0
                or not isinstance(snapshot.get("current_code"), str)
                or not isinstance(snapshot.get("sketch_dict"), dict)
                or (snapshot.get("pending_fix") is not None
                    and not isinstance(snapshot["pending_fix"], str))):
            raise RunBindingError("invalid checkpoint state")
        original = snapshot.get("run_binding")
        copy = dict(snapshot)
        if original != seal(copy, binding)["run_binding"]:
            raise RunBindingError("checkpoint/candidate binding mismatch")
        if snapshot.get("environment_fingerprint") != m.get("environment"):
            raise RunBindingError("checkpoint environment mismatch")
        if loaded.case_weights or loaded.aggregate:
            from ..generate.search_objective import validate_snapshot
            validate_snapshot(snapshot.get("search_objective"), loaded, snapshot["round_done"])
        return snapshot, binding
    except RunBindingError:
        raise
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise RunBindingError("unreadable/unbound resume: " + type(exc).__name__) from exc


def check_current(binding, task, input_sets, environment, controls=None):
    _, expected = declaration(task, input_sets, controls)
    for key, value in dict(expected, environment=environment).items():
        if binding["manifest"].get(key) != value:
            raise RunBindingError("live run identity mismatch: " + key)
