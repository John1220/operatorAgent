"""双版本评测：同一份提交的测试，分别绑到缺陷版与修复版上跑，然后判定。

## 三个部分缺一不可

`patch_passes` 只是「修复版通过了」，它单独不说明任何复现存在；一个什么都没测的
测试也能让修复版通过。所以 `reproduced` 要求同时成立：

1. **缺陷版稳定触发**：同一个目标用例在**每一轮**都失败，而且失败来自
   `repro_gate` 的数值断言（`kind=gate_failure`），不是别的断言、不是异常、不是跳过；
2. **缺陷版对照通过**：声明的对照用例在缺陷版上通过 —— 它把「不是这段输入/这条路径
   的问题」从结论里排除掉；
3. **修复版全部通过**：修复版每一轮每个用例都过。

再加两条形态约束：两次运行执行的用例集合必须相同；同一版本的多轮结论必须逐用例一致
（否则是 `unstable`，不能记作稳定触发）。

## 判定与记录分开

判定只读运行事实；回执把**可核对**的东西都留下：绑定了哪些文件的哪个 sha256、
容差表算出的 atol/rtol/rho、每个用例的结局与耗时、`repro_gate` 记下的每一次数值比较
（形状、dtype、坏点数、匹配率），以及环境版本。结论可以被别人照着回执重算。
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from . import binding, static_checks
from .infra import gpu as gpu_module, remote
from ..core import tolerance

SCHEMA = "repro-eval-receipt-v1"
CASE_SCHEMA = "repro-evaluator-case-v1"
TRAINING_EXPORT_RECEIPT = "training-repro-receipt.json"
REQUIRED_CASE_KEYS = ("case_id", "versions", "reference", "test",
                      "target_tests", "control_tests", "gate")

#: 结论只有五种，与总体设计里那张表一致。细分原因走 `reason_code`，不另立结论 ——
#: 否则同一次判别会同时有「结论」和「差点成为结论」两种说法，读的人得自己拼。
REPRODUCED = "reproduced"
PATCH_PASSES = "patch_passes"      # 单侧观测：只有修复版这一侧
PATCH_FAILS = "patch_fails"
NOT_A_REPRO = "not_a_repro"
INFRA = "infra"
FLAKY = "flaky"
VERDICTS = (REPRODUCED, PATCH_PASSES, PATCH_FAILS, NOT_A_REPRO, INFRA, FLAKY)

#: 细分原因（机器可读）。结论回答「能不能用」，这一格回答「为什么」。
REASON_OK = "ok"
REASON_STATIC_REFUSED = "static_refused"
REASON_NO_TRIGGER = "no_trigger"
REASON_CONTROL_FAILED = "control_failed"
REASON_MISMATCHED_TESTS = "mismatched_tests"
REASON_MISSING_TESTS = "missing_tests"
REASON_NON_NUMERIC_FAILURE = "non_numeric_failure"
REASON_GATE_MISSING = "gate_missing"
REASON_GATE_OUTCOME = "gate_outcome_mismatch"
REASON_FIX_FAILING = "fix_failing"
REASON_PROVENANCE = "provenance_mismatch"
REASON_EXECUTION_ERROR = "execution_error"
REASON_INSUFFICIENT_REPEATS = "insufficient_repeats"

#: 用例级**执行错误**：它不是数值判定，是「没测成」。设备不可用、缺依赖、超时都落在这里。
#: 早先这些被当成「修复版没通过」而记成 `patch_fails` —— 把环境故障记到补丁头上。
EXECUTION_ERROR_KINDS = ("error", "import_error", "timeout")

#: 每个版本至少要跑几轮才算「稳定」。一轮只能是偶然，不能叫稳定触发。
MIN_REPEATS = 2

_PRIVATE_RUN_ENV = frozenset(("REPRO_HELD_OUT_KEY", "REPRO_GATE_CONFIG", "REPRO_GATE_CALLS"))


def version_path(case, name) -> str:
    """`versions[name]` 可以是字符串（只有路径），也可以是 `{path, env}`。

    后者给真实上游案例用：缺陷树与修复树是两份 checkout，adapter 靠 PYTHONPATH
    决定 import 到哪一份 —— 否则「同一份提交绑两个版本」这句话就没有承载物。
    """
    entry = (case.get("versions") or {}).get(name)
    if isinstance(entry, dict):
        return entry.get("path", "")
    return entry or ""


def version_env(case, name) -> dict:
    entry = (case.get("versions") or {}).get(name)
    if isinstance(entry, dict) and isinstance(entry.get("env"), dict):
        return {str(k): str(v) for k, v in entry["env"].items()}
    return {}


class CaseError(ValueError):
    """case 描述本身不合约定 —— 不是被测实现的错，是评测输入的问题。"""


def load_case(material_dir, *, expected_sha256=None) -> dict:
    path = Path(material_dir) / "evaluator.json"
    if not path.is_file():
        raise CaseError(f"缺少 {path}")
    try:
        raw = path.read_bytes()
        if expected_sha256 is not None and hashlib.sha256(raw).hexdigest() != expected_sha256:
            raise CaseError("Frozen training case changed after preparation or export")
        case = json.loads(raw.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise CaseError(f"无法读取 evaluator.json: {exc}") from exc
    if not isinstance(case, dict):
        raise CaseError("evaluator.json 必须是 JSON 对象")
    if case.get("schema") != CASE_SCHEMA:
        raise CaseError(f"evaluator.json 的 schema 是 {case.get('schema')!r}，"
                        f"期望 {CASE_SCHEMA!r}")
    missing = [key for key in REQUIRED_CASE_KEYS if key not in case]
    if missing:
        raise CaseError(f"evaluator.json 缺字段: {missing}")
    for name in ("case_id", "reference", "test"):
        if not isinstance(case[name], str) or not case[name].strip():
            raise CaseError(f"{name} 必须是非空字符串")
    for name in ("versions", "gate"):
        if not isinstance(case[name], dict):
            raise CaseError(f"{name} 必须是 JSON 对象")
    if not isinstance(case["gate"].get("precision", "fp32"), str):
        raise CaseError("gate.precision 必须是字符串")
    for name in ("defect", "fix"):
        entry = case["versions"].get(name)
        if name == "fix" and entry is None:
            continue
        source = version_path(case, name)
        if not isinstance(source, str) or not source.strip():
            raise CaseError(f"versions.{name} 必须给出源码路径")
        if isinstance(entry, dict) and not isinstance(entry.get("env", {}), dict):
            raise CaseError(f"versions.{name}.env 必须是 JSON 对象")
    tests = []
    for name in ("target_tests", "control_tests"):
        ids = case[name]
        if not isinstance(ids, list) or not ids or any(
                not isinstance(test_id, str) or not test_id.strip() for test_id in ids):
            raise CaseError(f"{name} 必须是非空用例 ID 列表")
        tests.extend(ids)
    if len(tests) != len(set(tests)):
        raise CaseError("目标及对照用例 ID 必须互异")
    kinds = case.get("expected_kinds")
    if kinds is not None and (not isinstance(kinds, list)
                              or any(not isinstance(kind, str) or not kind for kind in kinds)):
        raise CaseError("expected_kinds 必须是失败类型列表")
    repeats = case.get("repeats")
    if repeats is not None and type(repeats) is not int:
        raise CaseError("repeats 必须是整数")
    return case


def gate_settings(case) -> dict:
    gate = case.get("gate") or {}
    precision = gate.get("precision", "fp32")
    frozen = {key: gate[key] for key in ("atol", "rtol", "rho") if key in gate} or None
    atol, rtol, rho = tolerance.l2_ruler(frozen, precision, gate.get("task_max_error"))
    result = {"precision": precision, "task_max_error": gate.get("task_max_error"),
              "atol": atol, "rtol": rtol, "rho": rho}
    if gate.get("reference_contract") is not None:
        result["reference_contract"] = gate["reference_contract"]
    return result


def frozen_files(material_dir, case) -> dict:
    """Verify the files of a captured case before binding any version."""
    declared = case.get("frozen_files", {})
    if not isinstance(declared, dict):
        raise CaseError("frozen_files must map file names to SHA-256 digests")
    for name, digest in declared.items():
        if (not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", name)
                or not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)):
            raise CaseError("frozen_files must contain simple names and SHA-256 digests")
        path = Path(material_dir) / name
        if path.is_symlink() or not path.is_file() or binding.sha256_file(path) != digest:
            raise CaseError(f"Frozen case file is missing or changed: {name}")
    return declared


def bound_inputs(material_dir, files) -> dict:
    return {name: (Path(material_dir) / name, digest)
            for name, digest in files.items() if name.endswith('.npz')}


# ── 后端 ─────────────────────────────────────────────────────────────────────

def _run_local(scratch: Path, *, timeout: float, per_test_timeout: float,
               extra_env=None) -> dict:
    command = [sys.executable, "repro_runner.py", "--dir", ".",
               "--test", "test_repro.py", "--out", "result.json",
               "--junit", "junit.xml",
               "--per-test-timeout", str(per_test_timeout)]
    environment = {key: value for key, value in {**os.environ, **(extra_env or {})}.items()
                   if key not in _PRIVATE_RUN_ENV}
    try:
        completed = subprocess.run(command, cwd=str(scratch), capture_output=True,
                                   text=True, timeout=timeout,
                                   env=environment)
    except subprocess.TimeoutExpired:
        return {"status": "infra", "reason": f"本地执行超时 ({timeout}s)", "tests": [],
                "calls": {}, "env": {}}
    return _read_run(scratch, completed.stdout, completed.stderr, completed.returncode)


def _run_ssh(scratch: Path, *, host, remote_python, remote_root, port=None, user=None,
             key_path=None, timeout: float, per_test_timeout: float,
             gpu=None, extra_env=None) -> dict:
    """远端跑一次提交的测试。管道细节在 `remote`，这里只管命令与产物。"""
    result = remote.run(
        scratch,
        command=(f"repro_runner.py --dir . --test test_repro.py --out result.json "
                 f"--junit junit.xml --per-test-timeout {per_test_timeout}"),
        fetch_names=("result.json", "junit.xml"), backend="ssh", host=host, port=port,
        user=user, key_path=key_path, remote_root=remote_root,
        remote_python=remote_python, timeout=timeout,
        env={key: value for key, value in
             {**({"CUDA_VISIBLE_DEVICES": gpu} if gpu else {}), **(extra_env or {})}.items()
             if key not in _PRIVATE_RUN_ENV})
    if result.get("status") != "ok":
        return {"status": "infra", "reason": result.get("reason", "远端失败"),
                "tests": [], "calls": {}, "env": {}, "identity": result.get("identity")}
    return _read_run(scratch, result.get("stdout"), result.get("stderr"),
                     result.get("returncode"), identity=result.get("identity"))


def _read_run(scratch: Path, stdout, stderr, returncode, *, identity=None) -> dict:
    path = scratch / "result.json"
    if not path.exists():
        return {"status": "infra",
                "reason": "runner 没有产出 result.json:\n" + (stderr or "")[-1500:],
                "tests": [], "calls": {}, "env": {}, "identity": identity}
    result = json.loads(path.read_text(encoding="utf-8"))
    result["stdout"] = (stdout or "")[-1000:]
    result["returncode"] = returncode
    if identity:
        result["identity"] = identity
    return result


# ── 判定 ─────────────────────────────────────────────────────────────────────

def _outcomes(run) -> dict:
    return {row["id"]: row["kind"] for row in run.get("tests") or []}


def _rows(run) -> dict:
    return {row["id"]: row for row in run.get("tests") or []}


def _stable(runs) -> bool:
    if len(runs) < 2:
        return True
    first = _outcomes(runs[0])
    return all(_outcomes(run) == first for run in runs[1:])


def _execution_errors(case, runs) -> list:
    """挑出用例级执行错误。声明过的目标失败形态（例如编译失败）不算环境问题。"""
    allowed = set(case.get("expected_kinds") or ["gate_failure"])
    targets = set(case["target_tests"])
    rows = []
    for run in runs:
        for row in run.get("tests") or []:
            if row.get("kind") not in EXECUTION_ERROR_KINDS:
                continue
            if (run.get("version") == "defect" and row.get("id") in targets
                    and row.get("kind") in allowed):
                continue
            rows.append((run.get("version"), run.get("repeat"), row.get("id"),
                         row.get("kind"), (row.get("message") or "")[:200]))
    return rows


def provenance_problems(run) -> list:
    """核对这一轮里每条比较记录的两侧来源是不是本次绑定的那两个文件。

    记录里的 `impl_sha256` / `reference_sha256` 由 gate 在调用时写下。它们必须等于
    绑定清单里的 `impl.py` / `reference.py` —— 于是「比的是绑定的算子与绑定的参考」
    成为可对账的事实，而不是一句声称。
    """
    manifest = ((run.get("manifest") or {}).get("files") or {})
    impl_sha, reference_sha = manifest.get("impl.py"), manifest.get("reference.py")
    if not impl_sha or not reference_sha:
        return ["本次运行没有绑定清单，无法核对比较来源"]
    problems = []
    for test_id, records in (run.get("calls") or {}).items():
        for record in records:
            if record.get("impl_sha256") != impl_sha:
                problems.append(f"{test_id}: 记录里的 impl 哈希 "
                                f"{record.get('impl_sha256')!r} != 绑定 {impl_sha!r}")
            if record.get("reference_sha256") != reference_sha:
                problems.append(f"{test_id}: 记录里的 reference 哈希 "
                                f"{record.get('reference_sha256')!r} != 绑定 {reference_sha!r}")
    return problems


def numeric_comparison_agrees(records, *, passed):
    """Require comparable values and a numeric outcome in the bound gate."""
    outcomes = [record.get("passed") for record in records
                if (record.get("n_compared") or 0) > 0 and not record.get("shape_mismatch")
                and not record.get("dtype_mismatch")]
    if passed:
        return bool(outcomes) and len(outcomes) == len(records) and all(
            outcome is True for outcome in outcomes)
    return False in outcomes


def _comparison_problem(run, test_id, *, passed):
    records = (run.get("calls") or {}).get(test_id)
    identity = f"{run['version']}#{run['repeat'] + 1} {test_id}"
    if not records:
        return REASON_GATE_MISSING, f"{identity} 缺少数值比较记录"
    if not numeric_comparison_agrees(records, passed=passed):
        return REASON_GATE_OUTCOME, f"{identity} 的用例结局与数值比较记录不一致"
    return None


def judge(case, runs, *, static_violations) -> tuple:
    """返回 (verdict, reason_code, reasons)。

    判定只读运行事实：不回看源码内容，也不回看归因标签。顺序是刻意的 ——
    先排除「没跑够」「没跑起来」「跑得不稳定」，再谈「跑出了什么」，
    最后才核对比对记录够不够格当证据。
    """
    if static_violations:
        return (NOT_A_REPRO, REASON_STATIC_REFUSED,
                ["静态守卫拒绝: " + "; ".join(
                    f"{item['code']}@{item['line']}" for item in static_violations)])

    bad = [run for run in runs if run.get("status") != "ok"]
    if bad:
        return INFRA, "execution_failed", [
            f"执行环境失败: {run.get('reason', '')[:300]}" for run in bad]

    defect = [run for run in runs if run.get("version") == "defect"]
    fix = [run for run in runs if run.get("version") == "fix"]
    if not defect or not fix:
        return INFRA, "missing_run", ["缺少某一版的运行记录"]
    if len(defect) < MIN_REPEATS or len(fix) < MIN_REPEATS:
        return (INFRA, REASON_INSUFFICIENT_REPEATS,
                [f"两版各需至少 {MIN_REPEATS} 轮才谈得上稳定："
                 f"缺陷版 {len(defect)} 轮、修复版 {len(fix)} 轮"])

    problems = _execution_errors(case, runs)
    if problems:
        return (INFRA, REASON_EXECUTION_ERROR,
                [f"{version}#{repeat} {test_id}: {kind} — {message}"
                 for version, repeat, test_id, kind, message in problems])

    if not _stable(defect) or not _stable(fix):
        return (FLAKY, "repeats_disagree",
                ["同一版本的多轮结论不一致 —— 不是稳定触发，先查确定性"])

    defect_rows, fix_rows = _rows(defect[0]), _rows(fix[0])
    if set(defect_rows) != set(fix_rows):
        return (NOT_A_REPRO, REASON_MISMATCHED_TESTS,
                ["两版执行的用例集合不同: "
                 f"仅在缺陷版 {sorted(set(defect_rows) - set(fix_rows))}，"
                 f"仅在修复版 {sorted(set(fix_rows) - set(defect_rows))}"])

    required = list(case["target_tests"]) + list(case["control_tests"])
    missing = [test_id for test_id in required if test_id not in defect_rows]
    if missing:
        return NOT_A_REPRO, REASON_MISSING_TESTS, [f"声明的用例没有被执行: {missing}"]

    for run in defect + fix:
        mismatched = provenance_problems(run)
        if mismatched:
            return (NOT_A_REPRO, REASON_PROVENANCE,
                    [f"{run.get('version')}#{run.get('repeat')} 的比较来源对不上: "
                     + "; ".join(mismatched[:3])])

    for test_id in case["control_tests"]:
        row = defect_rows[test_id]
        if row["outcome"] != "passed":
            return (NOT_A_REPRO, REASON_CONTROL_FAILED,
                    [f"缺陷版对照 {test_id} 未通过（{row['kind']}）—— "
                     f"差异不是这条路径的，不能当复现"])

    expected_kinds = set(case.get("expected_kinds") or ["gate_failure"])
    for test_id in case["target_tests"]:
        row = defect_rows[test_id]
        if row["outcome"] != "passed" and row["kind"] not in expected_kinds:
            return (NOT_A_REPRO, REASON_NON_NUMERIC_FAILURE,
                    [f"缺陷版在 {test_id} 上的结局是 {row['kind']}，"
                     f"不是声明的数值断言失败 {sorted(expected_kinds)}: "
                     f"{row.get('message', '')[:200]}"])
    failing = [test_id for test_id, row in fix_rows.items() if row["outcome"] != "passed"]
    for test_id in failing:
        if fix_rows[test_id]["kind"] != "gate_failure":
            return (NOT_A_REPRO, REASON_NON_NUMERIC_FAILURE,
                    [f"修复版在 {test_id} 上的结局是 {fix_rows[test_id]['kind']}"])

    fix_checks = list(dict.fromkeys(required + failing))
    for version_runs, rows, test_ids in ((defect, defect_rows, required),
                                         (fix, fix_rows, fix_checks)):
        for run in version_runs:
            for test_id in test_ids:
                problem = _comparison_problem(run, test_id, passed=rows[test_id]["outcome"] == "passed")
                if problem:
                    reason, detail = problem
                    return NOT_A_REPRO, reason, [detail]

    not_triggered = [test_id for test_id in case["target_tests"]
                     if defect_rows[test_id]["outcome"] == "passed"]
    if not_triggered:
        return (NOT_A_REPRO if failing else PATCH_PASSES, REASON_NO_TRIGGER,
                [f"缺陷版在 {not_triggered} 上的数值比较通过，未触发目标差异"])
    if failing:
        return (PATCH_FAILS, REASON_FIX_FAILING,
                [f"缺陷版触发，修复版仍有用例数值比较失败: {failing}"])

    reasons = [f"缺陷版 {len(case['target_tests'])} 个目标用例每轮均为 gate_failure；"
               f"对照 {len(case['control_tests'])} 个通过；"
               f"修复版 {len(fix_rows)} 个用例每轮全过",
               f"各版本重复 {len(defect)} 轮结论一致；"
               f"每轮比较记录的 impl/reference 哈希与绑定清单一致"]
    return REPRODUCED, REASON_OK, reasons


# ── 主流程 ───────────────────────────────────────────────────────────────────

def run_once(*, version_path, reference_path, test_path, gate, backend="local",
             host=None, port=None, user=None, key_path=None,
             remote_python="/usr/bin/python3", remote_root="/data3/repro-eval",
             timeout=1800.0, per_test_timeout=300.0, gpu=None, keep=False,
             extra_env=None, log=None, inputs=None) -> dict:
    """绑一次、跑一次、收拾干净。评测器与导出器共用这一条。

    抽出来的理由：导出的测试要「在缺陷版上自检」，那一步不该另写一套绑定与派发 ——
    否则自检通过的东西和评测器真正跑的东西可能不是一回事。
    """
    scratch = Path(tempfile.mkdtemp(prefix="repro-run-"))
    try:
        manifest = binding.build(
            scratch, version=version_path, reference=reference_path, test=test_path,
            gate_config=gate, inputs=inputs)
        for name, (_, digest) in (inputs or {}).items():
            if manifest["files"].get(name) != digest:
                return {"status": "infra", "reason": f"Bound input changed: {name}",
                        "manifest": manifest}
        if log:
            log(f"绑定 {manifest['files']['impl.py'][:12]} → {scratch.name}")
        if backend == "ssh":
            run = _run_ssh(scratch, host=host, port=port, user=user, key_path=key_path,
                           remote_python=remote_python, remote_root=remote_root,
                           timeout=timeout, per_test_timeout=per_test_timeout, gpu=gpu,
                           extra_env=extra_env)
        else:
            run = _run_local(scratch, timeout=timeout,
                             per_test_timeout=per_test_timeout, extra_env=extra_env)
        run["manifest"] = manifest
        return run
    finally:
        if not keep:
            shutil.rmtree(scratch, ignore_errors=True)


def evaluate(material_dir, *, case_dir=None, submission_test=None, fix_path=None, backend="local",
             host=None, port=None, user=None, key_path=None,
             remote_python="/usr/bin/python3", remote_root="/data3/repro-eval",
             repeats=None, timeout=1800.0, per_test_timeout=300.0, gpu=None,
             gpu_choice=None, output=None, keep=False, log=print,
             expected_case_sha256=None) -> dict:
    """判一次提交。

    `material_dir` 是**评测侧**的目录（case 描述、缺陷版、修复版、参考实现）。留出案例
    里它是解密出来的临时目录，开发案例里就是 case 目录本身。

    `submission_test` 是**提交物**：要判的那份测试。留出案例必须显式给（它住在
    Agent 可见目录里，不在评测材料里）；开发案例则回落到 case 描述里写的那一份。

    `fix_path` 可指定待复验的补丁文件。省略时使用案例里的 `versions.fix`。

    `expected_case_sha256` 是**调用方断言的 case 身份**：留出案例没有导出回执，
    它的完整性由密封清单保证（解封时逐文件核对过摘要），那份摘要就是这里要的
    case 身份。断言与实际字节对不上，照样拒绝。
    """
    material_dir = Path(material_dir)
    case_dir = Path(case_dir or material_dir)
    export_receipt_path = material_dir / TRAINING_EXPORT_RECEIPT
    case_sha = None
    if export_receipt_path.is_file():
        exported = json.loads(export_receipt_path.read_text(encoding="utf-8"))
        case_sha = exported.get("case_sha256") if isinstance(exported, dict) else None
        if not isinstance(case_sha, str) or not re.fullmatch(r"[0-9a-f]{64}", case_sha):
            raise CaseError("Training export receipt is missing its case digest")
    elif expected_case_sha256 is not None:
        if (not isinstance(expected_case_sha256, str)
                or not re.fullmatch(r"[0-9a-f]{64}", expected_case_sha256)):
            raise CaseError("expected_case_sha256 must be a sha256 hex digest")
        case_sha = expected_case_sha256
    case = load_case(material_dir, expected_sha256=case_sha)
    frozen = frozen_files(material_dir, case)
    if frozen and case_sha is None:
        raise CaseError("A frozen training case requires its original export receipt")
    inputs = bound_inputs(material_dir, frozen)
    if frozen and submission_test is not None:
        raise CaseError("A frozen case supplies its own regression test")
    if repeats is None:
        repeats = case.get("repeats")
    try:
        repeats = MIN_REPEATS if repeats is None else int(repeats)
    except (TypeError, ValueError, OverflowError) as exc:
        raise CaseError("repeats 必须是整数") from exc
    if repeats < MIN_REPEATS:
        # 一轮只能是偶然。要求两轮是从「稳定触发」这个词里读出来的，不是额外加的。
        raise CaseError(f"repeats={repeats}: 每个版本至少 {MIN_REPEATS} 轮，"
                        f"否则一次触发会被当成稳定复现")
    try:
        gate = gate_settings(case)
    except (ValueError, OverflowError) as exc:
        raise CaseError(f"gate 配置无效：{exc}") from exc
    test_root = material_dir if frozen else case_dir
    test_path = Path(submission_test) if submission_test else test_root / case["test"]
    reference_path = material_dir / case["reference"]
    versions = {}
    for name in ("defect", "fix"):
        if name == "fix" and fix_path is not None:
            versions[name] = Path(fix_path)
        else:
            configured = version_path(case, name)
            if not configured:
                raise CaseError("缺少修复版，请指定 --fix 或配置 versions.fix" if name == "fix"
                                else "evaluator.json 缺少 versions.defect")
            versions[name] = material_dir / configured
    for label, path in {"测试": test_path, "参考实现": reference_path,
                        "缺陷版": versions["defect"], "修复版": versions["fix"]}.items():
        if not path.is_file():
            raise CaseError(f"{label}文件不存在: {path}")

    test_source = test_path.read_bytes()
    test_sha = frozen.get(case["test"]) or hashlib.sha256(test_source).hexdigest()
    reference_sha = frozen.get(case["reference"]) or binding.sha256_file(reference_path)
    version_hashes = {name: binding.sha256_file(path) for name, path in versions.items()}
    if version_path(case, "defect") in frozen:
        version_hashes["defect"] = frozen[version_path(case, "defect")]
    try:
        violations = static_checks.check_source(test_source.decode("utf-8"))
    except UnicodeError as exc:
        raise CaseError(f"测试文件无法按 UTF-8 读取：{test_path}") from exc
    # 卡的选择收在**这一层**，而不是每个调用方各做一次：CLI、工具面、包评分都漏过一次
    # 「省略 gpu = 不钉卡 = 落在被别人占满的 0 号卡」，而那种错误会以 `infra/execution_error`
    # 出现，看起来像提交物的问题。默认交给 gpу 模块按远端空闲情况挑。
    if backend == "ssh" and gpu is None and gpu_choice in (None, "auto"):
        gpu, gpu_choice = gpu_module.resolve(None, backend=backend, host=host, port=port,
                                            user=user, key_path=key_path)

    runs = []
    started = time.time()
    if not violations:
        for version, source in versions.items():
            env = version_env(case, version)
            expected_files = {"impl.py": version_hashes[version], "reference.py": reference_sha,
                              "test_repro.py": test_sha}
            for repeat in range(repeats):
                run = run_once(
                    version_path=source,
                    reference_path=reference_path,
                    test_path=test_path, gate=gate, backend=backend, host=host,
                    port=port, user=user, key_path=key_path,
                    remote_python=remote_python, remote_root=remote_root,
                    timeout=timeout, per_test_timeout=per_test_timeout, gpu=gpu,
                    keep=keep, extra_env=env, inputs=inputs,
                    log=lambda message, _v=version, _r=repeat:
                        log(f"[{_v}#{_r + 1}] {message}"))
                run.update(version=version, repeat=repeat)
                files = run["manifest"]["files"]
                changed = [name for name, digest in expected_files.items() if files.get(name) != digest]
                if changed:
                    run.update(status="infra", reason=f"评测输入在运行期间变更：{', '.join(changed)}")
                runs.append(run)
                log(f"[{version}#{repeat + 1}] {run.get('status')} " + json.dumps(
                    _outcomes(run), ensure_ascii=False))

    verdict, reason_code, reasons = judge(case, runs, static_violations=violations)
    receipt = {
        "schema": SCHEMA,
        "case_id": case["case_id"],
        "verdict": verdict,
        "reason_code": reason_code,
        "reasons": reasons,
        "gate": gate,
        "backend": backend,
        "runs": [_slim(run) for run in runs],
        "static": violations,
        "identity": {
            "submission": {"path": _portable(test_path, case_dir),
                           "sha256": test_sha,
                           "from": "submission" if submission_test else "case"},
            "test": {"path": case["test"], "sha256": test_sha},
            "versions": {name: {"path": _portable(path, material_dir),
                                "sha256": version_hashes[name],
                                "env": sorted(version_env(case, name))}
                         for name, path in versions.items()},
            "reference": {"path": _portable(reference_path, material_dir),
                          "sha256": reference_sha},
            "gate_sha256": binding.sha256_file(
                Path(__file__).resolve().parent / "shipped" / "gate.py"),
            "tolerance_sha256": binding.sha256_file(
                Path(__file__).resolve().parent.parent / "core" / "tolerance.py"),
            "runner_sha256": binding.sha256_file(
                Path(__file__).resolve().parent / "shipped" / "runner.py"),
        },
        "host": ({"name": host, "port": port, "user": user, "remote_python": remote_python,
                  "gpu": gpu, "gpu_choice": gpu_choice}
                 if backend == "ssh" else {"name": "local", "gpu": gpu,
                                           "gpu_choice": gpu_choice}),
        "started_at": started,
        "finished_at": time.time(),
    }
    receipt["duration_s"] = round(receipt["finished_at"] - started, 3)
    if inputs:
        receipt["identity"]["inputs_sha256"] = {name: digest for name, (_, digest) in inputs.items()}
        receipt["identity"]["case_sha256"] = case_sha

    target = Path(output) if output else None
    if target:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n",
                          encoding="utf-8")
    return receipt


_REPO_ROOT = Path(__file__).resolve().parents[2]


def _portable(path, base) -> str:
    """回执里的路径：先相对 case 目录，再相对仓库根，都不行就写 `<eval-side>/<名字>`。

    为什么不留绝对路径：回执会进公开仓。评测侧的目录结构（`~/repro-held-out/...`）
    不该跟着泄出去，而「这份测试在评测侧」这句话，`<eval-side>/` 已经说清了。
    """
    raw = Path(path)
    for root in (base, _REPO_ROOT):
        try:
            return str(raw.resolve().relative_to(Path(root).resolve()))
        except (ValueError, OSError):
            continue
    return f"<eval-side>/{raw.name}"


def _slim(run) -> dict:
    """回执里保留结论需要的字段，砍掉整段 traceback 之外的重复内容。"""
    return {
        "version": run.get("version"),
        "repeat": run.get("repeat"),
        "status": run.get("status"),
        "reason": (run.get("reason") or "")[:2000],
        "tests": [{"id": row["id"], "outcome": row["outcome"], "kind": row["kind"],
                   "message": row.get("message", "")[:400],
                   "duration": row.get("duration")}
                  for row in run.get("tests") or []],
        "calls": {test_id: [{key: record[key] for key in
                             ("label", "shape", "dtype", "inputs", "kwargs",
                              "impl_sha256", "reference_sha256", "n_bad", "n_compared",
                              "total", "matched_ratio", "max_abs", "atol", "rtol",
                              "first_bad", "has_nonfinite")}
                            for record in records]
                  for test_id, records in (run.get("calls") or {}).items()},
        "env": run.get("env") or {},
        "identity": run.get("identity") or {},
        "manifest": (run.get("manifest") or {}).get("files") or {},
    }
