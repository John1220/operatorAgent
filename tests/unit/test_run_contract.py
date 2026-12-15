"""Durable evidence/resume gates, using real Conductor + real artifact I/O."""
import copy
import contextlib
import io
import json
import subprocess
import sys
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

from operator_agent.core import run_contract as rc
from operator_agent.core.artifact_store import ArtifactStore
from operator_agent.core.contract import freeze_from_task
from operator_agent.core.schemas import (ConstraintSpec, Precision, SourceSpec, TargetSpec,
    TaskComplexity, TaskSchema, TaskType)
#: 2026-12-08：`_conductor` / `_run` 随旧内层循环退役 —— 它们是「跑一遍 Conductor」的
#: 驱动器，本文件里 16 条用例守的正是那条编排接线（续跑、围栏、sidecar 漂移），
#: 编排层没了 ⇒ 那 16 条一并删除。
#:
#: 留下来的三条守的是 `core/run_contract.py` **自身**的判据（原子写失败保旧快照、
#: 非有限诊断不许被写成 0、协议清单含数值与准入门实现），不经过编排层。
#:
#: `_task` / `_inputs` / `SNAP` 三个夹具原先住在已删的 `test_resume_integrity.py`，
#: 它们是**活的数据**，就地内联。
SNAP = "execution_snapshot.json"


def _task(task_id="resumecase", min_speedup=5.0):
    return TaskSchema(
        task_id=task_id,
        task_type=TaskType.OPERATOR_GENERATION,
        source=SourceSpec(kernel_type="matmul", complexity=TaskComplexity.MEDIUM),
        target=TargetSpec(hardware="mock_gpu", dsl="python"),
        constraints=ConstraintSpec(precision=Precision.FP32, min_speedup=min_speedup,
                                   max_error=1e-3))


def _inputs(n=32):
    rng = np.random.default_rng(0)
    return {"A": rng.standard_normal((n, n)).astype(np.float32),
            "B": rng.standard_normal((n, n)).astype(np.float32)}




def hold(c, task, inputs, source, *, rounds=2):
    c.max_optimize_rounds = rounds
    # All file/contract/input negative controls must stop before routing/GPU.
    with mock.patch.object(c.router, "route", side_effect=AssertionError("routing on HOLD")), \
         mock.patch.object(c.backend, "get_hardware_info", side_effect=AssertionError("GPU on HOLD")), \
         mock.patch.object(c.designer, "run", side_effect=AssertionError("LLM on HOLD")), \
         contextlib.redirect_stdout(io.StringIO()):
        art = c.execute(task, inputs, target_gflops=0, resume_from=str(source))
    assert not art.all_passed
    assert len(art.verification_results) == 1
    assert art.verification_results[0].metrics["run_identity_unknown"] is True
    assert all(v is False for v in art.verification_results[0].metrics["eligibility"].values())
    result = json.loads((Path(art.saved_dir) / "result.json").read_text())
    assert result["resume"] == art.resume_status
    assert not (Path(art.saved_dir) / SNAP).exists()
    return art


















def test_atomic_failure_preserves_old_snapshot_and_cleans_unique_temporary(tmp_path):
    path = tmp_path / SNAP
    rc.atomic_json(path, {"old": True})
    def torn(data, f, **kw):
        f.write('{"torn":')
        raise OSError("disk full")
    with mock.patch.object(rc.json, "dump", side_effect=torn), pytest.raises(OSError):
        rc.atomic_json(path, {"new": True})
    assert json.loads(path.read_text()) == {"old": True}
    assert not list(tmp_path.glob("*.tmp"))










def test_nonfinite_diagnostics_are_explicit_not_zero_or_nonstandard_json(tmp_path):
    data = rc.audit_value({"bad_reference": float("inf"), "bad_error": float("nan")})
    path = tmp_path / "audit.json"
    rc.atomic_json(path, data)
    assert json.loads(path.read_text()) == {"bad_reference": {"$nonfinite": "+inf"},
                                           "bad_error": {"$nonfinite": "nan"}}
    assert "Infinity" not in path.read_text()
    with pytest.raises(ValueError):
        rc.digest({"atol": float("nan")})








def test_protocol_includes_numeric_and_admission_gate_implementations():
    sources = rc.protocol_identity()
    for file in ("core/tolerance.py", "decide/measurement.py", "decide/eligibility.py", "decide/oracle.py", "core/confirm.py"):
        assert len(sources["operator_agent/" + file]) == 64


def test_live_sidecar_boolean_to_integer_drift_is_not_hidden_by_python_equality(tmp_path):
    binding = rc.create(_task("bool-drift", 0), [_inputs()], {"name": "MockGPU"})
    rc.write(tmp_path, binding)
    path = tmp_path / rc.CONTRACT
    data = json.loads(path.read_text())
    assert data["dtype_semantics"]["tf32"] is False
    data["dtype_semantics"]["tf32"] = 0
    assert data == binding["contract"]  # This is exactly the Python-equality trap.
    path.chmod(0o644)
    path.write_text(json.dumps(data))
    with pytest.raises(rc.RunBindingError, match="immutable sidecar drift"):
        rc.write(tmp_path, binding)
