"""Deterministic case evidence tests, not actual GPU performance claims."""
import contextlib
import copy
import io
import json
import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from operator_agent import KernelDatabase
from operator_agent.core.backend_caps import Cap
from operator_agent.core.confirm import ConfirmRecord, confirm_metrics, confirm_persist
from operator_agent.core.contract import case_key
from operator_agent.decide.eligibility import aggregate_speedup, decision_speedup, performance_verdict
from operator_agent.core.kernel_db import FailureDatabase
from operator_agent.decide.oracle import admit_to_corpus
from operator_agent.core.schemas import (ConstraintSpec, Precision, SourceSpec, TargetSpec,
                                    TaskSchema, UnifiedSketch)
from operator_agent.decide.verifier import Verifier
from operator_agent.core.workload import confirmation_evidence
from tests.backend_fakes import DeclaredFakeBackend

CODE = "def kernel(A, B):\n    return A @ B\n"
A, B, C = "A=16x16|B=16x16", "A=32x32|B=32x32", "A=64x64|B=64x64"


def inputs(n):
    return {k: np.ones((n, n), dtype=np.float32) for k in ("A", "B")}


def task(**overrides):
    cons = dict(precision=Precision.FP32, min_speedup=1.05, max_error=1e-3,
                required_cases=(A, B), case_weights={A: 1., B: 1.},
                aggregate="mean", max_regression={A: .1, B: .1},
                shapes=((16, 16, 16), (32, 32, 32)))
    cons.update(overrides)
    return TaskSchema(task_id="workload-local-fixture", source=SourceSpec(kernel_type="matmul"),
        target=TargetSpec(hardware="nvidia_gpu", dsl="python", required_caps=(Cap.REAL_DEVICE,)),
        constraints=ConstraintSpec(**cons))


def backend(change=None):
    calls = []
    def bench(code, x, *args, **kwargs):
        n = x["A"].shape[0]
        calls.append(n)
        window = "fixture-window-" + str(len(calls))
        identity = {"host": "fixture", "device": "cuda:0", "visible_index": 0, "name": "NVIDIA H20", "cuda_visible_devices": "0"}
        p = dict(success=True, mode="real", device="cuda:0", gflops=1., gpu_util_pct=0,
            candidate=dict(median_time_ms=.2, min_time_ms=.2, avg_time_ms=.2,
                max_time_ms=.2, runs=30, dispersion_iqr_over_median=0),
            baselines={"pytorch_eager": dict(median_time_ms=.4)}, baseline_selected="pytorch_eager",
            paired=dict(arm_identity={"candidate": identity, "baseline": identity},
                        arm_windows={"candidate": window, "baseline": window}))
        if change:
            change(p, n, len(calls))
        return p
    b = DeclaredFakeBackend(caps={Cap.REAL_DEVICE}, benchmark_with_baselines=bench,
        get_hardware_info=lambda: dict(name="NVIDIA H20", device="cuda:0", compute_capability="9.0"))
    return b, calls


def measure(change=None, t=None, ns=(16, 32)):
    b, calls = backend(change)
    with contextlib.redirect_stdout(io.StringIO()):
        r = Verifier(b)._verify_performance(CODE, [inputs(n) for n in ns], 0., t or task(),
                                           static_guards=True, correctness_verified=True)
    return r, calls




def test_all_cases_use_full_oracle_and_only_two_measurements():
    r, calls = measure()
    assert r.passed and calls == [16, 32]
    for key, row in r.metrics["cases"].items():
        assert row["observation"]["eligibility"] == row["eligibility"]
        assert row["measurement_validity"] == "valid"
        assert row["eligibility"]["can_persist"] is True
        assert row["contract_hash"] == r.metrics["contract_hash"]
    assert r.metrics["observation"]["eligibility"] == r.metrics["eligibility"]


@pytest.mark.parametrize("bad", ("load", "noise", "floor", "cross_window", "cross_device", "missing", "contract"))
def test_bad_secondary_cannot_inherit_primary_qualification(bad):
    def change(p, n, count):
        if n != 32:
            return
        if bad == "load": p["gpu_util_pct"] = 80
        elif bad == "noise": p["candidate"]["dispersion_iqr_over_median"] = .2
        elif bad == "floor": p["candidate"]["median_time_ms"] = .001
        elif bad == "cross_window": p["paired"]["arm_windows"]["baseline"] = "other"
        elif bad == "cross_device": p["paired"]["arm_identity"]["baseline"] = dict(visible_index=0, name="NVIDIA H20", cuda_visible_devices="1")
        elif bad == "missing": p.update(success=False, error="missing fixture observation")
        else: p["contract_hash"] = "wrong-contract"
    r, calls = measure(change)
    m = r.metrics
    assert m["cases"][A]["eligibility"]["can_persist"] is True
    assert m["eligibility"]["can_persist"] is False
    if bad != "missing":
        assert m["cases"][B]["speedup_vs_baseline"] is not None  # raw diagnostics retained
    assert calls == [16, 32]
    if bad in ("floor", "cross_window", "cross_device", "missing", "contract"):
        assert not r.passed
        assert m["performance_verdict"]["value"] is None
    else:
        assert m["measurement_validity"] == "degraded"



















def test_extra_diagnostic_case_cannot_change_declared_scope():
    def change(p, n, count):
        if n == 32: p["gpu_util_pct"] = 80
    t = task(required_cases=(A,), case_weights={A: 1.}, max_regression={A: .1}, shapes=())
    r, _ = measure(change, t)
    assert r.passed and r.metrics["eligibility"]["can_persist"] is True
    assert r.metrics["cases"][B]["eligibility"]["can_persist"] is False


@pytest.mark.parametrize("value", (math.nan, math.inf, -math.inf, True))
def test_nonfinite_cannot_be_aggregated_or_confirmed(value):
    assert aggregate_speedup({A: 1., B: 1.}, {A: 2., B: value}, "mean")[0] is None
    assert not confirm_persist(2., "valid", ConfirmRecord(True, value, "valid"), 1.05)[0]


def test_declared_hard_regression_is_not_ignored_without_aggregate():
    assert performance_verdict(1.05, primary_speedup=2., max_regression={B: .1},
                               regression_over_limit_value=True)[0] is False
    assert performance_verdict(1.05, primary_speedup=2., max_regression={B: .1},
                               regression_over_limit_value=None)[0] is False


def test_missing_baseline_does_not_turn_objective_into_gflops_success():
    b = DeclaredFakeBackend(caps={Cap.REAL_DEVICE},
        benchmark=lambda *a, **k: dict(avg_time_ms=.2, median_time_ms=.2, gflops=1., memory_bandwidth_gbs=1.),
        get_hardware_info=lambda: dict(name="NVIDIA H20", device="cuda:0"))
    v = Verifier(b)
    v._measure_baseline = lambda *a: None
    with contextlib.redirect_stdout(io.StringIO()):
        r = v._verify_performance(CODE, [inputs(16), inputs(32)], 0., task())
    assert not r.passed
    assert r.metrics["performance_verdict"]["basis"] == "objective"
    assert r.metrics["performance_verdict"]["value"] is None
