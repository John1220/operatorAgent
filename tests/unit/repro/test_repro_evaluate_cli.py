import json
import shutil

import pytest

from operator_agent.repro import binding, evaluate, evaluator, held_out


DEFECT = "def kernel(*, x, trigger):\n    return x + (1 if trigger else 0)\n"
FIX = "def kernel(*, x, trigger):\n    return x\n"
REFERENCE = "def reference(*, x, trigger):\n    return x\n"
TEST = '''
import unittest

import numpy as np
import repro_gate


class TestRepro(unittest.TestCase):
    def test_target(self):
        repro_gate.assert_kernel_matches(inputs={"x": np.array([1.0], dtype=np.float32)},
                                         kwargs={"trigger": True})

    def test_control(self):
        repro_gate.assert_kernel_matches(inputs={"x": np.array([1.0], dtype=np.float32)},
                                         kwargs={"trigger": False})
'''


@pytest.fixture
def portable_case(tmp_path):
    case_dir = tmp_path / "repro"
    case_dir.mkdir()
    case = {
        "schema": evaluator.CASE_SCHEMA,
        "case_id": "portable-repro",
        "versions": {"defect": "defect.py"},
        "reference": "reference.py",
        "test": "test_repro.py",
        "target_tests": ["test_repro.py::TestRepro::test_target"],
        "control_tests": ["test_repro.py::TestRepro::test_control"],
        "gate": {"precision": "fp32", "task_max_error": None,
                 "atol": 0.0, "rtol": 0.0, "rho": 1.0},
        "repeats": 2,
    }
    (case_dir / "evaluator.json").write_text(json.dumps(case), encoding="utf-8")
    (case_dir / "defect.py").write_text(DEFECT, encoding="utf-8")
    (case_dir / "reference.py").write_text(REFERENCE, encoding="utf-8")
    (case_dir / "test_repro.py").write_text(TEST, encoding="utf-8")
    return case_dir


def test_cli_evaluates_portable_case_with_external_fix(portable_case, tmp_path, capsys):
    fix = tmp_path / "patched.py"
    fix.write_text(FIX, encoding="utf-8")
    receipt_path = tmp_path / "receipt.json"

    status = evaluate.main(["--case", str(portable_case), "--fix", str(fix),
                            "--output", str(receipt_path), "--quiet"])

    assert status == evaluate.EXIT_REPRODUCED
    assert json.loads(capsys.readouterr().out)["verdict"] == evaluator.REPRODUCED
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert [run["version"] for run in receipt["runs"]] == ["defect", "defect", "fix", "fix"]
    assert receipt["identity"]["versions"]["fix"]["sha256"] == binding.sha256_file(fix)
    assert receipt["gate"]["rtol"] == 0.0
    assert all(call["rtol"] == 0.0 for run in receipt["runs"]
               for calls in run["calls"].values() for call in calls)


def test_cli_reports_missing_fix_as_input_error(portable_case, capsys):
    status = evaluate.main(["--case", str(portable_case), "--quiet"])

    assert status == evaluate.EXIT_INFRA
    assert "--fix" in capsys.readouterr().err


def test_cli_reports_non_object_case_as_input_error(portable_case, capsys):
    (portable_case / "evaluator.json").write_text("[]", encoding="utf-8")

    assert evaluate.main(["--case", str(portable_case), "--quiet"]) == evaluate.EXIT_INFRA
    assert "JSON 对象" in capsys.readouterr().err


def test_evaluate_refuses_changes_to_the_test_between_rounds(portable_case, tmp_path, monkeypatch):
    fix = tmp_path / "patched.py"
    fix.write_text(FIX, encoding="utf-8")
    submission = portable_case / "test_repro.py"
    original_hash = binding.sha256_file(submission)

    def run_with_change(*, version_path, reference_path, test_path, **unused):
        files = {"impl.py": binding.sha256_file(version_path),
                 "reference.py": binding.sha256_file(reference_path),
                 "test_repro.py": binding.sha256_file(test_path)}
        submission.write_text(TEST + "# changed during evaluation\n", encoding="utf-8")
        return {"status": "ok", "manifest": {"files": files}}

    monkeypatch.setattr(evaluator, "run_once", run_with_change)
    receipt = evaluator.evaluate(portable_case, fix_path=fix, log=lambda _: None)

    assert receipt["verdict"] == evaluator.INFRA
    assert "test_repro.py" in receipt["reasons"][0]
    assert receipt["identity"]["submission"]["sha256"] == original_hash


@pytest.mark.skipif(shutil.which("openssl") is None, reason="requires openssl")
def test_cli_uses_visible_submission_for_sealed_material(portable_case, tmp_path, capsys):
    manifest = portable_case / "evaluator.json"
    case = json.loads(manifest.read_text(encoding="utf-8"))
    case["versions"]["fix"] = "fixed.py"
    case["gate"] = {"precision": "fp32", "task_max_error": None}
    manifest.write_text(json.dumps(case), encoding="utf-8")
    (portable_case / "fixed.py").write_text(FIX, encoding="utf-8")
    (portable_case / "test_repro.py").write_text(TEST.replace("True", "False"), encoding="utf-8")
    sealed = tmp_path / "sealed"
    key_file = tmp_path / "evaluation-key"
    key = "unit-test-key"
    key_file.write_text(key, encoding="utf-8")
    held_out.seal(portable_case, sealed, key)
    visible = tmp_path / "visible"
    visible.mkdir()
    submission = visible / "test_repro.py"
    submission.write_text(TEST, encoding="utf-8")
    args = ["--case", str(visible), "--held-out-root", str(sealed),
            "--key-file", str(key_file), "--max-attempts", "1", "--quiet"]

    assert evaluate.main(args) == evaluate.EXIT_REPRODUCED
    assert json.loads(capsys.readouterr().out)["verdict"] == evaluator.REPRODUCED
    assert evaluate.main(args) == evaluate.EXIT_INFRA
    assert "已达上限" in capsys.readouterr().err


def _comparison_run(version, repeat, *, triggered):
    tests = [{"id": "target", "kind": "gate_failure" if triggered else "passed",
              "outcome": "failed" if triggered else "passed"},
             {"id": "control", "kind": "passed", "outcome": "passed"}]
    identity = {"impl_sha256": version, "reference_sha256": "reference", "n_compared": 1}
    return {
        "version": version, "repeat": repeat, "status": "ok", "tests": tests,
        "manifest": {"files": {"impl.py": version, "reference.py": "reference"}},
        "calls": {"target": [dict(identity, passed=not triggered)],
                  "control": [dict(identity, passed=True)]},
    }


@pytest.mark.parametrize(("run_index", "test_id"), [(1, "target"), (0, "control"), (3, "target")])
def test_judge_requires_comparisons_for_each_required_test_in_each_round(run_index, test_id):
    case = {"target_tests": ["target"], "control_tests": ["control"]}
    runs = [_comparison_run(version, repeat, triggered=version == "defect")
            for version in ("defect", "fix") for repeat in range(2)]
    assert evaluator.judge(case, runs, static_violations=[])[0] == evaluator.REPRODUCED

    del runs[run_index]["calls"][test_id]

    assert evaluator.judge(case, runs, static_violations=[])[:2] == (
        evaluator.NOT_A_REPRO, evaluator.REASON_GATE_MISSING)


def test_failed_fix_does_not_imply_target_triggered_on_defect():
    case = {"target_tests": ["target"], "control_tests": ["control"]}
    runs = [_comparison_run(version, repeat, triggered=version == "fix")
            for version in ("defect", "fix") for repeat in range(2)]

    assert evaluator.judge(case, runs, static_violations=[])[:2] == (
        evaluator.NOT_A_REPRO, evaluator.REASON_NO_TRIGGER)


def test_no_comparable_values_cannot_establish_reproduction():
    case = {"target_tests": ["target"], "control_tests": ["control"]}
    runs = [_comparison_run(version, repeat, triggered=version == "defect")
            for version in ("defect", "fix") for repeat in range(2)]
    runs[0]["calls"]["target"][0]["n_compared"] = 0
    assert evaluator.judge(case, runs, static_violations=[])[:2] == (
        evaluator.NOT_A_REPRO, evaluator.REASON_GATE_OUTCOME)
