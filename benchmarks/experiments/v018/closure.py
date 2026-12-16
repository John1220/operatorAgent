"""Contract 37 controls. Offline by default. Only --execute INDEX deploys to H20."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from operator_agent.app.hitl_tools import TOOL_VERSION
from operator_agent.core.contract import load_dict
from operator_agent.core.run_contract import code_hash
from operator_agent.decide.reference_contract import ATTENTION_PY312, FUSED_LN_RESIDUAL_PY312, validate_receipt
from . import p7, p71, results, study
from .p1 import ROOT, read, require

CONTROLS = {"fused": (32, FUSED_LN_RESIDUAL_PY312), "attention": (9, ATTENTION_PY312)}
BUDGET = study.policy(verifications=3)


def fixture(name):
    decl, good = p71.fixture(name, "correct")
    if name == "fused":
        decl["request"] += ", eps=1e-5, no affine, out=(s-mu)/sqrt(var+eps)"
        bad = p71.change(good, "_EPS = 1e-5", "_EPS = 1e-3")
    else:
        decl.pop("attention_tail")
        bad = p7.fixture(name)[1]
    return decl, bad, good


def worker(work, name):
    from operator_agent.app.mcp_server import _call_tool
    from operator_agent.app.tool_calls import ToolCall
    decl, bad, good = fixture(name)
    target = dict(run_dir=str(work / "run"), stop_after="L2")
    _call_tool("operator_prepare", dict(target, host_budget=BUDGET, **decl))
    for purpose, source in (("explore", bad), ("explore", good), ("final", None)):
        args = dict(target, verification_purpose=purpose, backend="ssh", host="h20",
                    persistent=True, work_dir=(work / "remote").read_text(), timeout=480)
        if source:
            args.update(code=source, candidate_origin="outer")
        call = ToolCall("operator_verify", args)
        while (reply := call.poll()) is None:
            time.sleep(.15)
        require(not reply.get("isError"), "Verification failed before a verdict")
        receipt = json.loads(reply["content"][0]["text"])
        print(name, purpose, receipt.get("levels"), file=sys.stderr, flush=True)
        require(receipt["levels"]["L2"] == (source != bad), "Unexpected control verdict")


def execute(root, gpu):
    require(TOOL_VERSION == 37, "Requires contract 37")
    root.mkdir(mode=0o700, parents=True)
    for name in CONTROLS:
        p7.wait_gpu(gpu)
        work = root / name
        _, uuid, env, runtime = study.setup(work, name, "compact", BUDGET, gpu)
        (work / "meta.json").write_text(json.dumps(dict(gpu=uuid, tool_version=37, budget=BUDGET)))
        env.update(runtime)
        env["PYTHONPATH"] += os.pathsep + str(ROOT)
        subprocess.run([sys.executable, "-m", __spec__.name, str(work), "--worker", name],
                       cwd=runtime["PYTHONPATH"], env=env, check=True)
        audit(work, name)


def audit(work, name):
    size, reference = CONTROLS[name]
    decl, bad, good = fixture(name)
    run = work / "run"
    meta = read(work / "meta.json")
    require(meta["budget"] == BUDGET and meta["tool_version"] == 37
            and read(run / "declaration.json") == decl, "Wrong control")
    info = results.evidence(run, meta)
    first, fixed, final = rows = info["rounds"]
    contract = load_dict(read(run / "contract.json")["contract"])
    suite = contract.correctness_suite
    require(info["final"] and info["suite_size"] == size and contract.reference_contract == reference
            and [r["purpose"] for r in rows] == ["explore", "explore", "final"]
            and first["kind"] == "numeric" and first["failed"] and not first["passed"]
            and first["source"] == code_hash(bad) and fixed["source"] == final["source"] == code_hash(good)
            and fixed["passed"] and final["passed"], "Control, reference or final mismatch")
    if name == "attention":
        require(set(first["failed"]) == {"s1537-nocausal"}, "Unexpected Attention failure")
    expected_ids = sorted(c.case_id for c in suite.cases)
    require(expected_ids == sorted(read(run / "host-task-policy.json")["required_case_ids"]), "Policy drift")
    for row in rows:
        result = read(run / f"verify-{row['verification_round']}" / "result.json")
        metrics = next(v["metrics"] for v in result["verdicts"] if v["level"] == "L2")
        cases = metrics["correctness"]["cases"]
        require(row["device"] and not row["cache"] and "L3" not in row["levels"]
                and not metrics.get("reference_identity_unknown") and len(metrics["reference_receipts"]) == 1
                and row["suite"] == suite.digest() and len(cases) == size
                and sorted(c["case_id"] for c in cases) == expected_ids, "Incomplete H20 execution")
        validate_receipt(reference, metrics["reference_receipts"][0])
        for case in cases:
            require(case["verdict"] in ("passed", "failed") and case["metrics"]["compared_elements"] > 0,
                    "Unmeasured case")
            validate_receipt(reference, case["metrics"]["reference_receipt"])
    return dict(contract=info["contract"], suite=first["suite"], cases=size, device="NVIDIA H20",
                primary_receipts=len(rows), case_receipts=size * len(rows),
                rounds=[{k: row[k] for k in ("n", "purpose", "source", "passed", "cases", "failed", "cache")}
                        for row in rows])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--execute", type=int, metavar="INDEX")
    group.add_argument("--worker", choices=CONTROLS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.worker:
        worker(root, args.worker)
    else:
        if args.execute is not None:
            execute(root, args.execute)
        require(len({read(root / name / "meta.json")["gpu"] for name in CONTROLS}) == 1, "GPU changed")
        print(json.dumps(dict(tool_version=37, controls={n: audit(root / n, n) for n in CONTROLS}), indent=2))
