"""New tasks use the complete suite. Sealed tasks retain their original identity."""
import json

import pytest

from operator_agent.app import hitl_tools as ht
from operator_agent.app.host_workflow import prepared_task
from operator_agent.core.contract import ContractError, freeze_from_task, load_dict
from operator_agent.decide.correctness_profiles import ATTENTION_FAMILY, attention_suite, restore_legacy_attention
from operator_agent.execute import host_task_budget as hb
from tests.unit.v018.test_candidate_plan import call
from tests.unit.v018.test_prepare import FUSED


ATTENTION = dict(operator="attention", precision="fp16", hardware="h20", dsl="triton",
                 shapes=[[1, 16, 4096, 128]], request="FlashAttention prefill causal and noncausal")


@pytest.mark.parametrize("formula", [
    "eps=1e-5, no affine, out=(s-mu)/sqrt(var+eps)",
    "（biased，eps=1e-5，无 affine），out=(s-mu)/sqrt(var+eps)。",
    "epsilon: 0.00001, out = (s-mu) / sqrt(variance + epsilon)",
    "out=(s-mu)/sqrt(var+1e-5)",
    "out=(s-mu)/SQRT( var + 1E-05 )",
    "out=(s-mu)*tl.rsqrt(var+eps), EPS=1e-5",
])
def test_fused_formula_bound_to_default(tmp_path, formula):
    response = call("prepare", tmp_path, **dict(FUSED, request=formula), stop_after="L2")
    reference = freeze_from_task(ht.build_task(FUSED))
    assert response["contract_hash"] == reference.hash
    assert len(json.loads((tmp_path / hb.POLICY).read_text())["required_case_ids"]) == 32


@pytest.mark.parametrize("formula", [
    "out=(s-mu)/sqrt(var+1e-3)",
    "eps=1e-5, no affine, out=(s-mu)/sqrt(var+1e-3)",
    "eps=1e-3, out=(s-mu)/sqrt(var+eps)",
    "out=(s-mu)/sqrt(var+eps)",
    "eps=1e-5, sqrt(var + eps * 2)",
    "eps=1e-5, sqrt(var + eps), rsqrt(var + 0.001)",
    "eps=1e-5, sqrt(var + 1e-5 + 1)",
    "eps=1e-5, sqrt(var) + 1e-5",
    "eps=1e-5, sqrt(var + other)",
    "eps=1e-5, sqrt(var + eps), affine=True",
    "eps=1e-5, sqrt(var + eps), unbiased variance",
    "eps=1e-5, sqrt(var + eps), epsilon=1e-4",
    "eps=1e-5, tl.rsqrt(var + 1e-50)",
    "eps=1e-5, √(var + 1e-3)",
])
def test_ambiguous_or_nondefault_formula_never_freezes(tmp_path, formula):
    with pytest.raises(ht.ToolError, match="contract_refused.*eps=1e-5"):
        call("prepare", tmp_path, **dict(FUSED, request=formula), stop_after="L2")
    for name in ("contract.json", "declaration.json", "run.json", "journal.jsonl", hb.POLICY):
        assert not (tmp_path / name).exists()
    assert call("prepare", tmp_path, **FUSED)["host_task"]["reserved"] == 0


@pytest.mark.parametrize("length", [1024, 2048, 4096])
def test_new_attention_has_one_suite_regardless_of_legacy_option(tmp_path, length):
    decl = dict(ATTENTION, shapes=[[1, 16, length, 128]])
    expected = freeze_from_task(ht.build_task(decl))
    assert len(expected.correctness_suite.cases) == ATTENTION_FAMILY["correctness_cases"] == 9
    for index, option in enumerate(({}, {"attention_tail": True}, {"attention_tail": False})):
        run = tmp_path / str(index)
        result = call("prepare", run, **decl, **option, stop_after="L2")
        assert result["contract_hash"] == prepared_task(run)[2].hash == expected.hash
        ids = json.loads((run / hb.POLICY).read_text())["required_case_ids"]
        assert sorted(ids) == sorted(c.case_id for c in attention_suite().cases)
        tail, = [c for c in expected.correctness_suite.cases if c.case_id == "s1537-nocausal"]
        assert tail.inputs.scalars["causal"] is False
        assert all(t.shape == (1, 16, 1537, 128) for t in tail.inputs.tensors)


def test_new_python_task_cannot_drop_tail_even_if_the_other_eight_are_exact():
    task = ht.build_task(ATTENTION)
    task.constraints.correctness_suite = attention_suite(tail=False).content_dict()
    with pytest.raises(ContractError, match="完整九例"):
        freeze_from_task(task)


def test_legacy_ledger_rebuild_and_reprepare_never_rewrite_suite(tmp_path, monkeypatch):
    task = ht.build_task(ATTENTION)
    restore_legacy_attention(task)
    with monkeypatch.context() as old:
        old.setattr(ht, "TOOL_VERSION", 36)
        initial = ht._prepare_unlocked(ATTENTION, tmp_path, task=task)
        hb.initialize_host_task(tmp_path, initial["contract_hash"])
    before = (tmp_path / "contract.json").read_bytes()
    payload = json.loads(before)["contract"]
    assert load_dict(payload).hash == initial["contract_hash"]
    with pytest.raises(ContractError, match="完整九例"):
        load_dict(dict(payload, hash=""))
    assert len(prepared_task(tmp_path)[2].correctness_suite.cases) == 8
    assert call("prepare", tmp_path, **ATTENTION)["contract_hash"] == initial["contract_hash"]
    assert (tmp_path / "contract.json").read_bytes() == before
    identity = tmp_path / "run.json"
    identity.write_text(json.dumps(dict(json.loads(identity.read_text()), tool_version=37)))
    with pytest.raises(ht.ToolError, match="contract_drift"):
        prepared_task(tmp_path)


def test_new_ledger_rejects_removed_tail(tmp_path):
    call("prepare", tmp_path, **ATTENTION)
    path = tmp_path / "contract.json"
    frozen = json.loads(path.read_text())
    frozen["contract"]["correctness_suite"] = attention_suite(tail=False).content_dict()
    path.write_text(json.dumps(frozen))
    with pytest.raises(ht.ToolError, match="contract_drift"):
        prepared_task(tmp_path)


@pytest.mark.parametrize("name", ["attention", "fused"])
def test_published_controls_bind_the_current_contract_and_both_sources(name, monkeypatch):
    from benchmarks.experiments.v018 import closure
    from operator_agent.core.run_contract import code_hash

    monkeypatch.setenv("OPERATOR_AGENT_INSTALLED_PY312", "1")
    published = closure.read(closure.ROOT / "docs/v018/closure.json")["controls"][name]
    decl, bad, good = closure.fixture(name)
    contract = freeze_from_task(ht.build_task(decl))
    assert published["contract"] == contract.hash
    assert published["suite"] == contract.correctness_suite.digest()
    assert published["primary_receipts"] == 3
    assert published["case_receipts"] == len(contract.correctness_suite.cases) * 3
    first, fixed, final = published["rounds"]
    assert first["source"] == code_hash(bad) and not first["passed"]
    assert fixed["source"] == final["source"] == code_hash(good)
    assert fixed["passed"] and final["passed"] and not final["cache"]
    if name == "attention":
        assert "attention_tail" not in decl
        assert set(first["failed"]) == {"s1537-nocausal"}
    else:
        assert bad.replace("_EPS = 1e-3", "_EPS = 1e-5") == good
