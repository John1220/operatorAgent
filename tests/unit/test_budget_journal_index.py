"""账本索引的**方向**：落后一格 ≠ 记录缺了。

`call-00N.json` 是逐调用的**记录**（原子、编号连续），`summary.json` 是 worker 每次变动后
整份重写的**派生索引** —— 两次写之间没有跨文件原子性。于是有两种撕裂，方向相反：

* **索引落后**：worker 死在「写记录 → 刷新索引」之间。记录完整、索引少一格。
  记录只增、编号单调 ⇒ 这条路径只能让计数不变或变大 ⇒ 应当信任记录。
  2026-12-06 实测：HTTP 超时与监督侧截止落在同一毫秒时 1/8 概率走到这里
  （`test_task_budget_runtime::test_remaining_deadline_interrupts_blocked_model_request`）。
* **索引领先**：记录被删/被改。删掉 `call-002.json` 之后编号仍然连续（`[1]` 是合法的
  `range(1, 2)`），只有索引还记得那条 —— 这是**防退款**的唯一判据，必须继续判 unknown。
"""
import json
from pathlib import Path

from operator_agent.execute.task_budget import TaskBudgetConfig, snapshot

CONFIG = TaskBudgetConfig(wall_clock_s=30.0, max_llm_calls=4, oracle_total=2)
LIMITS = {"max_calls": 4, "call_seconds": 2.0, "campaign_seconds": 30.0}
IDENTITY = {"endpoint_sha256": "a" * 64, "model": "fixture", "credential_present": True}


def _record(call, status="reserved", digest="b" * 16):
    return {"call": call, "caller": "Designer", "status": status,
            "request_sha256": digest, "reserved_at_utc": "2026-12-06T00:00:00Z"}


def _journal(tmp_path, records, *, attempts=None, reserved_calls=None, aborted=None):
    journal = Path(tmp_path) / "model-journal"
    journal.mkdir(parents=True)
    (journal / "limits.json").write_text(json.dumps(LIMITS))
    (journal / "identity.json").write_text(json.dumps(IDENTITY))
    for record in records:
        (journal / ("call-%03d.json" % record["call"])).write_text(json.dumps(record))
    summary = {"schema": "llm-call-budget-v1", "policy": "production_task",
               "limits": LIMITS, "identity": IDENTITY,
               "attempts": records if attempts is None else attempts,
               "reserved_calls": len(records) if reserved_calls is None else reserved_calls,
               "stop_reason": "wall_clock"}
    if aborted:
        summary["aborted"] = aborted
    (journal / "summary.json").write_text(json.dumps(summary))
    return journal


def _snapshot(tmp_path):
    return snapshot(Path(tmp_path), CONFIG, 0.0, now=1.0)["model_calls"]


def test_a_matching_index_counts_every_record(tmp_path):
    _journal(tmp_path, [_record(1, "answered"), _record(2, "failed")])
    calls = _snapshot(tmp_path)
    assert calls["reserved"] == 2
    assert calls["journal_state"] == "known"
    assert calls["journal_index"] == "equal"


def test_an_index_one_commit_behind_still_counts_the_record(tmp_path):
    """worker 死在 record→summary 之间的那一格：记录是 to be 的，索引仍是上一版。"""
    records = [_record(1, "answered"), _record(2, "failed")]
    _journal(tmp_path, records, attempts=records[:1], reserved_calls=1)
    calls = _snapshot(tmp_path)
    assert calls["reserved"] == 2, "被截断的那一次调用不许被当成没花"
    assert calls["journal_state"] == "known"
    assert calls["journal_index"] == "behind"
    assert calls["failed"] == 1 and calls["in_flight"] == 0


def test_a_deleted_tail_record_is_still_unknown(tmp_path):
    """防退款：删掉 call-002.json 后编号依然连续，只有索引记得它 ⇒ 不许算账。"""
    records = [_record(1, "answered"), _record(2, "answered")]
    _journal(tmp_path, records[:1], attempts=records, reserved_calls=2)
    calls = _snapshot(tmp_path)
    assert calls["reserved"] is None
    assert calls["journal_state"] == "unknown_or_inconsistent"
    assert calls["journal_index"] == "unknown"


def test_a_rewritten_record_inside_the_index_is_unknown(tmp_path):
    """前缀对不上不是「落后」，是账被改过 —— 方向判据不能把它一起放过。"""
    records = [_record(1, "answered"), _record(2, "answered")]
    tampered = [dict(records[0], request_sha256="c" * 16), records[1]]
    _journal(tmp_path, tampered, attempts=records)      # 盘上是改过的记录，索引还是原件
    calls = _snapshot(tmp_path)
    assert calls["reserved"] is None
    assert calls["journal_index"] == "unknown"


def test_a_gap_in_call_numbers_is_unknown(tmp_path):
    records = [_record(1), _record(3)]
    _journal(tmp_path, records)
    assert _snapshot(tmp_path)["reserved"] is None


def test_an_aborted_index_is_unknown_even_when_it_matches(tmp_path):
    """aborted 是 worker 自己声明的「这份账别再当全账本」，与索引是否落后无关。"""
    records = [_record(1, "failed")]
    _journal(tmp_path, records, aborted="journal_failure")
    calls = _snapshot(tmp_path)
    assert calls["reserved"] is None
    assert calls["journal_index"] == "unknown"


def test_a_summary_that_disagrees_with_its_own_count_is_unknown(tmp_path):
    records = [_record(1, "failed")]
    _journal(tmp_path, records, attempts=records, reserved_calls=2)
    assert _snapshot(tmp_path)["reserved"] is None


def test_an_index_still_saying_reserved_counts_the_finished_record(tmp_path):
    """真机实测的那一种：同一笔调用，索引停在 reserved，盘上已写成 failed。

    结局字段落后不是「账被改」——判同一笔只看调用号 + 请求摘要。
    """
    reserved = _record(1, "reserved")
    finished = _record(1, "failed")
    _journal(tmp_path, [finished], attempts=[reserved], reserved_calls=1)
    calls = _snapshot(tmp_path)
    assert calls["reserved"] == 1
    assert calls["journal_index"] == "behind"
    assert calls["failed"] == 1 and calls["in_flight"] == 0


def test_a_replaced_request_under_the_same_call_number_is_unknown(tmp_path):
    """同一调用号但请求摘要变了 = 那笔账被换掉了，不是结局落后。"""
    reserved = _record(1, "reserved")
    replaced = _record(1, "failed", digest="d" * 16)
    _journal(tmp_path, [replaced], attempts=[reserved], reserved_calls=1)
    assert _snapshot(tmp_path)["reserved"] is None
