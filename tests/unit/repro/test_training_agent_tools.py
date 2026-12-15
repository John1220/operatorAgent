"""Agent 自主走完训练复现链：选样 → 导出 → 按证据迭代复验 → 交付。

这一组用例守的是三件事：

1. **判据只有一份**：进程内选样与下发到目标卡的那份跑的是同一段代码、同一把尺子、
   同一个参考（`shipped/repro_select.py`）。两份实现漂一次，就会出现「选样说触发、
   导出说不触发」。
2. **复验与独立终评同一把尺子**：Agent 在迭代里看到的结论，终评不会给相反的答案。
3. **留出答案够不着 Agent**：额外输入在盘上只有密文，密钥只在评测侧；解开后判的是
   Agent 真正交上来的那份修复版。
"""
import hashlib
import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from operator_agent.app.tool_calls import (TRAINING_REPRO_SELECT_TOOL, TRAINING_REPRO_TOOL,
                                           TRAINING_REPRO_VERIFY_TOOL)
from operator_agent.app import training_repro_tools
from operator_agent.core import task_journal
from operator_agent.repro import binding, capture, evaluator, finalize, held_out, training

_DEFECT = '''def kernel(dY, W):
    result = dY @ W
    if dY.shape[0] % 4:
        result[-1] = 0
    return result
'''
_FIX = '''def kernel(dY, W):
    return dY @ W
'''
_BROKEN = '''def kernel(dY, W):
    result = dY @ W
    result[-1] = result[-1] * 2
    return result
'''


def _run(module, *args, stdin=None):
    return subprocess.run([sys.executable, '-m', module, *map(str, args)], input=stdin,
                          capture_output=True, text=True, timeout=180)


def _mcp(name, **arguments):
    request = dict(jsonrpc='2.0', id=1, method='tools/call',
                   params=dict(name=name, arguments=arguments))
    closed = _run('operator_agent.app.mcp_server', stdin=json.dumps(request) + '\n')
    assert closed.returncode == 0, closed.stderr[-3000:]
    return json.loads(json.loads(closed.stdout)['result']['content'][0]['text'])


def _receipt(verdict, sha256, reason_code='ok'):
    """一份终评回执的最小形状：结论 + **被判源码**的摘要。"""
    return dict(verdict=verdict, reason_code=reason_code,
                identity=dict(versions=dict(fix=dict(sha256=sha256))))


def _capture_dir(directory, *, batches=(5, 4, 6, 4), case_id='agent-dx'):
    """一份采集目录：`capture.json` 与若干 `sample-*.npz`。

    缺陷版在 batch 行数不是 4 的倍数时清零 dX 的最后一行 —— 触发条件已知，
    对照（4 的倍数）必然通过。
    """
    directory.mkdir(parents=True, exist_ok=True)
    weight = (np.arange(1, 13).reshape(4, 3) / 4).astype('float32')
    entries = []
    for index, rows in enumerate(batches):
        dY = (np.arange(1, 1 + rows * 4).reshape(rows, 4) / 8).astype('float32')
        buffer = io.BytesIO()
        np.savez(buffer, dY=dY, W=weight)
        raw = buffer.getvalue()
        (directory / f'sample-{index:03d}.npz').write_bytes(raw)
        entries.append(dict(path=f'sample-{index:03d}.npz',
                            sha256=hashlib.sha256(raw).hexdigest(),
                            shape=dict(dY=[rows, 4], W=[4, 3]), dtype='fp32',
                            captured_dtypes=dict(dY='float32', W='float32'),
                            step=100 + index, rank=0, batch_size=rows))
    capture_body = dict(schema=capture.CAPTURE_SCHEMA, case_id=case_id, origin='captured',
                        call_site='model.layers.1.backward', stage='backward',
                        model='demo-net', layer='layers.1', rank=0, samples=entries)
    (directory / 'capture.json').write_text(
        json.dumps(capture_body, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return directory


@pytest.fixture
def materials(tmp_path):
    source = _capture_dir(tmp_path / 'capture')
    (tmp_path / 'defect.py').write_text(_DEFECT, encoding='utf-8')
    (tmp_path / 'fixed.py').write_text(_FIX, encoding='utf-8')
    return tmp_path


# ── 选样 ─────────────────────────────────────────────────────────────────────

def test_selection_picks_the_triggering_sample_and_a_passing_control(materials):
    """选样不能猜：触发样本必须真的超出容差，对照必须真的通过。"""
    selected = _mcp(TRAINING_REPRO_SELECT_TOOL, run_dir=str(materials / 'select'),
                    capture_dir=str(materials / 'capture'),
                    defect_file=str(materials / 'defect.py'), device='cpu')
    assert selected['ok'], selected
    assert selected['triggered'] == ['sample-000.npz', 'sample-002.npz']
    assert selected['matched'] == ['sample-001.npz', 'sample-003.npz']
    assert selected['target'] == 'sample-000.npz'
    assert selected['control'] == 'sample-001.npz'
    run = Path(selected['run_dir'])
    # 快照与它引用的样本必须同住：快照里的路径是相对快照目录的。
    snapshot = json.loads((run / 'snapshot.json').read_text())
    assert snapshot['target'] == 'sample-000.npz'
    assert (run / 'sample-000.npz').is_file()
    receipt = json.loads((run / 'selection.json').read_text())
    assert receipt['target'] == 'sample-000.npz'
    assert set(receipt['sample_sha256']) == {'target', 'control'}


def test_selection_refuses_a_directory_that_is_not_a_capture(materials):
    empty = materials / 'empty'
    empty.mkdir()
    refused = _mcp(TRAINING_REPRO_SELECT_TOOL, run_dir=str(materials / 'refused'),
                   capture_dir=str(empty), defect_file=str(materials / 'defect.py'), device='cpu')
    assert refused['error'] == 'training_repro_input_invalid', refused
    assert 'capture.json' in refused['detail']


def test_the_shipped_selection_runs_the_same_ruler(materials):
    """下发到目标卡的那份，与进程内跑的是**同一段判据**。

    两份实现各写一遍就会漂：漂了就会出现「选样说触发、导出说不触发」。
    """
    scratch = materials / 'shipped'
    scratch.mkdir()
    (scratch / 'defect.py').write_text(_DEFECT, encoding='utf-8')
    for name in ('capture.json', 'sample-000.npz', 'sample-001.npz',
                 'sample-002.npz', 'sample-003.npz'):
        (scratch / name).write_bytes((materials / 'capture' / name).read_bytes())
    for name, source in (('repro_select.py', binding.SELECT_SOURCE),
                         ('repro_tolerance.py', binding.SOURCES['repro_tolerance.py']),
                         ('reference.py', binding.REFERENCE_SOURCE)):
        (scratch / name).write_bytes(Path(source).read_bytes())
    shipped = subprocess.run(
        [sys.executable, str(scratch / 'repro_select.py'), '--dir', str(scratch),
         '--out', 'selection.json', '--device', 'cpu'],
        capture_output=True, text=True, timeout=120)
    assert shipped.returncode == 0, shipped.stderr[-2000:]
    facts = json.loads((scratch / 'selection.json').read_text())
    _, local, _ = capture.select_facts(materials / 'capture', materials / 'defect.py',
                                       device='cpu')
    assert facts['triggered'] == local['triggered']
    assert facts['matched'] == local['matched']
    assert facts['target'] == local['target']
    assert facts['digests'] == local['digests']


# ── 导出与复验 ───────────────────────────────────────────────────────────────

def _export(materials, run):
    selected = _mcp(TRAINING_REPRO_SELECT_TOOL, run_dir=str(materials / 'select'),
                    capture_dir=str(materials / 'capture'),
                    defect_file=str(materials / 'defect.py'), device='cpu')
    assert selected['ok'], selected
    exported = _mcp(TRAINING_REPRO_TOOL, run_dir=str(run),
                    snapshot=str(Path(selected['run_dir']) / 'snapshot.json'),
                    defect_file=str(materials / 'defect.py'), device='cpu')
    assert exported['ok'], exported
    return selected, exported


def test_the_agent_can_export_and_then_verify_a_candidate(materials):
    """一条链走完：导出 → 复验。补丁与回执落在任务目录里，能取回。"""
    _, exported = _export(materials, materials / 'export')
    verified = _mcp(TRAINING_REPRO_VERIFY_TOOL, run_dir=str(materials / 'export'),
                    code=_FIX)
    assert verified['ok'], verified
    assert verified['verdict'] == 'reproduced'
    assert verified['reason_code'] == 'ok'
    patch = Path(verified['patch'])
    receipt = Path(verified['receipt'])
    assert patch.is_file() and receipt.is_file()
    assert patch.read_text() == _FIX
    assert hashlib.sha256(patch.read_bytes()).hexdigest() == verified['patch_sha256']
    body = json.loads(receipt.read_text())
    assert body['verdict'] == 'reproduced'
    assert body['identity']['versions']['fix']['sha256'] == verified['patch_sha256']


def test_a_failing_candidate_reports_the_numbers_and_keeps_the_task_open(materials):
    """按证据迭代的前提：复验要回传**数值**证据，账也要留着让 Agent 再试。"""
    _export(materials, materials / 'export')
    failed = _mcp(TRAINING_REPRO_VERIFY_TOOL, run_dir=str(materials / 'export'),
                  code=_BROKEN)
    assert not failed['ok'], failed
    assert failed['verdict'] == 'patch_fails'
    assert failed['reason_code'] == 'fix_failing'
    target = failed['comparison']['test_repro.py::LinearDxRepro::test_target']
    assert target['n_bad'] > 0 and target['max_abs'] > 0
    journal = task_journal.fold(task_journal.read_events(materials / 'export'))
    assert journal['task']['phase'] == 'active', journal['task']


def test_a_passing_verification_records_a_candidate_and_keeps_the_task_open(materials):
    """可见复验通过**不是**任务结束。

    它只说明「有一份候选过了 Agent 手里那份回归包」。真正的判据是预留的额外输入 ——
    那组材料 Agent 读不到，所以它判不了自己的修复是不是真的成立。于是这里只记
    「候选已提交」，**账不封**：封账由独立终评决定。
    """
    _, exported = _export(materials, materials / 'export')
    journal = task_journal.fold(task_journal.read_events(materials / 'export'))
    assert journal['task']['phase'] == 'active'
    assert journal['jobs'][exported['invocation_id']]['operation'] == 'training_repro'
    verified = _mcp(TRAINING_REPRO_VERIFY_TOOL, run_dir=str(materials / 'export'), code=_FIX)
    assert verified['ok'], verified
    journal = task_journal.fold(task_journal.read_events(materials / 'export'))
    assert journal['task']['phase'] == 'active', journal['task']
    candidate = finalize.candidate_of(materials / 'export')
    assert candidate['sha256'] == verified['patch_sha256']
    assert candidate['verdict'] == 'reproduced'


def test_the_independent_final_evaluation_closes_the_task(materials):
    """终评通过 → 账封上、最终交付写进回执。"""
    _, exported = _export(materials, materials / 'export')
    verified = _mcp(TRAINING_REPRO_VERIFY_TOOL, run_dir=str(materials / 'export'), code=_FIX)
    assert verified['ok'], verified
    digest = verified['patch_sha256']
    receipt = finalize.finalize(
        materials / 'export',
        visible=_receipt('reproduced', digest), held_out=_receipt('reproduced', digest),
        artifacts=dict(patch=verified['patch'], package=verified['artifact_dir']))
    assert receipt['accepted'] is True
    assert receipt['reason'] == finalize.VERIFIED
    journal = task_journal.fold(task_journal.read_events(materials / 'export'))
    assert journal['task']['phase'] == 'closed'
    assert journal['task']['outcome'] == 'completed'
    assert journal['task']['reason'] == finalize.VERIFIED
    assert (materials / 'export' / 'final-receipt.json').is_file()


def test_a_failed_final_evaluation_rejects_the_delivery(materials):
    """额外输入判不过 → **不封成完成**：交付被拒，账记 failed。"""
    _export(materials, materials / 'export')
    verified = _mcp(TRAINING_REPRO_VERIFY_TOOL, run_dir=str(materials / 'export'), code=_FIX)
    digest = verified['patch_sha256']
    receipt = finalize.finalize(
        materials / 'export',
        visible=_receipt('reproduced', digest),
        held_out=_receipt('patch_fails', digest, reason_code='fix_failing'))
    assert receipt['accepted'] is False
    assert receipt['reason'] == finalize.REJECTED
    journal = task_journal.fold(task_journal.read_events(materials / 'export'))
    assert journal['task']['phase'] == 'closed'
    assert journal['task']['outcome'] == 'failed'


def test_the_final_evaluation_refuses_a_candidate_it_did_not_judge(materials):
    """终评判的**不是**账本里提交的那份候选 → 拼接不算数。"""
    _export(materials, materials / 'export')
    verified = _mcp(TRAINING_REPRO_VERIFY_TOOL, run_dir=str(materials / 'export'), code=_FIX)
    receipt = finalize.finalize(
        materials / 'export',
        visible=_receipt('reproduced', verified['patch_sha256']),
        held_out=_receipt('reproduced', '0' * 64))
    assert receipt['accepted'] is False
    assert any('不是同一份' in reason for reason in receipt['reasons'])


def test_the_final_evaluation_needs_a_candidate(materials):
    """没有候选就没有可交付的东西 —— 封不了账。"""
    _export(materials, materials / 'export')
    with pytest.raises(finalize.FinalizeError):
        finalize.finalize(materials / 'export', visible=_receipt('reproduced', '0' * 64),
                          held_out=_receipt('reproduced', '0' * 64))


def test_verification_refuses_a_task_without_an_exported_package(materials):
    empty = materials / 'empty-task'
    empty.mkdir()
    refused = _mcp(TRAINING_REPRO_VERIFY_TOOL, run_dir=str(empty), code=_FIX)
    assert refused['error'] in ('training_repro_run_missing', 'training_repro_export_missing'), refused


# ── 任务额度 ─────────────────────────────────────────────────────────────────

def test_the_task_budget_is_frozen_at_the_start_and_shared_by_the_steps(materials):
    """额度是**这次任务**的，不是**这次调用**的。

    选样开局就把它冻结下来；导出继承同一份（快照就住在选样任务目录里），复验接着用。
    每一步重新拿一份完整超时，等于没有上限。
    """
    selected = _mcp(TRAINING_REPRO_SELECT_TOOL, run_dir=str(materials / 'select'),
                    capture_dir=str(materials / 'capture'),
                    defect_file=str(materials / 'defect.py'), device='cpu',
                    task_timeout=600, max_candidates=2)
    assert selected['ok'], selected
    opened = training_repro_tools.read_budget(materials / 'select')
    assert opened['total_s'] == 600
    assert opened['max_candidates'] == 2
    exported = _mcp(TRAINING_REPRO_TOOL, run_dir=str(materials / 'export'),
                    snapshot=str(Path(selected['run_dir']) / 'snapshot.json'),
                    defect_file=str(materials / 'defect.py'), device='cpu')
    assert exported['ok'], exported
    inherited = training_repro_tools.read_budget(materials / 'export')
    assert inherited['opened_at'] == opened['opened_at']
    assert inherited['total_s'] == opened['total_s']
    assert inherited['max_candidates'] == opened['max_candidates']


def test_a_failed_candidate_costs_the_same_budget(materials):
    """失败的候选也要花额度 —— 改到蒙对为止不是免费的。"""
    _export(materials, materials / 'export')
    before = training_repro_tools.allowance(materials / 'export')
    failed = _mcp(TRAINING_REPRO_VERIFY_TOOL, run_dir=str(materials / 'export'), code=_BROKEN)
    assert not failed['ok'], failed
    after = training_repro_tools.allowance(materials / 'export')
    assert after < before
    assert training_repro_tools.read_budget(materials / 'export')['opened_at'] == \
        training_repro_tools.read_budget(materials / 'export')['opened_at']


def test_the_candidate_budget_runs_out(materials):
    """候选数有上限：额度用尽就拒，而且理由要说清是**额度**不是做错了。"""
    selected = _mcp(TRAINING_REPRO_SELECT_TOOL, run_dir=str(materials / 'select'),
                    capture_dir=str(materials / 'capture'),
                    defect_file=str(materials / 'defect.py'), device='cpu',
                    max_candidates=1)
    assert selected['ok'], selected
    exported = _mcp(TRAINING_REPRO_TOOL, run_dir=str(materials / 'export'),
                    snapshot=str(Path(selected['run_dir']) / 'snapshot.json'),
                    defect_file=str(materials / 'defect.py'), device='cpu')
    assert exported['ok'], exported
    first = _mcp(TRAINING_REPRO_VERIFY_TOOL, run_dir=str(materials / 'export'), code=_BROKEN)
    assert 'ok' in first
    second = _mcp(TRAINING_REPRO_VERIFY_TOOL, run_dir=str(materials / 'export'), code=_FIX)
    assert second['error'] == 'training_repro_budget_exhausted', second


# ── 留出答案 ─────────────────────────────────────────────────────────────────

def test_the_sealed_extra_input_is_judged_with_the_same_evaluator(materials):
    """额外输入在盘上只有密文；解开后判的是 Agent 真正交上来的那份修复版。"""
    _export(materials, materials / 'export')
    patch = materials / 'patch.py'
    patch.write_text(_FIX, encoding='utf-8')
    held_out_dir = _capture_dir(materials / 'held-out-capture', batches=(7, 4), case_id='held-out-dx')
    (materials / 'held-out-defect.py').write_text(_DEFECT, encoding='utf-8')
    selected = capture.select_samples(held_out_dir, materials / 'held-out-defect.py')
    frozen = materials / 'held-out-case'
    training.freeze_case(held_out_dir / 'snapshot.json', materials / 'held-out-defect.py',
                         frozen, device='cpu')
    key = 'held-out-key-for-this-test'
    sealed = materials / 'sealed'
    manifest = held_out.seal(frozen, sealed, key)
    names = {item['name'] for item in manifest['files']}
    assert 'evaluator.json' in names
    # 盘上只有密文：解不开就没有明文。
    assert not (sealed / 'evaluator.json').exists()
    assert held_out.probe(materials / 'export', sealed)['without_key']['unseal_ok'] is False

    output = materials / 'held-out-evaluation.json'
    replay = _run('operator_agent.repro.evaluate', '--case', materials / 'export',
                  '--held-out-root', sealed, '--key-file', _key_file(materials, key),
                  '--fix', patch, '--output', output, '--quiet')
    assert replay.returncode == 0, replay.stderr + replay.stdout
    receipt = json.loads(output.read_text())
    assert receipt['verdict'] == 'reproduced', receipt
    # 判的是留出材料里的**额外输入**，不是 Agent 看过的那一对。
    visible = json.loads(next(
        Path(materials / 'export' / 'tool-calls').glob('*/training-repro-export/snapshot.json')
    ).read_text())
    assert receipt['identity']['inputs_sha256']['target.npz'] != visible['inputs']['target']['sha256']


def _key_file(directory, key):
    path = directory / 'held-out.key'
    path.write_text(key, encoding='utf-8')
    return path


def test_the_evaluator_refuses_a_case_digest_that_does_not_match(materials):
    """调用方断言的 case 身份与实际字节对不上时，照样拒绝。

    留出案例没有导出回执，它的身份由**调用方断言**给出（那份断言来自密封清单）。
    断言错了就得当场拒 —— 否则一份被换过的材料也能冒充留出答案。
    """
    selected = capture.select_samples(materials / 'capture', materials / 'defect.py')
    frozen = materials / 'frozen'
    training.freeze_case(materials / 'capture' / 'snapshot.json', materials / 'defect.py',
                         frozen, device='cpu')
    assert not (frozen / evaluator.TRAINING_EXPORT_RECEIPT).exists()
    with pytest.raises(evaluator.CaseError):
        evaluator.evaluate(frozen, case_dir=frozen, fix_path=materials / 'fixed.py',
                           expected_case_sha256='0' * 64)
    # 断言对了就放行。
    digest = hashlib.sha256((frozen / 'evaluator.json').read_bytes()).hexdigest()
    receipt = evaluator.evaluate(frozen, case_dir=frozen, fix_path=materials / 'fixed.py',
                                 expected_case_sha256=digest)
    assert receipt['verdict'] == 'reproduced', receipt
    assert selected['target'] == 'sample-000.npz'


def test_the_held_out_is_blind_only_when_nothing_is_left_on_disk(materials):
    """盲测不是「密文 + 密钥在别处」：明文还留在盘上，就不算盲。

    按**内容摘要**找留下的明文，不按路径 —— 采集原件里那几份样本与冻结案例里的
    `target.npz` 是同一批字节，路径不同、内容相同。
    """
    import shutil

    # 批次刻意与可见那批**不重合**：合成的采集器对同样的行数会生成同样的张量，
    # 重合的话「按内容摘要找残留」会把可见样本当成留出明文 —— 那是采集器的性质，
    # 不是泄漏。
    held_out_dir = _capture_dir(materials / 'held-out-capture', batches=(7, 8),
                                case_id='held-out-dx')
    (materials / 'held-out-defect.py').write_text(_DEFECT, encoding='utf-8')
    capture.select_samples(held_out_dir, materials / 'held-out-defect.py')
    frozen = materials / 'held-out-case'
    training.freeze_case(held_out_dir / 'snapshot.json', materials / 'held-out-defect.py',
                         frozen, device='cpu')
    key = 'held-out-key-for-this-test'
    sealed = materials / 'sealed'
    held_out.seal(frozen, sealed, key)

    # 冻结案例还在盘上 → 不盲。
    report = held_out.blindness(materials / 'capture', sealed, consumed=[], key=key,
                                roots=[materials])
    assert report['blind'] is False
    assert report['plaintext_left']

    # 案例消费掉了，但**采集原件**还在 —— 样本字节与 `target.npz` 相同，仍然不盲。
    shutil.rmtree(frozen)
    report = held_out.blindness(materials / 'capture', sealed,
                                consumed=[dict(path=str(frozen), removed=True, files=9)],
                                key=key, roots=[materials])
    assert report['blind'] is False
    assert any('held-out-capture' in path for path in report['plaintext_left'])

    # 原件也消费掉 → 盲。
    shutil.rmtree(held_out_dir)
    report = held_out.blindness(materials / 'capture', sealed,
                                consumed=[dict(path=str(frozen), removed=True, files=9),
                                          dict(path=str(held_out_dir), removed=True, files=6)],
                                key=key, roots=[materials])
    assert report['blind'] is True, report
    assert report['key_on_disk'] is False
    assert report['without_key']['unseal_ok'] is False

    # 密钥落了盘 → 立刻不盲。
    (materials / 'leaked.key').write_text(key, encoding='utf-8')
    report = held_out.blindness(materials / 'capture', sealed,
                                consumed=[dict(path=str(frozen), removed=True, files=9),
                                          dict(path=str(held_out_dir), removed=True, files=6)],
                                key=key, roots=[materials])
    assert report['blind'] is False
    assert report['key_on_disk'] is True
