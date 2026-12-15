"""验收驱动本身要经得起查：它量的是工具面，不是「Agent 交付了东西」。

2026-12-10 第一次跑这份驱动时，两处把「会话跑完了」当成了「工具面走通了」：

* 驱动把解释器路径 `resolve()` 了 —— venv 的软链指向基础解释器，MCP 服务端因此
  起不来，**会话照跑**，Agent 看不到任何算子工具，于是用 shell 把活全干完
  （P23）。证据里必须有「工具真的摆到模型面前」这条前置断言。
* 长工具默认是**分离式**的：调用立刻返回 `invocation_id` 与 `phase=running`。
  只读事件流里那一条「submitted」就下结论，量的���「提交了」不是「做完了」——
  所以证据要顺着 invocation 走到终态。
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'benchmarks' / 'delivery'))

from dsh_training_repro_agent import (EXPORT_TOOL, SELECT_TOOL, VERIFY_TOOL,  # noqa: E402
                                      REQUIRED_OBSERVATIONS, build_chain, completed_call,
                                      dsh_patch, final_result, observations, tool_calls)


def _inserted(patch):
    return next(item for item in patch if 'insert' in item)['insert']


def test_the_session_patch_installs_the_phase_guard():
    patch = dsh_patch('/tmp/python', Path('/tmp/plugin'),
                      base_url='http://127.0.0.1:1/v1', model='some-model')
    tools = next(item for item in _inserted(patch) if item['id'] == 'operator-tools')
    assert tools['config']['hostModelBudget'] == {}, (
        "相位守卫只在 hostModelBudget 存在时装；缺了它，会话能跑通但相位整段没有")


def test_the_session_patch_wires_both_operators_and_the_real_model():
    patch = dsh_patch('/tmp/python', Path('/tmp/plugin'),
                      base_url='http://127.0.0.1:1/v1', model='some-model')
    inserted = {item['id']: item for item in _inserted(patch)}
    assert set(inserted) == {'mcp-operator', 'operator-tools'}
    assert inserted['mcp-operator']['config']['serverName'] == 'operator'
    model = next(item for item in patch if item['id'] == 'agent-default-model')
    assert model['config']['model'] == 'some-model'


def test_the_evidence_demands_the_tools_to_have_been_offered():
    """MCP 服务端没接上时，会话照样跑完 —— 那一轮测的不是工具面。"""
    seen = observations(
        calls=[], selection={}, export={}, verify={},
        labelled=dict(target='a', control='b'), visible={}, held_out={},
        artifacts={}, turns=[{'tools': ['bash', 'read']}],
        stderr_text='mcp-client(operator): initial connection failed')
    assert seen['mcp_server_connected'] is False
    assert seen['operator_tools_offered'] is False
    assert 'mcp_server_connected' in REQUIRED_OBSERVATIONS
    assert 'operator_tools_offered' in REQUIRED_OBSERVATIONS


def test_the_required_set_is_the_acceptance_criteria_not_the_models_behaviour():
    """Agent 走哪条路是它自己的决定；「它有没有踩到某个坑」不进必要条件。"""
    assert 'refusal_was_loud' not in REQUIRED_OBSERVATIONS
    assert 'recovered_after_refusal' not in REQUIRED_OBSERVATIONS
    assert 'visible_verdict_reproduced' in REQUIRED_OBSERVATIONS
    assert 'held_out_verdict_reproduced' in REQUIRED_OBSERVATIONS


def test_the_evidence_follows_a_detached_call_to_its_terminal_result(tmp_path):
    """长工具默认分离式：回包只是「提交了」。终态在 invocation 目录里。"""
    run = tmp_path / 'run'
    directory = run / 'tool-calls' / 'abc123'
    directory.mkdir(parents=True)
    body = {'content': [{'type': 'text',
                         'text': json.dumps({'ok': True, 'verdict': 'reproduced'})}]}
    (directory / 'result.json').write_text(json.dumps(body), encoding='utf-8')
    final = final_result(run, 'abc123')
    assert final == {'ok': True, 'verdict': 'reproduced'}
    calls = tool_calls([
        {'type': 'tool_call', 'tool': VERIFY_TOOL, 'callId': 'c1',
         'input': {'run_dir': str(run)}},
        {'type': 'tool_result', 'callId': 'c1',
         'result': json.dumps({'ok': True, 'phase': 'running', 'invocation_id': 'abc123'})},
    ], {VERIFY_TOOL})
    done = completed_call(calls)
    assert done['invocation_id'] == 'abc123'
    assert done['final']['verdict'] == 'reproduced'


def test_the_tool_names_are_the_three_training_repro_steps():
    assert SELECT_TOOL.endswith('operator_training_repro_select')
    assert EXPORT_TOOL.endswith('operator_training_repro_export')
    assert VERIFY_TOOL.endswith('operator_training_repro_verify')


# ── 验收判定：不同任务的产物拼不成一次通过 ──────────────────────────────────

_UUID = 'GPU-0c16a8be-9d4a-61fc-e703-0c659f2544d4'
_SAMPLES = {'target': 'aaa', 'control': 'bbb'}


def _receipt(case_sha, fix_sha, *, target_digest='aaa', uuid=_UUID):
    return dict(verdict='reproduced', reason_code='ok',
                identity=dict(case_sha256=case_sha,
                              versions=dict(fix=dict(sha256=fix_sha)),
                              inputs_sha256={'target.npz': target_digest,
                                             'control.npz': 'ccc'}),
                runs=[{'env': {'cuda_device': {'uuid': uuid}}}])


def _chain_records(tmp_path):
    """一条**自洽**的链：选样 → 导出 → 复验 → 两次终评。"""
    patch = tmp_path / 'fix.py'
    patch.write_text('def kernel(dY, W):\n    return dY @ W\n', encoding='utf-8')
    fix_sha = hashlib.sha256(patch.read_bytes()).hexdigest()
    package = tmp_path / 'package'
    package.mkdir()
    (package / 'evaluator.json').write_text('{}', encoding='utf-8')
    receipt = tmp_path / 'verification-receipt.json'
    receipt.write_text('{}', encoding='utf-8')
    return dict(
        receipt_path=str(receipt),
        selection=dict(case_id='case-a', target='sample-002.npz', control='sample-000.npz',
                       device='cuda'),
        selection_receipt=dict(case_id='case-a', sample_sha256=_SAMPLES),
        export=dict(case_id='case-a', artifact_dir=str(package), self_check='passed',
                    case_sha256='case-sha'),
        export_receipt=dict(case_sha256='case-sha',
                            snapshot=dict(case_id='case-a', sample_sha256=_SAMPLES),
                            self_check={'runs': [{'env': {'cuda_device': {'uuid': _UUID}}}]}),
        verify=dict(verdict='reproduced', case_id='case-a', artifact_dir=str(package),
                    patch=str(patch), patch_sha256=fix_sha),
        verify_receipt=dict(identity=dict(case_sha256='case-sha',
                                          versions=dict(fix=dict(sha256=fix_sha))),
                            runs=[{'env': {'cuda_device': {'uuid': _UUID}}}]),
        visible_receipt=_receipt('case-sha', fix_sha, target_digest='aaa'),
        held_out_receipt=_receipt('held-out-sha', fix_sha, target_digest='zzz'),
        held_out_case_sha='held-out-sha',
    )


def _observations(records, **overrides):
    """按一份链记录算出观察项。overrides 用来做「别的任务/别的会话」的伪造。"""
    chain = build_chain(**{key: value for key, value in records.items()
                           if key not in ('receipt_path',)})
    defaults = dict(
        calls=[], selection=records['selection'], export=records['export'],
        verify=records['verify'], labelled=dict(target='sample-002.npz',
                                                 control='sample-000.npz'),
        visible=dict(receipt=records['visible_receipt']),
        held_out=dict(receipt=records['held_out_receipt']),
        artifacts=dict(patch=records['verify']['patch'],
                       artifact_dir=records['export']['artifact_dir'],
                       receipt=records['receipt_path']),
        turns=[{'tools': ['mcp__operator__operator_training_repro_select']}],
        stderr_text='', chain=chain,
        session=dict(exit_code=0, final_event=True),
        final=dict(accepted=True, reason='training_repro_verified'),
        blind=dict(blind=True),
        selection_receipt=records['selection_receipt'],
        export_receipt=records['export_receipt'],
        verify_receipt=records['verify_receipt'])
    defaults.update(overrides)
    seen = observations(**defaults)
    return seen, chain


def test_a_self_consistent_chain_passes_the_acceptance(tmp_path):
    seen, chain = _observations(_chain_records(tmp_path))
    assert chain['ok'] is True, chain['breaks']
    assert all(seen[name] for name in REQUIRED_OBSERVATIONS), \
        {name: seen[name] for name in REQUIRED_OBSERVATIONS if not seen[name]}


def test_products_from_different_tasks_cannot_be_glued_into_a_pass(tmp_path):
    """评审给的那条攻击：不同 case_id、不同回归包路径、缺会话完成证据。

    三样都摆上，15 项判据照样全过 —— 那就说明判据量的是「每一步各自成功」，
    不是「这是一条链」。这里要让它露出来。
    """
    records = _chain_records(tmp_path)
    records['selection']['case_id'] = 'case-b'
    records['export']['case_id'] = 'case-b'
    records['export']['artifact_dir'] = '/other-pkg'
    records['verify']['artifact_dir'] = '/other-pkg'
    seen, chain = _observations(records, session=dict(exit_code=0, final_event=False))
    assert chain['ok'] is False
    assert seen['chain_consistent'] is False
    assert seen['session_completed'] is False
    assert [name for name in REQUIRED_OBSERVATIONS if not seen[name]]


def test_the_chain_catches_a_mixed_final_evaluation(tmp_path):
    """终评判的**不是**提交的那份候选 → 拼接不算数。"""
    records = _chain_records(tmp_path)
    records['held_out_receipt'] = _receipt('held-out-sha', 'another-fix', target_digest='zzz')
    seen, chain = _observations(records)
    assert chain['ok'] is False
    assert any('留出终评判的源码' in break_ for break_ in chain['breaks'])
    assert seen['chain_consistent'] is False


def test_the_acceptance_demands_a_blind_held_out(tmp_path):
    """留出明文还留在盘上（或者密钥落了盘）→ 不算盲测。"""
    seen, _ = _observations(_chain_records(tmp_path), blind=dict(blind=False))
    assert seen['held_out_blind'] is False
    assert 'held_out_blind' in REQUIRED_OBSERVATIONS


def test_the_acceptance_demands_the_final_delivery(tmp_path):
    """终评没过 → 交付被拒，验收不成立。"""
    seen, _ = _observations(_chain_records(tmp_path),
                            final=dict(accepted=False, reason='training_repro_rejected'))
    assert seen['final_delivered'] is False
    assert 'final_delivered' in REQUIRED_OBSERVATIONS


def test_the_acceptance_demands_one_physical_card(tmp_path):
    """导出、复验、两次终评必须落在**同一张**物理卡上。"""
    records = _chain_records(tmp_path)
    records['held_out_receipt'] = _receipt('held-out-sha', records['verify']['patch_sha256'],
                                           target_digest='zzz', uuid='GPU-somewhere-else')
    seen, _ = _observations(records)
    assert seen['single_physical_gpu'] is False
    assert 'single_physical_gpu' in REQUIRED_OBSERVATIONS


def test_a_refused_call_is_recognised_even_when_the_error_is_not_json(tmp_path):
    """DSH 把工具的**错误回包**记成「Error: {json}」—— 那不是合法 JSON。

    直接 parse 会把整个回包丢掉，错误码整个不见了，「模型被拒过」这件事就查不到。
    """
    calls = tool_calls([
        {'type': 'tool_call', 'tool': VERIFY_TOOL, 'callId': 'c1',
         'input': {'run_dir': '/tmp/run'}},
        {'type': 'tool_result', 'callId': 'c1',
         'result': 'Error: {\n  "detail": "Repro backend must be local or ssh.",\n'
                   '  "error": "invalid_repro_arguments",\n  "ok": false\n}'},
    ], {VERIFY_TOOL})
    assert calls[0]['result']['error'] == 'invalid_repro_arguments'
    seen, _ = _observations(_chain_records(tmp_path), calls=calls)
    assert seen['refusal_was_loud'] is True


def test_a_failing_candidate_is_not_a_refusal(tmp_path):
    """候选没过也是 `ok=false` —— 把它算成「被拒」会把证据读反。"""
    calls = tool_calls([
        {'type': 'tool_call', 'tool': VERIFY_TOOL, 'callId': 'c1',
         'input': {'run_dir': '/tmp/run'}},
        {'type': 'tool_result', 'callId': 'c1',
         'result': json.dumps({'ok': False, 'verdict': 'patch_fails',
                               'reason_code': 'fix_failing'})},
    ], {VERIFY_TOOL})
    seen, _ = _observations(_chain_records(tmp_path), calls=calls)
    assert seen['refusal_was_loud'] is False
