"""The DSH real-session driver must carry the phase guard, not just the tools.

2026-12-10 的真会话取证丢过一次相位证据：驱动给 `operator-tools` 的 patch 配置里没有
`hostModelBudget`，而插件的相位守卫**只有这一项存在时才装**。缺了它，DSH 会话照样
跑得通、工具照样可用 —— 但未绑定任务时 `operator_context` 不被拦、活跃算子任务里换
新目录也不被拦。于是「守卫没生效」和「规则不适用」在证据里长得一模一样。

同一轮复核还指出三处：**证据只记录不断言**（回包缺失被记成「放行」）、**材料拷贝
硬编码文件名**（采集格式的快照导不进去）、**独立复验不继承导出实际选中的卡**
（省略 `--gpu` 时复验会落到远端 0 号卡）。这三条各有单测钉住。
"""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'benchmarks' / 'delivery'))

from dsh_training_repro import copy_materials, dsh_patch, observations  # noqa: E402


def _inserted(patch):
    return next(item for item in patch if 'insert' in item)['insert']


def test_the_session_patch_installs_the_phase_guard():
    patch = dsh_patch('/tmp/python', Path('/tmp/plugin'), fixture_base_url='http://127.0.0.1:1/v1')
    tools = next(item for item in _inserted(patch) if item['id'] == 'operator-tools')
    assert tools['config']['hostModelBudget'] == {}, (
        "相位守卫只在 hostModelBudget 存在时装（integrations/dsh-operator/index.mjs）；"
        "缺了它，会话能跑通但相位整段没有")


def test_the_session_patch_wires_the_both_operators():
    patch = dsh_patch('/tmp/python', Path('/tmp/plugin'), fixture_base_url='http://127.0.0.1:1/v1')
    inserted = {item['id']: item for item in _inserted(patch)}
    assert set(inserted) == {'mcp-operator', 'operator-tools'}
    assert inserted['mcp-operator']['config']['serverName'] == 'operator'
    assert inserted['operator-tools']['name'].endswith('index.mjs')


# ---------------------------------------------------------------- 材料拷贝

def _write_case(directory, *, target='sample-002.npz', control='sample-001.npz'):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'snapshot.json').write_text(json.dumps({
        'schema': 'training-repro-snapshot-v1', 'case_id': 'case', 'origin': 'captured',
        'call_site': 'model.layers.1.down_proj.backward', 'step': 1002, 'rank': 0,
        'target': target, 'control': control}), encoding='utf-8')
    for name in (target, control):
        (directory / name).write_bytes(b'\x93NUMPY payload for ' + name.encode())
    return directory


def test_materials_follow_the_snapshot_actual_sample_names(tmp_path):
    """采集器产出的快照引用 `sample-*.npz` —— 硬编码 `target.npz`/`control.npz` 会拷不到。"""
    source = _write_case(tmp_path / 'case')
    materials = tmp_path / 'materials'
    snapshot = copy_materials(source / 'snapshot.json', materials)
    assert snapshot.name == 'snapshot.json'
    # 拷的是快照**实际引用**的名字，不是 target.npz/control.npz。
    assert sorted(path.name for path in materials.iterdir()) == [
        'sample-001.npz', 'sample-002.npz', 'snapshot.json']
    declared = json.loads((materials / 'snapshot.json').read_text(encoding='utf-8'))
    for role in ('target', 'control'):
        assert (materials / declared[role]).is_file()


def test_materials_refuse_a_snapshot_without_its_samples(tmp_path):
    source = _write_case(tmp_path / 'case')
    (source / 'sample-002.npz').unlink()
    with pytest.raises(ValueError, match='target sample is missing'):
        copy_materials(source / 'snapshot.json', tmp_path / 'materials')


def test_materials_refuse_a_snapshot_naming_no_sample(tmp_path):
    source = _write_case(tmp_path / 'case')
    broken = json.loads((source / 'snapshot.json').read_text(encoding='utf-8'))
    broken.pop('control')
    (source / 'snapshot.json').write_text(json.dumps(broken), encoding='utf-8')
    with pytest.raises(ValueError, match='does not name a control sample'):
        copy_materials(source / 'snapshot.json', tmp_path / 'materials')


# ------------------------------------------------------------ 证据的判定

def _calls(**overrides):
    """一场"一切正常"的会话回包。"""
    guard = {'raw': 'Error: Prepare or explicitly resume the original host task '
                    'before using its development tools.'}
    python_side = {'raw': 'Error: {"detail": "Choose a new run_dir for this snapshot export.", '
                          '"error": "training_repro_run_exists", "ok": false}'}
    python_side_other = {'raw': 'Error: {"detail": "Select a completed verification_round.", '
                                '"error": "verification_required", "ok": false}'}
    calls = [guard, {'ok': True, 'self_check': 'passed'}, python_side, {'ok': True},
             {'ok': True}, python_side_other, python_side,
             {'raw': 'Error: 请保留当前任务目录；开始独立的新任务需用户直接输入 /op new。'}]
    for index, value in overrides.get('calls', {}).items():
        calls[index] = value
    return calls


def _observations(calls, **overrides):
    arguments = dict(expected=8, export={'self_check': 'passed'},
                     receipt={'verdict': 'reproduced'},
                     pinned='GPU-uuid', replay_card='GPU-uuid')
    arguments.update(overrides)
    return observations(calls, **arguments)


def test_a_complete_session_satisfies_every_observation():
    assert all(_observations(_calls()).values())


def test_a_missing_probe_is_not_recorded_as_allowed():
    """回包缺失时不能把它记成「放行」—— 那是这份证据自证不了自己的地方。"""
    empty = _observations(_calls(calls={5: {}}))
    assert empty['probes_present'] is False
    assert empty['bound_reaches_python'] is False


def test_a_short_session_fails_the_probe_check():
    result = _observations(_calls()[:6])
    assert result['probes_present'] is False
    assert result['new_dir_blocked_by_guard'] is False


def test_the_bound_session_must_reach_python_not_the_guard():
    """绑定后守卫放行、轮到 Python 判 —— 判定来源必须是 python，不能是 guard。"""
    guarded = _observations(_calls(calls={5: {'raw': 'Error: Prepare or explicitly resume …'}}))
    assert guarded['bound_reaches_python'] is False


def test_switching_directory_must_be_blocked_by_the_guard():
    python_side = _observations(_calls(calls={7: {'raw': 'Error: {"error": "training_repro_run_exists", '
                                                            '"ok": false}'}}))
    assert python_side['new_dir_blocked_by_guard'] is False


def test_the_replay_must_run_on_the_card_the_export_used():
    assert _observations(_calls(), replay_card='other-uuid')['same_card'] is False
    assert _observations(_calls(), pinned=None, replay_card=None)['same_card'] is True
