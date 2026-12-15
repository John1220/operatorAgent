"""远端执行入口：**送到哪张卡上测**，是这条入口自己的责任。

2026-12-07 之前的缺口是「框架验收只能在有卡的机器上跑」；补上 `backend=ssh` 之后，
新的缺口立刻出现：输入清单里写的是 `device: cuda`（逻辑 0 号），共享卡上不显式指定
就落到**物理 0 号**——那通常是别人的训练任务。这个文件钉住三件事：

1. 给了卡号，测量命令里就有 `CUDA_VISIBLE_DEVICES=`；
2. 不给，就不许凭空加一个（不猜）；
3. 远端回执与本地证据对不上时，由 `framework_accept` 拒判（那半边在
   `test_framework_measurement_fixes.py` 里，这里只测命令口径）。
"""
import json
from pathlib import Path

import pytest

from operator_agent.framework import remote


class _Done:
    def __init__(self, returncode=0, stdout=b'', stderr=b''):
        self.returncode, self.stdout, self.stderr = returncode, stdout, stderr


def _evidence(tmp_path):
    """`run_remote` 只碰这几个路径：证据目录、契约、输入清单。"""
    run = tmp_path / 'run'
    (run / 'verify-1').mkdir(parents=True)
    (run / 'verify-1' / 'candidate.py').write_text('x = 1\n', encoding='utf-8')
    (run / 'contract.json').write_text(json.dumps({'hash': 'a' * 64}), encoding='utf-8')
    inputs = tmp_path / 'inputs.json'
    inputs.write_text(json.dumps({'batches': []}), encoding='utf-8')
    return run, inputs


def _capture(monkeypatch, tmp_path):
    """把所有 ssh 调用换成记录器：第 4 次（跑测量）那条命令就是被测的东西。"""
    run, inputs = _evidence(tmp_path)
    calls = []

    def fake_run(argv, *, stdin=None, timeout=600):
        calls.append(argv)
        if len(calls) == 4:                      # ③ 跑测量
            return _Done(0, stdout=b'', stderr=b'')
        if len(calls) == 5:                      # ④ 取回执
            return _Done(0, stdout=json.dumps({'decision': {'decision': 'keep_reference'}}
                                              ).encode('utf-8'))
        return _Done(0)

    monkeypatch.setattr(remote, '_run', fake_run)
    return run, inputs, calls


def test_the_remote_command_pins_the_declared_card(tmp_path, monkeypatch):
    run, inputs, calls = _capture(monkeypatch, tmp_path)
    receipt = remote.run_remote(host='example-host', run_dir=run, verification_round=1,
                                inputs=inputs, adapter='pkg.adapters:make', warmup=1, repeat=1,
                                min_forward_gain_pct=1.0, cuda_visible_devices='7')
    command = calls[3][-1]
    assert 'CUDA_VISIBLE_DEVICES=7' in command, command
    assert receipt['decision']['decision'] == 'keep_reference'


def test_without_a_card_the_command_says_nothing_about_cards(tmp_path, monkeypatch):
    run, inputs, calls = _capture(monkeypatch, tmp_path)
    remote.run_remote(host='example-host', run_dir=run, verification_round=1,
                      inputs=inputs, adapter='pkg.adapters:make', warmup=1, repeat=1,
                      min_forward_gain_pct=1.0)
    assert 'CUDA_VISIBLE_DEVICES' not in calls[3][-1]


def test_a_missing_evidence_round_is_refused_before_any_ssh(tmp_path, monkeypatch):
    run, inputs = _evidence(tmp_path)
    monkeypatch.setattr(remote, '_run', lambda *a, **k: pytest.fail('不该发 ssh'))
    with pytest.raises(remote.RemoteError) as caught:
        remote.run_remote(host='example-host', run_dir=run, verification_round=2,
                          inputs=inputs, adapter='pkg.adapters:make', warmup=1, repeat=1,
                          min_forward_gain_pct=1.0)
    assert caught.value.code == 'evidence_missing'


def test_a_failed_measurement_keeps_the_remote_stderr(tmp_path, monkeypatch):
    run, inputs, calls = _capture(monkeypatch, tmp_path)

    def fake_run(argv, *, stdin=None, timeout=600):
        calls.append(argv)
        if len(calls) == 4:
            return _Done(1, stdout=b'', stderr=b'RuntimeError: CUDA out of memory')
        return _Done(0)

    monkeypatch.setattr(remote, '_run', fake_run)
    with pytest.raises(remote.RemoteError) as caught:
        remote.run_remote(host='example-host', run_dir=run, verification_round=1,
                          inputs=inputs, adapter='pkg.adapters:make', warmup=1, repeat=1,
                          min_forward_gain_pct=1.0, cuda_visible_devices='3')
    assert caught.value.code == 'remote_measurement_failed'
    assert 'CUDA out of memory' in caught.value.detail