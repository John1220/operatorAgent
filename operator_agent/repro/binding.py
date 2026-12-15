"""把一次判定要用的东西**绑定**到一个一次性的执行目录里。

绑定是评测器的职责，不是提交方的：版本由评测器放进 `impl.py`，参考实现放进
`reference.py`，判定口径与容差放进 `repro_gate.py` + `gate_config.json`。提交的测试
只写 `from impl import kernel` —— 它无法选择自己跑在哪个版本上，也无法放宽容差，
因为那两个东西根本不在它手里。

## 为什么容忍 `repro_tolerance.py` 是拷贝而不是 import

判定公式 (`operator_agent/core/tolerance.py`) 必须与生产**是同一个文件**，但评测目录
要能在一台只装了 torch 的机器上跑，不能 import 整个包。所以原样拷贝，并把 sha256
写进 manifest 与回执：拷贝这件事因此可核对 —— 「同一把尺子」不是声称，是可验证的
字节相等。`tests/unit/test_repro_evaluator.py` 里有一条用例把这个哈希钉死。
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

_PACKAGE = Path(__file__).resolve().parent
_SHIPPED = _PACKAGE / "shipped"
_CORE = _PACKAGE.parent / "core"
_DECIDE = _PACKAGE.parent / "decide"
_REFERENCE_FILES = {
    name: _DECIDE / name for name in (
        "reference_contract.py", "builtin_layernorm.py", "builtin_fused_layernorm_residual.py")
}

#: 判定（跑提交的测试）要下发的单文件。
SOURCES = {
    "repro_gate.py": _SHIPPED / "gate.py",
    "repro_tolerance.py": _CORE / "tolerance.py",
    "repro_runner.py": _SHIPPED / "runner.py",
}

#: Linear 反向的参考实现。**不是**下发到执行主机的文件 —— 它在冻结时按字节拷进
#: case 目录（当 `reference.py`），选样时则直接 import。两边同一份字节，
#: 不会有「选样说触发、导出说不触发」的分叉。
REFERENCE_SOURCE = _SHIPPED / "reference.py"

#: 选样要下发到目标卡的**判据脚本**。它与尺子、参考一起按字节带过去，
#: 于是进程内与远端跑的是同一段选样代码 —— 判据只有一份，不会各写一遍而漂移。
SELECT_SOURCE = _SHIPPED / "repro_select.py"

#: 观测（按规格造输入）要下发的单文件。共用 gate 与 tolerance —— 观测到的差值必须
#: 与判定用的是同一条公式，否则「观测说差 39 个、判定说通过」这种矛盾迟早出现。
OBSERVE_SOURCES = {
    "repro_gate.py": _SHIPPED / "gate.py",
    "repro_tolerance.py": _CORE / "tolerance.py",
    "repro_inputspec.py": _PACKAGE / "inputspec.py",
    "repro_observe.py": _SHIPPED / "observe_runner.py",
}

CONFTEST = '''import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
'''


def sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _copy_all(scratch: Path, mapping: dict) -> dict:
    scratch.mkdir(parents=True, exist_ok=True)
    for name, source in mapping.items():
        shutil.copyfile(source, scratch / name)
    return {name: sha256_file(scratch / name) for name in mapping}


def build_observe(scratch, *, impl, reference, spec, gate_config) -> dict:
    """观测目录：规格 + 两侧实现 + 判定口径。没有提交的测试，也没有 junit。"""
    scratch = Path(scratch)
    files = _copy_all(scratch, OBSERVE_SOURCES)
    if gate_config.get("reference_contract") is not None:
        files.update(_copy_all(scratch, _REFERENCE_FILES))
    shutil.copyfile(impl, scratch / "impl.py")
    shutil.copyfile(reference, scratch / "reference.py")
    (scratch / "inputspec.json").write_text(
        json.dumps(spec, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    (scratch / "gate_config.json").write_text(
        json.dumps(gate_config, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    for name in ("impl.py", "reference.py", "inputspec.json", "gate_config.json"):
        files[name] = sha256_file(scratch / name)
    (scratch / "gate_calls.jsonl").unlink(missing_ok=True)
    return {"files": files, "impl": {"path": str(impl), "sha256": files["impl.py"]},
            "reference": {"path": str(reference), "sha256": files["reference.py"]},
            "spec_sha256": files["inputspec.json"]}


def build(scratch, *, version, reference, test, gate_config, inputs=None) -> dict:
    """建立执行目录，返回身份清单（每个文件的名字与 sha256）。"""
    scratch = Path(scratch)
    scratch.mkdir(parents=True, exist_ok=True)

    files = _copy_all(scratch, SOURCES)
    if inputs:
        files.update(_copy_all(scratch, {name: path for name, (path, _) in inputs.items()}))
    if gate_config.get("reference_contract") is not None:
        files.update(_copy_all(scratch, _REFERENCE_FILES))
    shutil.copyfile(version, scratch / "impl.py")
    shutil.copyfile(reference, scratch / "reference.py")
    shutil.copyfile(test, scratch / "test_repro.py")
    (scratch / "conftest.py").write_text(CONFTEST, encoding="utf-8")
    (scratch / "gate_config.json").write_text(
        json.dumps(gate_config, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    # 上一次执行的调用记录不能带进这一次 —— 否则「这个用例调了算子」会被旧账兑现。
    (scratch / "gate_calls.jsonl").unlink(missing_ok=True)

    for name in ("impl.py", "reference.py", "test_repro.py", "gate_config.json"):
        files[name] = sha256_file(scratch / name)
    return {"files": files,
            "version": {"path": str(version), "sha256": files["impl.py"]},
            "reference": {"path": str(reference), "sha256": files["reference.py"]},
            "test": {"path": str(test), "sha256": files["test_repro.py"]},
            "gate": {"sha256": files["repro_gate.py"]},
            "tolerance": {"sha256": files["repro_tolerance.py"]}}
