"""repro_gate —— 回归测试里唯一的数值判定入口，随评测器下发，提交方改不到。

## 为什么不是 `torch.testing.assert_close`

它判加性形式 `|a-e| <= atol + rtol*|e|`；生产 L2（`operator_agent/core/tolerance.py`）
判 AND 形式 `|a-e| > atol 且 |a-e|/(|e|+EPS) > rtol` 才算坏点。两者在 |e| 小的元素上
并不等价 —— 加性形式更宽松。用 `assert_close` 写出来的测试于是与生产判定不是同一把尺子：
"这个缺陷版有 2 个元素超限" 只对那条断言成立，不对生产 L2 成立（本仓实测差近 20 倍）。

## 为什么测试不自己算期望值

早先的形态是 `assert_matches(actual, expected)`：测试自己调两边的实现，再把两个张量交给
判定函数。那种记录只能证明「比过两个张量」，证明不了**这两个张量分别来自绑定的算子与
可信参考** —— 测试完全可以把同一个张量传两遍，或者拿一段自己写的参考。

所以入口收成一次调用：

    repro_gate.assert_kernel_matches(inputs={...}, kwargs={"causal": True}, label="...")

两边由 `repro_gate` 自己去调：`impl.kernel(**inputs, **kwargs)` 与
`reference.reference(**inputs, **kwargs)`，用的都是评测器绑定进执行目录的模块。提交方的
职责只剩「这批输入是什么」，不再包括「期望值是多少」。记录里因此带着两边的模块 sha256，
评测器逐轮拿它跟绑定清单核对 —— 来源不是声称，是可对账的。

## 为什么容差不能由调用方传

`assert_kernel_matches()` 没有 atol / rtol / rho 参数。容差来自评测器写入的
`gate_config.json`：提交方放宽不了自己看不见的东西。

## 它记录什么

每次调用把一行 JSON 追加到 `gate_calls.jsonl`：`{test_id, label, kwargs, inputs,
impl_sha256, reference_sha256, n_bad, n_compared, matched_ratio, atol, rtol}`。评测器
据此回答三件事：这个用例调了算子没有、比的是哪个形状、比的两边是不是绑定的那两个文件。
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

MARKER = "[repro-gate]"

_CONFIG_NAME = "gate_config.json"
_CALLS_NAME = "gate_calls.jsonl"

_config_cache = None
_context = {"test_id": ""}
_module_cache = {}
_meta_written = False


class ReproMismatch(AssertionError):
    """数值不匹配。继承 AssertionError，于是 unittest 把它记成 failure 而不是 error。"""


def _module_dir() -> Path:
    return Path(__file__).resolve().parent


def _config() -> dict:
    global _config_cache
    if _config_cache is None:
        path = Path(os.environ.get("REPRO_GATE_CONFIG") or _module_dir() / _CONFIG_NAME)
        if not path.exists():
            raise RuntimeError(f"repro_gate: 找不到 {path}；这个模块只能由评测器下发")
        _config_cache = json.loads(path.read_text(encoding="utf-8"))
    return _config_cache


def set_context(test_id: str) -> None:
    """由 runner 在每个用例运行前调用，让调用记录能落到具体用例上。"""
    _context["test_id"] = str(test_id)


def _calls_path() -> Path:
    return Path(os.environ.get("REPRO_GATE_CALLS") or _module_dir() / _CALLS_NAME)


def _append(record: dict) -> None:
    try:
        with _calls_path().open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True,
                                    default=str) + "\n")
    except OSError:
        # 记录写不下去不该改变判定 —— 判定是数值事实，记录是审计材料。
        pass


def _module_identity(module) -> str:
    path = getattr(module, "__file__", "") or ""
    if not path:
        return ""
    if path not in _module_cache:
        try:
            _module_cache[path] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        except OSError:
            _module_cache[path] = ""
    return _module_cache[path]


def _bound(name):
    """取评测器绑定进执行目录的模块。

    先看 `sys.modules`（runner 已经把这两个名字加载好了），再退回到按名字导入 ——
    两者指向的是同一个文件，但前者不会因为 `sys.path` 顺序不同而拿到别的模块。
    """
    module = sys.modules.get(name)
    if module is None:
        module = __import__(name)
    return module


def _write_meta(impl_sha: str, reference_sha: str) -> None:
    global _meta_written
    if _meta_written:
        return
    _meta_written = True
    _append({"kind": "meta", "impl_sha256": impl_sha,
             "reference_sha256": reference_sha, "config": _config()})


def _shape(value):
    return tuple(int(d) for d in getattr(value, "shape", ()))


def _dtype(value):
    return str(getattr(value, "dtype", ""))


def _scalar(value):
    """kwargs 里可能出现标量、布尔、字符串；张量只留形状与 dtype。"""
    if isinstance(value, (bool, int, float, str)) or value is None:
        return value
    if hasattr(value, "shape"):
        return {"shape": list(_shape(value)), "dtype": _dtype(value)}
    return type(value).__name__


def compare_pair(actual, expected, atol, rtol, tolerance):
    """把一对输出压成 (bad, 统计)；元素级公式走 tolerance.compare_arrays。"""
    backend = "torch" if type(expected).__module__.split(".")[0] == "torch" else "numpy"
    if backend == "torch":
        import torch

        actual_f = actual.detach().to(torch.float32)
        expected_f = expected.detach().to(torch.float32)
        comparable = torch.isfinite(expected_f)
        abs_error = (actual_f - expected_f).abs()
        bad, rel_error = tolerance.compare_arrays(abs_error, expected_f.abs(),
                                                  atol, rtol, comparable)
        n_compared = int(comparable.sum().item())
        n_bad = int(bad.sum().item())
        has_nonfinite = bool((~torch.isfinite(actual_f)).any().item())
        impl_nonfinite = int((~torch.isfinite(actual_f)).sum().item())
        ref_nonfinite = int((~torch.isfinite(expected_f)).sum().item())
        max_abs = float(abs_error[comparable].max().item()) if n_compared else 0.0
        max_rel = float(rel_error[comparable].max().item()) if n_compared else 0.0
        first_bad = int(bad.reshape(-1).nonzero()[0].item()) if n_bad else None
    else:
        import numpy as np

        actual_f = np.asarray(actual, dtype=np.float32)
        expected_f = np.asarray(expected, dtype=np.float32)
        with np.errstate(invalid="ignore", divide="ignore"):
            comparable = np.isfinite(expected_f)
            abs_error = np.abs(actual_f - expected_f)
            bad, rel_error = tolerance.compare_arrays(abs_error, np.abs(expected_f),
                                                      atol, rtol, comparable)
            n_compared = int(comparable.sum())
            n_bad = int(bad.sum())
            has_nonfinite = bool((~np.isfinite(actual_f)).any())
            impl_nonfinite = int((~np.isfinite(actual_f)).sum())
            ref_nonfinite = int((~np.isfinite(expected_f)).sum())
            max_abs = float(abs_error[comparable].max()) if n_compared else 0.0
            max_rel = float(rel_error[comparable].max()) if n_compared else 0.0
            first_bad = int(np.argmax(bad.reshape(-1))) if n_bad else None
    return dict(backend=backend, n_bad=n_bad, n_compared=n_compared,
                has_nonfinite=has_nonfinite, max_abs=max_abs, max_rel=max_rel,
                first_bad=first_bad,
                # 症状匹配要的是"谁非有限"：候选有、参考没有才符合"候选 NaN 而参考有限"。
                impl_nonfinite=impl_nonfinite, reference_nonfinite=ref_nonfinite,
                impl_dtype=str(getattr(actual, "dtype", "")),
                reference_dtype=str(getattr(expected, "dtype", "")),
                impl_shape=list(getattr(actual, "shape", [])),
                # torch 的 stride() 不带参数返回整条 stride；写成 stride(()) 会报
                # "argument 'dim' must be int, not tuple"（这个错把一整个提交判成了 infra）。
                impl_stride=(list(actual.stride()) if hasattr(actual, "stride") else []))


def compare_kernel(*, inputs, kwargs=None, label=""):
    """两边各算一次并按生产口径比较，返回记录。**不抛断言**。

    这是 `assert_kernel_matches` 与「按规格观测」共用的同一条路径：同样的两边调用、
    同样的容差、同样的归约。观测只需要统计，断言在统计之上多一步判定 —— 两条路不该
    各写一遍，否则「观察到的东西」和「判定用的东西」又会分叉。
    """
    tolerance = __import__("repro_tolerance")
    config = _config()
    frozen = {key: config[key] for key in ("atol", "rtol", "rho") if key in config} or None
    atol, rtol, rho = tolerance.l2_ruler(
        frozen, config.get("precision", "fp32"), config.get("task_max_error"))
    if config.get("reference_contract") is not None:
        from reference_contract import execution_receipt

        execution_receipt(config["reference_contract"])

    reference = _bound("reference")
    impl = _bound("impl")
    kernel = getattr(impl, "kernel", None)
    ref = getattr(reference, "reference", None)
    if not callable(kernel):
        raise RuntimeError("repro_gate: 绑定的 impl 没有可调用的 kernel(**inputs)")
    if not callable(ref):
        raise RuntimeError("repro_gate: 绑定的 reference 没有可调用的 reference(**inputs)")

    keyword_args = dict(kwargs or {})
    with_kwargs = {**dict(inputs), **keyword_args}
    impl_sha = _module_identity(impl)
    reference_sha = _module_identity(reference)
    _write_meta(impl_sha, reference_sha)

    reference_inputs = {}
    for name, value in inputs.items():
        if hasattr(value, "clone"):
            value = value.clone()
        elif hasattr(value, "copy"):
            value = value.copy()
        reference_inputs[name] = value
    actual = kernel(**with_kwargs)
    expected = ref(**{**reference_inputs, **keyword_args})

    actual_shape, expected_shape = _shape(actual), _shape(expected)
    stats = (compare_pair(actual, expected, atol, rtol, tolerance)
             if actual_shape == expected_shape and _dtype(actual) == _dtype(expected)
             else None)
    if stats is None:
        record = dict(kind="call", test_id=_context["test_id"], label=str(label),
                      shape=list(actual_shape), dtype=_dtype(actual),
                      expected_shape=list(expected_shape), expected_dtype=_dtype(expected),
                      inputs={name: {"shape": list(_shape(value)), "dtype": _dtype(value)}
                              for name, value in dict(inputs).items()},
                      kwargs={name: _scalar(value) for name, value in keyword_args.items()},
                      impl_sha256=impl_sha, reference_sha256=reference_sha,
                      total=0, atol=atol, rtol=rtol, rho=rho,
                      n_bad=None, n_compared=None, matched_ratio=None,
                      max_abs=None, max_rel=None, first_bad=None,
                      has_nonfinite=None, passed=False,
                      shape_mismatch=actual_shape != expected_shape,
                      dtype_mismatch=_dtype(actual) != _dtype(expected))
        _append(record)
        return record

    total = 1
    for dimension in expected_shape:
        total *= max(int(dimension), 0)
    passed, matched_ratio = tolerance.evaluate(
        stats["n_bad"], stats["n_compared"], stats["has_nonfinite"], rho)
    record = dict(kind="call", test_id=_context["test_id"], label=str(label),
                  shape=list(expected_shape), dtype=_dtype(expected),
                  inputs={name: {"shape": list(_shape(value)), "dtype": _dtype(value)}
                          for name, value in dict(inputs).items()},
                  kwargs={name: _scalar(value) for name, value in keyword_args.items()},
                  impl_sha256=impl_sha, reference_sha256=reference_sha,
                  total=total, atol=atol, rtol=rtol, rho=rho,
                  matched_ratio=round(matched_ratio, 12),
                  passed=bool(passed), shape_mismatch=False, dtype_mismatch=False, **stats)
    _append(record)
    return record


def assert_kernel_matches(*, inputs, kwargs=None, label=""):
    """用绑定的算子与绑定的参考各算一次，再按生产口径比较。不匹配即抛 `ReproMismatch`。

    `inputs` 是喂给两边的同一个输入字典；`kwargs` 是 case 级标量（例如 `causal`）。
    期望值不经过测试的手 —— 它是 `reference.reference(**inputs, **kwargs)` 的返回值。
    """
    record = compare_kernel(inputs=inputs, kwargs=kwargs, label=label)
    if record.get("shape_mismatch"):
        raise ReproMismatch(f"{MARKER} shape_mismatch actual={tuple(record['shape'])} "
                            f"expected={tuple(record['expected_shape'])} label={label!r}")
    if record.get("dtype_mismatch"):
        raise ReproMismatch(f"{MARKER} dtype_mismatch actual={record['dtype']} "
                            f"expected={record['expected_dtype']} label={label!r}")
    if not record["passed"]:
        raise ReproMismatch(MARKER + " " + json.dumps(
            {key: record[key] for key in
             ("label", "n_bad", "n_compared", "total", "matched_ratio", "max_abs",
              "max_rel", "atol", "rtol", "first_bad", "has_nonfinite", "passed")},
            ensure_ascii=False, sort_keys=True))
    return record
