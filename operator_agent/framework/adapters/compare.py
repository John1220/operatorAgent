"""整层比对：**先判非有限值，再谈容差**。

两个适配器（注意力、softmax 头）共用这一份。分开写会立刻漂：一处先判非有限，
一处只看容差，于是同一份 NaN 候选在两条调用点上一过一挂，而没人说得清哪个对。

判据形状与算子级一致（`core/tolerance.py`）：绝对与相对**同时**超差才算坏点。

    bad = (|a-e| > atol) AND (|a-e| / (|e| + eps) > rtol)

差别只有一处：这里**先把非有限值数出来**。NaN 参与任何大小比较都是 False，
指望容差式顺带发现它，结果是 `passed=True, bad_elements=0`（2026-12-05 实测）。
"""
from __future__ import annotations

import torch

EPS = 1e-12


def compare_arrays(expected, actual, *, atol: float, rtol: float) -> dict:
    """返回 `passed` + 逐项事实。`max_abs_error` 只在不含非有限值时是数，否则 None。"""
    expected = expected.float().detach()
    actual = actual.float().detach()
    if tuple(expected.shape) != tuple(actual.shape):
        return {"passed": False, "reason": "shape_mismatch",
                "expected_shape": list(expected.shape),
                "actual_shape": list(actual.shape),
                "max_abs_error": None, "bad_elements": None, "compared_elements": None,
                "candidate_nonfinite": None, "reference_nonfinite": None,
                "nonfinite_elements": None, "atol": atol, "rtol": rtol}
    reference_nonfinite = int((~torch.isfinite(expected)).sum())
    candidate_nonfinite = int((~torch.isfinite(actual)).sum())
    comparable = torch.isfinite(expected) & torch.isfinite(actual)
    n_compared = int(comparable.sum())
    diff = (actual - expected).abs()
    bad = ((diff > atol) & (diff / (expected.abs() + EPS) > rtol) & comparable)
    passed = candidate_nonfinite == 0 and reference_nonfinite == 0 and int(bad.sum()) == 0
    return {"passed": bool(passed),
            "max_abs_error": (float(diff[comparable].max()) if n_compared else None),
            "bad_elements": int(bad.sum()), "compared_elements": n_compared,
            "nonfinite_elements": candidate_nonfinite + reference_nonfinite,
            "candidate_nonfinite": candidate_nonfinite,
            "reference_nonfinite": reference_nonfinite,
            "atol": atol, "rtol": rtol}