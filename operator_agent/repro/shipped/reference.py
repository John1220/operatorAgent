"""Linear 反向的参考实现 —— 冻结用例里跑的那一份，也是选样时比的那一份。

## 为什么是独立文件

冻结目录里的 `reference.py` 要能被**原样拷进**一次性的执行目录，在目标机上独立跑；
而选样那一步要在本机算同一个参考。两边各写一份，就是两份会漂移的实现 ——
「选样时说触发、导出时说不触发」这种矛盾迟早出现。所以这里只留一份源码：

* 冻结时按**字节拷贝**进 case 目录（见 `binding.SOURCES` 的同一做法）；
* 选样时直接 `import` 它。

两者因此是**同一份字节**，不是「看起来一样」。

## 只依赖 numpy / torch

不 import `operator_agent` —— 它会被拷到只装了 torch 的机器上跑。
"""

from __future__ import annotations


class ReferenceOverflow(ValueError):
    """参考实现装不下所选精度 —— 这不是被测实现的错。"""


def reference(dY, W):
    """`dX = dY @ W`，用 float64 算完再回到输入精度。

    精度装不下时抛 `ReferenceOverflow` 而不是静默产出 inf：两者在用例里都是 error，
    但归因完全不同 —— 一个是「参考装不下」，一个是「被测实现出错」。
    """
    if hasattr(dY, 'detach'):
        import torch

        wide = dY.to(torch.float64) @ W.to(torch.float64)
        output = wide.to(dY.dtype)
        finite = torch.isfinite(output).all().item()
        peak = float(wide.abs().max().item())
    else:
        import numpy as np

        with np.errstate(over='ignore'):
            wide = dY.astype(np.float64) @ W.astype(np.float64)
            output = wide.astype(dY.dtype)
        finite = np.isfinite(output).all()
        peak = float(np.abs(wide).max())
    if not finite:
        raise ReferenceOverflow('reference overflows ' + str(dY.dtype)
                                + ' range (peak ' + repr(peak) + ')')
    return output
