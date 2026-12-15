"""输入规格（InputSpec）：一次实验的输入**声明**，可以逐字节重建。

## 为什么输入要是声明而不是一份张量

报告里的一句「某些输入算错了」没法交给同事复跑。要能重建，就得说清四件事：**什么
分布、什么顺序、什么精度、放在哪**。这四件事写成规格之后有三个直接好处：

1. 规格可以哈希。实验记录里写 `spec_sha256`，于是「这一轮和上一轮只差一个变量」
   是可核对的，不靠记忆；
2. 规格可以重建。同一份规格在任何一台机器上造出的数组逐字节相同（下面记录
   `inputs` 的 sha256），于是「在 H20 上失败、在别处不复现」这种话才有意义；
3. 规格不能偷懒。`rng` / `dist` / `device` / `dtype` 都是闭集，写错就是拒绝，
   不会出现「大概是那个分布吧」。

## 历史输入怎么表达

attention 那条校准输入（种子 23、`(1,16,1024,128)`、K/Q/V 按历史序列化顺序）就是这样
一条规格：`tensors` 的**列表顺序就是抽样顺序**，这也是为什么删掉一个张量不等于「少抽
一个」—— 顺序变了，后面的都得重抽。这一点写进校验里（见 `problems` 的说明）。
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

SCHEMA = "repro-input-spec-v1"

#: 闭集。加新算法是加一项，不是「随便写个名字先跑起来」—— 后者会让重建变成猜测。
RNG_ALGORITHMS = ("numpy.default_rng/v1",)
DISTRIBUTIONS = ("standard_normal/v1",)
DEVICES = ("cuda", "cpu")

#: 张量布局。**值相同、视图不同** —— 这正是 PR3 案例 A 要的东西：非连续 `dy` 与它
#: 的连续拷贝数值逐字节相同，只有 strides 不一样。所以布局必须进规格（否则两轮实验
#: 的哈希分不开），而 `input_digest` 仍会相同（它比的是值）。
LAYOUTS = ("contiguous", "cat_split_view")
DTYPES = ("float16", "float32")

#: 单个张量的元素上限：挡住手滑写出的 2^40 维，不是性能判据。
MAX_ELEMENTS = 1 << 30


class SpecError(ValueError):
    """规格不成立。不是被测实现的问题，是这份输入描述的问题。"""


def load(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def problems(spec) -> list:
    """列出全部问题（而不是撞到第一个就抛），一次改完。"""
    found = []
    if not isinstance(spec, dict):
        return ["规格必须是 JSON 对象"]
    if spec.get("schema") != SCHEMA:
        found.append(f"schema 必须是 {SCHEMA!r}，实际 {spec.get('schema')!r}")
    if not isinstance(spec.get("case_id"), str) or not spec.get("case_id"):
        found.append("case_id 必须是非空字符串")
    seed = spec.get("seed")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        found.append("seed 必须是非负整数")
    if spec.get("dtype") not in DTYPES:
        found.append(f"dtype 必须是 {DTYPES} 之一，实际 {spec.get('dtype')!r}")
    if spec.get("rng") not in RNG_ALGORITHMS:
        found.append(f"rng 必须是 {RNG_ALGORITHMS} 之一，实际 {spec.get('rng')!r}")
    if spec.get("dist") not in DISTRIBUTIONS:
        found.append(f"dist 必须是 {DISTRIBUTIONS} 之一，实际 {spec.get('dist')!r}")
    if spec.get("device") not in DEVICES:
        found.append(f"device 必须是 {DEVICES} 之一，实际 {spec.get('device')!r}")

    tensors = spec.get("tensors")
    if not isinstance(tensors, list) or not tensors:
        found.append("tensors 必须是非空数组")
        tensors = []
    seen = set()
    for index, tensor in enumerate(tensors):
        if not isinstance(tensor, dict):
            found.append(f"tensors[{index}] 必须是对象")
            continue
        name = tensor.get("name")
        if not isinstance(name, str) or not name:
            found.append(f"tensors[{index}].name 必须是非空字符串")
        elif name in seen:
            found.append(f"tensors[{index}].name 重复: {name}")
        else:
            seen.add(name)
        shape = tensor.get("shape")
        if not isinstance(shape, list) or not shape:
            found.append(f"tensors[{index}].shape 必须是非空整数数组")
            continue
        if any(not isinstance(dim, int) or isinstance(dim, bool) or dim < 0 for dim in shape):
            found.append(f"tensors[{index}].shape 只能是非负整数: {shape}")
            continue
        scale = tensor.get("scale", 1.0)
        if not _finite_number(scale):
            found.append(f"tensors[{index}].scale 必须是有限数值，实际 {scale!r}")
        layout = tensor.get("layout", "contiguous")
        if layout not in LAYOUTS:
            found.append(f"tensors[{index}].layout 必须是 {LAYOUTS} 之一，实际 {layout!r}")
        elements = 1
        for dim in shape:
            elements *= max(int(dim), 0)
        if elements > MAX_ELEMENTS:
            found.append(f"tensors[{index}] 有 {elements} 个元素，超过上限 {MAX_ELEMENTS}")

    scalars = spec.get("scalars", {})
    if not isinstance(scalars, dict):
        found.append("scalars 必须是对象")
    else:
        for name, value in scalars.items():
            if name in seen:
                found.append(f"scalars[{name!r}] 与张量名重复")
            if not isinstance(value, (bool, int, str)) and not _finite_number(value):
                found.append(f"scalars[{name!r}] 只能是布尔/整数/有限浮点/字符串")
    return found


def _finite_number(value) -> bool:
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def require(spec) -> dict:
    found = problems(spec)
    if found:
        raise SpecError("输入规格不成立:\n  - " + "\n  - ".join(found))
    return spec


def canonical(spec) -> str:
    """规范化形式：键排序、紧凑分隔符。哈希只认它，不认文件里的排版。"""
    return json.dumps(spec, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest(spec) -> str:
    return hashlib.sha256(canonical(spec).encode("utf-8")).hexdigest()


def summary(spec) -> dict:
    """进日志与回执的摘要：形状、标量、种子、元素总数。"""
    total = 0
    tensors = {}
    for tensor in spec.get("tensors") or []:
        elements = 1
        for dim in tensor.get("shape") or []:
            elements *= max(int(dim), 0)
        total += elements
        tensors[tensor.get("name")] = {"shape": list(tensor.get("shape") or []),
                                       "elements": elements,
                                       "layout": tensor.get("layout", "contiguous"),
                                       "scale": tensor.get("scale", 1.0)}
    return {"case_id": spec.get("case_id"), "seed": spec.get("seed"),
            "dtype": spec.get("dtype"), "device": spec.get("device"),
            "scalars": dict(spec.get("scalars") or {}),
            "tensors": tensors, "total_elements": total,
            "spec_sha256": digest(spec)}
