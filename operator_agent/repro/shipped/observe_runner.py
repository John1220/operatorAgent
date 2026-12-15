"""按输入规格重建输入、两边各算一次、返回差异统计。

## 它为什么是一个「受信 runner」

早先的形态是测试自己造张量、自己调两边、再把两个张量交给判定函数 —— 那种记录证明不了
「比较的两边分别是绑定的算子和绑定的参考」。这里把这件事收进一个不让提交方插手的进程：
输入由 `repro_inputspec` 按规格重建，两边由 `repro_gate.compare_kernel` 调用，容差来自
评测器写的 `gate_config.json`。观测者（DSH 主会话）能看到的只有统计，拿不到期望值本身。

## 它报什么、不报什么

报：坏点数、可比元素数、匹配率、最大绝对/相对误差、首个坏点下标、两侧模块 sha256、
输入的逐张量摘要（证明重建出来了）、耗时、环境版本。
不报：期望值、第一个坏点的 actual/expected 数值 —— 观测的用途是「改输入继续试」，
不是「把答案读出来」。留出案例里这条尤其要紧。

## 错误分类

观测失败时给一个 `kind`，因为「换个输入再试」和「这台机器没卡」是两种完全不同的下一步：

    import    导入失败（缺依赖、模块名写错）
    compile   triton / torch 的编译期失败
    device    CUDA、显存、设备不可用
    timeout   超出墙钟
    runtime   其余运行期异常
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
import json
import sys
import time
import traceback
from pathlib import Path

SCHEMA = "repro-observation-v1"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"无法加载 {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def build_arrays(spec):
    """按规格抽样。**列表顺序就是抽样顺序** —— 删一个张量等于重抽后面所有的。

    布局在抽样之后施加：`cat_split_view` 把最后一维加宽到 3 倍再切回原宽度，
    于是**值逐字节相同、strides 不同**。上游那种「拼接反向传下来的非连续上游梯度」
    就是这么来的，而我们不必真的跑一次 cat —— 数值一样，布局一样。
    """
    import numpy as np

    rng = np.random.default_rng(int(spec["seed"]))
    dtype = np.dtype(spec["dtype"])
    arrays = {}
    for tensor in spec["tensors"]:
        # 先缩放到 float64/float32 再转型：fp16 上先转型再缩放会多丢一次精度。
        scale = float(tensor.get("scale", 1.0))
        drawn = rng.standard_normal(tuple(int(dim) for dim in tensor["shape"]))
        arrays[tensor["name"]] = (drawn * scale).astype(dtype)
    return arrays


def apply_layout(value, layout):
    """在**已经搬到设备之后**施加布局。

    `.to("cuda")` 的 H2D 拷贝产出的是连续张量 —— 在 numpy 侧做视图，到了 device
    又变回连续，缺陷就永远触发不了。这一步的顺序是判据的一部分，不是风格问题。
    """
    if layout == "contiguous":
        return value
    width = int(value.shape[-1])
    if type(value).__module__.split(".")[0] == "torch":
        import torch

        zeros = torch.zeros_like(value)
        return torch.cat([value, zeros, zeros], dim=-1)[..., :width]
    import numpy as np

    wide = np.zeros(value.shape[:-1] + (width * 3,), dtype=value.dtype)
    wide[..., :width] = value
    return wide[..., :width]


def _digest(array) -> str:
    return hashlib.sha256(array.tobytes()).hexdigest()


def _overall_digest(digests) -> str:
    joined = "|".join(f"{name}:{digest}" for name, digest in digests.items())
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


def to_device(arrays, device):
    if device != "cuda":
        return arrays
    import torch

    return {name: torch.from_numpy(value).to("cuda") for name, value in arrays.items()}


def classify(exc) -> str:
    text = f"{type(exc).__name__}: {exc}".lower()
    if isinstance(exc, (ImportError, ModuleNotFoundError)):
        return "import"
    if isinstance(exc, TimeoutError):
        return "timeout"
    if "cuda" in text or "device" in text or "out of memory" in text:
        return "device"
    if "compilationerror" in text or "triton" in text or "compile" in text:
        return "compile"
    return "runtime"


def _env():
    env = {"python": ".".join(str(part) for part in sys.version_info[:3])}
    for name in ("torch", "triton", "numpy"):
        module = sys.modules.get(name)
        version = getattr(module, "__version__", None) if module else None
        if version is None:
            try:
                version = getattr(importlib.import_module(name), "__version__", None)
            except Exception:  # noqa: BLE001 —— 记录环境, 不是判定
                version = None
        if version:
            env[name] = str(version)
    torch_module = sys.modules.get("torch")
    if torch_module is not None:
        try:
            if torch_module.cuda.is_available():
                env["device_name"] = torch_module.cuda.get_device_name(0)
                env["device_count"] = torch_module.cuda.device_count()
        except Exception:  # noqa: BLE001 —— 记录环境, 不是判定
            pass
    return env


def run(directory: Path, spec_path: Path) -> dict:
    directory, spec_path = Path(directory), Path(spec_path)
    sys.path.insert(0, str(directory))
    started = time.time()
    observation = {"schema": SCHEMA, "status": "ok", "verdict": "error",
                   "case_id": None, "spec_sha256": None,
                   "inputs": {}, "scalars": {}, "comparison": None, "error": None,
                   "timing": {}, "env": {}}

    try:
        inputspec = _load("repro_inputspec", directory / "repro_inputspec.py")
        gate = _load("repro_gate", directory / "repro_gate.py")
        spec = inputspec.require(json.loads(spec_path.read_text(encoding="utf-8")))
        observation["case_id"] = spec["case_id"]
        observation["spec_sha256"] = inputspec.digest(spec)
        observation["scalars"] = dict(spec.get("scalars") or {})

        build_started = time.time()
        arrays = build_arrays(spec)
        digests = {name: _digest(value) for name, value in arrays.items()}
        observation["inputs"] = {
            name: {"shape": list(value.shape), "dtype": str(value.dtype),
                   "sha256": digests[name]}
            for name, value in arrays.items()}
        observation["input_digest"] = _overall_digest(digests)
        observation["timing"]["build_s"] = round(time.time() - build_started, 6)

        compare_started = time.time()
        on_device = to_device(arrays, spec["device"])
        layouts = {tensor["name"]: tensor.get("layout", "contiguous")
                   for tensor in spec["tensors"]}
        inputs = {name: apply_layout(value, layouts.get(name, "contiguous"))
                  for name, value in on_device.items()}
        observation["devices"] = {"device": spec["device"],
                                  "strides": {name: list(value.stride())
                                              if hasattr(value, "stride") else
                                              [stride // value.itemsize for stride in value.strides]
                                              for name, value in inputs.items()}}
        for name, layout in layouts.items():
            observation["inputs"][name]["layout"] = layout
        record = gate.compare_kernel(inputs=inputs,
                                     kwargs=spec.get("scalars") or {},
                                     label=spec["case_id"])
        observation["timing"]["compare_s"] = round(time.time() - compare_started, 6)
        observation["comparison"] = {
            key: record.get(key) for key in
            ("n_bad", "n_compared", "total", "matched_ratio", "max_abs", "max_rel",
             "first_bad", "has_nonfinite", "atol", "rtol", "rho", "passed",
             "shape_mismatch", "dtype_mismatch", "shape", "dtype",
             # 症状证据：谁非有限、候选的 dtype/形状/步长。**漏掉这两行，配对判断就
             # 拿不到证据**（真机回执里曾经缺 impl_nonfinite / reference_nonfinite）。
             "impl_nonfinite", "reference_nonfinite",
             "impl_dtype", "reference_dtype", "impl_shape", "impl_stride")}
        observation["impl_sha256"] = record.get("impl_sha256")
        observation["reference_sha256"] = record.get("reference_sha256")
        if record.get("shape_mismatch") or record.get("dtype_mismatch"):
            observation["verdict"] = ("shape_mismatch" if record.get("shape_mismatch")
                                      else "dtype_mismatch")
        elif not record["n_compared"]:
            observation["verdict"] = "no_comparable_values"
        else:
            observation["verdict"] = "match" if record["passed"] else "mismatch"
    except Exception as exc:  # noqa: BLE001 —— 观测失败也是观测结果
        observation["status"] = "error"
        observation["verdict"] = "error"
        observation["error"] = {"kind": classify(exc), "type": type(exc).__name__,
                                "message": str(exc)[:600],
                                "traceback_tail": traceback.format_exc()[-1200:]}
    observation["env"] = _env()
    observation["finished_at"] = time.time()
    observation["duration_s"] = round(observation["finished_at"] - started, 3)
    return observation


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dir", required=True, type=Path)
    parser.add_argument("--spec", default="inputspec.json", type=Path)
    parser.add_argument("--out", default="observation.json")
    args = parser.parse_args(argv)

    observation = run(args.dir, args.spec)
    Path(args.dir, args.out).write_text(
        json.dumps(observation, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": observation["status"],
                      "verdict": observation["verdict"],
                      "comparison": observation["comparison"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
