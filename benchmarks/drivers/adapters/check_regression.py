"""接入回归检查：用冻结回执当基线，重跑一次并比对。

路线图 5.3 要求「建立可重复执行的接入回归，约定哪些环境或代码变化需要复核」。这条脚本
就是那个回归：它不重新定义判据，只回答一件事 —— **和冻结回执相比，这次跑的结果是否仍然合格**。

比对四项：
1. 输入清单哈希一致（输入变了就不再是同一次验收）；
2. 每个 batch 的质量仍通过（forward 与候选核两条都要）；
3. kernel / forward 的 p95 不超过冻结上限；
4. 回退到参考实现后仍与参考一致。

用法：`python -m benchmarks.drivers.adapters.check_regression --receipt <冻结回执> --out <新回执>`
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from benchmarks.drivers import v09_model_forward as forward


def compare(frozen: dict, fresh: dict) -> list:
    problems = []
    if frozen.get("inputs_sha256") != fresh.get("inputs_sha256"):
        problems.append("输入清单变了：不再是同一次验收")
    for row in fresh.get("quality") or []:
        if row.get("passed") is not True:
            problems.append(f"forward 质量未通过 (batch {row.get('batch')})")
    for row in fresh.get("kernel_quality") or []:
        if row.get("passed") is not True:
            problems.append(f"候选核质量未通过 (batch {row.get('batch')})")
    limits = fresh.get("limits") or {}
    for name in ("kernel_p95_max_ms", "forward_p95_max_ms"):
        measured = (fresh.get("kernel_ms") if name.startswith("kernel") else fresh.get("forward_ms")) or {}
        limit = limits.get(name)
        if isinstance(limit, (int, float)) and measured.get("p95", 0) > limit:
            problems.append(f"{name} 越限: {measured.get('p95'):.3f} > {limit}")
    fallback = fresh.get("fallback") or {}
    if not fallback.get("passed"):
        problems.append("回退到参考实现后不一致或不可用")
    base_forward = ((frozen.get("forward_ms") or {}).get("p95"))
    now_forward = ((fresh.get("forward_ms") or {}).get("p95"))
    return problems, base_forward, now_forward


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--receipt", required=True, type=Path)
    parser.add_argument("--adapter", default="benchmarks.drivers.adapters.sdpa_mha:make")
    parser.add_argument("--inputs", default="benchmarks/drivers/adapters/sdpa_mha-inputs.json")
    parser.add_argument("--impl", default="candidate", choices=("candidate", "reference"))
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeat", type=int, default=30)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)

    frozen = json.loads(Path(args.receipt).read_text())
    fresh = forward.run_acceptance(forward._load_factory(args.adapter), args.inputs,
                                   implementation=args.impl, warmup=args.warmup,
                                   repeat=args.repeat, check_fallback=True)
    problems, before, after = compare(frozen, fresh)
    Path(args.out).write_text(json.dumps(fresh, ensure_ascii=False, indent=2) + "\n",
                              encoding="utf-8")
    print(json.dumps({"ok": not problems, "problems": problems,
                      "forward_p95_before": before, "forward_p95_after": after},
                     ensure_ascii=False, indent=2))
    return 0 if not problems else 1


if __name__ == "__main__":
    raise SystemExit(main())
