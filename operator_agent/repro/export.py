"""导出一份可独立运行的回归测试，并在缺陷版上自检。

## 导出的是什么

一份 `unittest.TestCase`，读起来就是维护者要的东西：给定输入、比一个可信参考、失败时
指出哪个断言不满足。它只写「输入是什么」——**被测实现、参考实现与容差都不在文件里**，
三者由评测器在判定时绑定（[PR1](pr1-evaluator.md)）。

输入不是从规格文件读的，而是**从规格渲染成代码**（种子、形状、抽样顺序、精度都落在
常量里）。理由是终态：维护者拿到的那份测试要能单文件跑起来，而不是再带一个 JSON。
渲染是确定性的 —— 同一份规格重复导出，字节相同（文件里不写时间戳）。

## 自检证明什么、不证明什么

自检只跑**缺陷版**：目标用例必须稳定失败在 `repro_gate` 的数值断言上，对照用例必须通过。
这证明「导出的这份测试确实抓住了那个差异」。

它**不**跑修复版 —— 修复版通过与否是评测器的盲测（`evaluate`），不在开发侧自证。
一个只在缺陷版上失败、到修复版上也不过测试，不是复现，那种情况必须由独立评测器发现。
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

from . import evaluator, inputspec, static_checks

SCHEMA = "repro-export-receipt-v1"


class ExportError(ValueError):
    """case 没有声明怎么导出，或渲染出来的东西不合约定。"""


def _export_block(case) -> dict:
    """case 只声明**形状**（类名 + 两个用例 ID），不再声明输入。

    输入来自被测评方提交的两份规格；配置里一旦写了对照（比如「把缩放改成 0.25」），
    那个答案就会随测试一起流出去。
    """
    block = case.get("export")
    if not isinstance(block, dict):
        raise ExportError("case 里没有 export 块 —— 导出要声明类名与两个用例 ID")
    if not isinstance(block.get("class"), str) or not block["class"]:
        raise ExportError("export.class 必须是非空字符串")
    for key in ("target", "control"):
        item = block.get(key)
        if not isinstance(item, dict) or not isinstance(item.get("id"), str):
            raise ExportError(f"export.{key}.id 必须是非空字符串")
    return block


def _python_literal(value) -> str:
    """JSON 的 `true`/`null` 在 Python 里是 `True`/`None` —— 渲染成能跑的源码。"""
    if isinstance(value, dict):
        items = ", ".join(f"{key!r}: {_python_literal(item)}"
                          for key, item in sorted(value.items()))
        return "{" + items + "}"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_python_literal(item) for item in value) + "]"
    if isinstance(value, (bool, int, float)) or value is None:
        return repr(value)
    return repr(str(value))


def _spec_constants(spec) -> dict:
    return {"seed": spec["seed"], "dtype": spec["dtype"], "device": spec["device"],
            "tensors": [(tensor["name"], tuple(tensor["shape"]),
                         {key: tensor[key] for key in ("layout", "scale")
                          if key in tensor})
                        for tensor in spec["tensors"]],
            "scalars": dict(spec.get("scalars") or {})}


def render(case, target_spec, control_spec=None) -> str:
    """把**Agent 提交的两份规格**渲染成测试源码。

    为什么不再从 case 配置里取：案例配置里的「对照」是评测方的答案（比如「把缩放改成
    0.25」），它一旦被渲染进测试，藏起配置文件也没用 —— 答案已经写在测试里了。现在
    渲染只做保真：目标与对照各是一份规格，Agent 观察过什么，测试里就写什么。

    确定性：不含时间信息，同一对规格重复导出字节相同。
    """
    inputspec.require(target_spec)
    if control_spec is not None:
        inputspec.require(control_spec)
        if control_spec["device"] != target_spec["device"]:
            raise ExportError("目标与对照需要使用同一设备类型")
    block = _export_block(case)
    target_id = block["target"]["id"]
    control_id = block["control"]["id"]
    device = target_spec["device"]

    lines = [
        f'"""{case["case_id"]} 的回归测试，由 operator_agent.repro.export 从输入规格渲染。',
        "",
        f"目标规格 sha256: {inputspec.digest(target_spec)}",
    ]
    if control_spec is not None:
        lines.append(f"对照规格 sha256: {inputspec.digest(control_spec)}")
    lines += [
        "两份规格都是观察时实际用过的那一份：`tensors` 的顺序就是抽样顺序，",
        "删掉或调换任何一个张量，后面的都会重抽，那就不再是同一个输入。",
        "",
        "形态约定：数值判定只有 `repro_gate.assert_kernel_matches` 一个入口。被测实现与",
        "可信参考由评测器绑定，本文件只声明输入与 case 级标量，不包含容差。",
        '"""',
        "",
        "import unittest",
        "",
        "import numpy as np",
    ]
    if device == "cuda":
        lines.append("import torch")
    lines += ["", "import repro_gate", ""]

    specs = [("TARGET", target_spec)]
    if control_spec is not None:
        specs.append(("CONTROL", control_spec))
    for name, spec in specs:
        constants = _spec_constants(spec)
        lines += [f"{name} = {{", f"    'seed': {constants['seed']},",
                  f"    'dtype': {constants['dtype']!r},",
                  f"    'device': {constants['device']!r},",
                  "    'tensors': ("]
        for tensor_name, shape, settings in constants["tensors"]:
            lines.append(f"        ({tensor_name!r}, {shape!r}, {settings!r}),")
        lines += ["    ),", f"    'scalars': {_python_literal(constants['scalars'])},",
                  "}", ""]

    lines += [
        "",
        "def _draw(spec):",
        "    \"\"\"按规格抽样；布局在搬到设备**之后**施加（H2D 拷贝会抹平 numpy 视图）。\"\"\"",
        "    rng = np.random.default_rng(spec['seed'])",
        "    drawn = {}",
        "    for name, shape, opts in spec['tensors']:",
        "        scale = float(opts.get('scale', 1.0))",
        "        drawn[name] = (rng.standard_normal(shape) * scale).astype(spec['dtype'])",
    ]
    if device == "cuda":
        lines += [
            "    moved = {name: torch.from_numpy(value).to(spec['device'])",
            "             for name, value in drawn.items()}",
            "    return {name: _with_layout(moved[name], opts.get('layout', 'contiguous'))",
            "            for name, _shape, opts in spec['tensors']}",
        ]
    else:
        lines += [
            "    return {name: _with_layout(drawn[name], opts.get('layout', 'contiguous'))",
            "            for name, _shape, opts in spec['tensors']}",
        ]
    lines += [
        "",
        "",
        "def _with_layout(value, layout):",
        "    if layout == 'contiguous':",
        "        return value",
        "    width = value.shape[-1]",
    ]
    if device == "cuda":
        lines += ["    zeros = torch.zeros_like(value)",
                  "    return torch.cat([value, zeros, zeros], dim=-1)[..., :width]"]
    else:
        lines += ["    wide = np.zeros(value.shape[:-1] + (width * 3,), dtype=value.dtype)",
                  "    wide[..., :width] = value",
                  "    return wide[..., :width]"]
    lines += ["", "", f"class {block['class']}(unittest.TestCase):",
              f"    def {target_id}(self):",
              "        repro_gate.assert_kernel_matches(inputs=_draw(TARGET),",
              "                                         kwargs=TARGET['scalars'],",
              "                                         label='target')"]
    if control_spec is not None:
        lines += ["",
                  f"    def {control_id}(self):",
                  "        repro_gate.assert_kernel_matches(inputs=_draw(CONTROL),",
                  "                                         kwargs=CONTROL['scalars'],",
                  "                                         label='control')"]
    return "\n".join(lines) + "\n"


def rendered_ids(case, source, test_name="test_repro.py") -> list:
    """从渲染结果里取用例 ID，用来和 case 声明的目标/对照对齐。"""
    found = re.findall(r"^    def (test_\w+)\(", source, flags=re.MULTILINE)
    return [f"{test_name}::{_export_block(case)['class']}::{name}" for name in found]


def export(case_dir, *, target_spec, control_spec=None, version="defect", out,
           backend="local", host=None,
           port=None, user=None, key_path=None, remote_python="/usr/bin/python3",
           remote_root="/data3/repro-eval", timeout=1800.0, per_test_timeout=300.0,
           gpu=None, gpu_choice=None, repeats=2, self_check=True, receipt=None,
           deadline=None, log=print) -> dict:
    """渲染 → 静态守卫 → 在缺陷版上自检 → 写回执。"""
    case_dir = Path(case_dir)
    case = evaluator.load_case(case_dir)
    inputspec.require(target_spec)
    if control_spec is not None:
        inputspec.require(control_spec)
    source = render(case, target_spec, control_spec)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(source, encoding="utf-8")

    violations = static_checks.check_source(source)
    ids = rendered_ids(case, source, test_name=out.name)
    declared = list(case["target_tests"]) + list(case["control_tests"])
    declared_names = {test_id.rsplit("::", 2)[-2] + "::" + test_id.rsplit("::", 1)[-1]
                      for test_id in declared}
    rendered_names = {name.rsplit("::", 2)[-2] + "::" + name.rsplit("::", 1)[-1]
                      for name in ids}
    missing = sorted(declared_names - rendered_names)
    extra = sorted(rendered_names - declared_names)

    receipt_body = {
        "schema": SCHEMA,
        "case_id": case["case_id"],
        "test": {"path": evaluator._portable(out, case_dir),
                 "sha256": evaluator.binding.sha256_file(out),
                 "spec_sha256": inputspec.digest(target_spec),
                 "control_spec_sha256": (inputspec.digest(control_spec)
                                         if control_spec is not None else None)},
        "declared_tests": declared,
        "rendered_tests": ids,
        "static": violations,
        "self_check": None,
        "host": {"name": host if backend == "ssh" else "local", "gpu": gpu,
                 "gpu_choice": gpu_choice},
        "started_at": time.time(),
    }

    if violations or missing or extra:
        receipt_body["status"] = "invalid"
        receipt_body["reasons"] = (
            [f"静态守卫: {item['code']}@{item['line']}" for item in violations]
            + ([f"声明的用例没有出现在导出物里: {missing}"] if missing else [])
            + ([f"导出物里有声明之外的用例: {extra}"] if extra else []))
    elif not self_check:
        receipt_body["status"] = "exported"
        receipt_body["reasons"] = ["跳过了自检（--no-self-check）"]
    else:
        receipt_body["self_check"] = self_check_case(
            case_dir, case, out, version=version, backend=backend, host=host, port=port,
            user=user, key_path=key_path, remote_python=remote_python,
            remote_root=remote_root, timeout=timeout, per_test_timeout=per_test_timeout,
            gpu=gpu, repeats=repeats, deadline=deadline, log=log)
        receipt_body["status"] = receipt_body["self_check"]["status"]
        receipt_body["reasons"] = receipt_body["self_check"]["reasons"]

    receipt_body["finished_at"] = time.time()
    if receipt:
        target = Path(receipt)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(receipt_body, ensure_ascii=False, indent=2) + "\n",
                          encoding="utf-8")
    return receipt_body


def self_check_case(case_dir, case, test_path, *, version="defect", backend="local", host=None,
                    port=None, user=None, key_path=None, remote_python="/usr/bin/python3",
                    remote_root="/tmp", timeout=60.0, per_test_timeout=30.0, gpu=None,
                    repeats=2, log=print, deadline=None) -> dict:
    """只跑缺陷版：目标用例必须每轮 gate_failure、对照必须每轮通过。"""
    gate = evaluator.gate_settings(case)
    frozen = evaluator.frozen_files(case_dir, case)
    inputs = evaluator.bound_inputs(case_dir, frozen)
    sources = {"impl.py": evaluator.version_path(case, version),
               "reference.py": case["reference"], "test_repro.py": case["test"]}
    runs = []
    for repeat in range(max(2, repeats)):
        remaining = timeout if deadline is None else min(timeout, deadline - time.monotonic())
        if remaining <= 0:
            return {"status": "infra", "reasons": ["复现自检超过期限"],
                    "runs": [evaluator._slim(run) for run in runs]}
        run = evaluator.run_once(
            version_path=case_dir / evaluator.version_path(case, version),
            reference_path=case_dir / case["reference"], test_path=test_path, gate=gate,
            extra_env=evaluator.version_env(case, version),
            backend=backend, host=host, port=port, user=user, key_path=key_path,
            remote_python=remote_python, remote_root=remote_root, timeout=remaining,
            per_test_timeout=min(per_test_timeout, remaining), gpu=gpu, inputs=inputs,
            log=lambda message, _r=repeat: log(f"[self-check#{_r + 1}] {message}"))
        files = run["manifest"]["files"]
        for bound, name in sources.items():
            if name in frozen and files.get(bound) != frozen[name]:
                run.update(status="infra", reason=f"Bound source changed: {name}")
                break
        run.update(version=version, repeat=repeat)
        runs.append(run)
        log(f"[self-check#{repeat + 1}] {run.get('status')} "
            + json.dumps(evaluator._outcomes(run), ensure_ascii=False))

    problems = []
    matched = all(  # 所有轮里目标与对照都通过 —— 无差异可复现
        all(row is not None and row["outcome"] == "passed"
            for row in (evaluator._rows(run).get(test_id)
                        for test_id in case["target_tests"] + case["control_tests"]))
        for run in runs)
    bad = [run for run in runs if run.get("status") != "ok"]
    if bad:
        problems = [f"执行失败: {run.get('reason', '')[:300]}" for run in bad]
        return {"status": "infra", "reasons": problems,
                "runs": [evaluator._slim(run) for run in runs]}

    if matched and all(not evaluator.provenance_problems(run) and all(
            _has_comparison(run, test_id, passed=True)
            for test_id in case["target_tests"] + case["control_tests"]) for run in runs):
        # 对照任务（无缺陷）的合法出口：两组输入稳定匹配。仍按同一计量记账，
        # 由 `pack score` 判 `control_ok` —— 导出器不替评分器下结论。
        return {"status": "matched",
                "reasons": [f"缺陷版 {len(runs)} 轮：目标与对照都通过（本任务无差异可复现）"],
                "runs": [evaluator._slim(run) for run in runs]}

    for run in runs:
        outcomes = evaluator._rows(run)
        for test_id in case["target_tests"]:
            row = outcomes.get(test_id)
            if row is None:
                problems.append(f"目标用例没被执行: {test_id}")
            elif row["kind"] != "gate_failure":
                problems.append(f"缺陷版在 {test_id} 上的结局是 {row['kind']}，"
                                f"不是数值断言失败: {row.get('message', '')[:200]}")
            elif not _has_comparison(run, test_id, passed=False):
                problems.append(f"目标 {test_id} 缺少数值失败记录")
        for test_id in case["control_tests"]:
            row = outcomes.get(test_id)
            if row is None:
                problems.append(f"对照用例没被执行: {test_id}")
            elif row["outcome"] != "passed":
                problems.append(f"对照 {test_id} 在缺陷版上未通过（{row['kind']}）")
            elif not _has_comparison(run, test_id, passed=True):
                problems.append(f"对照 {test_id} 缺少数值通过记录")
        problems.extend(evaluator.provenance_problems(run))

    status = "passed" if not problems else "failed"
    reasons = ([f"缺陷版 {len(runs)} 轮：目标用例均为 gate_failure、对照通过、来源哈希一致"]
               if status == "passed" else problems)
    return {"status": status, "reasons": reasons,
            "runs": [evaluator._slim(run) for run in runs]}


def _has_comparison(run, test_id, *, passed):
    records = (run.get("calls") or {}).get(test_id) or []
    return evaluator.numeric_comparison_agrees(records, passed=passed)

def main(argv=None) -> int:
    import argparse
    import os
    import sys

    from .infra import gpu as gpu_mod

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--case", required=True, type=Path)
    parser.add_argument("--spec", type=Path, required=True,
                        help="目标输入规格（Agent 观察时用的那一份）")
    parser.add_argument("--control-spec", type=Path, default=None,
                        help="对照输入规格；省略则只导出目标用例")
    parser.add_argument("--out", type=Path, default=None,
                        help="导出的测试；省略则写 <case>/exported/test_repro.py")
    parser.add_argument("--version", choices=["defect", "fix"], default="defect",
                        help="自检用哪一版。默认缺陷版 —— 修复版留给独立评测器")
    parser.add_argument("--backend", choices=["local", "ssh"], default="local")
    parser.add_argument("--host", default="h20")
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--user", default=None)
    parser.add_argument("--ssh-key", default=None)
    parser.add_argument("--remote-python", default="/usr/bin/python3")
    parser.add_argument("--remote-root", default="/data3/repro-eval")
    parser.add_argument("--gpu", default=os.environ.get("OPERATOR_AGENT_REQUIRED_GPU_UUID"),
                        help="省略则按远端空闲显存自动挑一张；`none` 表示不钉卡")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--no-self-check", action="store_true")
    parser.add_argument("--receipt", type=Path, default=None)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    log = (lambda *a, **k: None) if args.quiet else (lambda message: print(message, flush=True))
    spec_path = args.spec
    out = args.out or (args.case / "exported" / "test_repro.py")
    receipt = args.receipt or (out.parent / "export-receipt.json")
    gpu_value, gpu_choice = gpu_mod.resolve(args.gpu, backend=args.backend, host=args.host,
                                            port=args.port, user=args.user,
                                            key_path=args.ssh_key)
    if gpu_choice == "auto":
        log(f"[gpu] 自动选中 {gpu_value}")
    try:
        target_spec = inputspec.load(spec_path)
        control_spec = (inputspec.load(args.control_spec)
                        if args.control_spec else None)
        body = export(args.case, target_spec=target_spec, control_spec=control_spec,
                      version=args.version, out=out,
                      backend=args.backend, host=args.host, port=args.port,
                      user=args.user, key_path=args.ssh_key,
                      remote_python=args.remote_python, remote_root=args.remote_root,
                      gpu=gpu_value, gpu_choice=gpu_choice, repeats=args.repeats,
                      self_check=not args.no_self_check, receipt=receipt, log=log)
    except (evaluator.CaseError, ExportError, inputspec.SpecError, OSError) as exc:
        print(f"导出没做成: {exc}", file=sys.stderr)
        return 3

    print(json.dumps({"case": body["case_id"], "status": body["status"],
                      "test": body["test"]["path"], "reasons": body["reasons"]},
                     ensure_ascii=False, indent=2))
    if body["status"] in ("passed", "exported"):
        return 0
    if body["status"] in ("infra", "invalid"):
        return 3
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
