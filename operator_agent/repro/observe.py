"""观测（observe）：按输入规格跑一次实验，拿回差异统计。

这是 PR2 的实验原语。DSH 主会话拿到症状与缺陷源码后，用它回答「这批输入会不会触发」
「换掉哪个变量之后还在不在」。它**不判定复现**：判定要两版、要轮次、要对照，那件事由
`evaluator` 做。观测只说一件事 —— 这一组输入下的差是多少。

    python -m operator_agent.repro.observe --case benchmarks/repro/attention_causal_20261109 \\
        --spec benchmarks/repro/attention_causal_20261109/inputspec.json \\
        --version defect --backend ssh --host h20

退出码：0 = 观测成立（不论 match 还是 mismatch —— 观测到失配正是要的结果）；
3 = 观测没跑起来（规格不成立、远端失败、产物缺失）。
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from . import binding, evaluator, inputspec
from .infra import gpu as gpu_mod, remote

SCHEMA = "repro-observe-receipt-v1"

EXIT_OK = 0
EXIT_INFRA = 3


def observe(case_dir, *, spec, impl=None, version="defect", backend="local", host=None,
            port=None, user=None, key_path=None, remote_python="/usr/bin/python3",
            remote_root="/data3/repro-eval", timeout=900.0, gpu=None,
            gpu_choice=None, output=None, keep=False, log=print) -> dict:
    case_dir = Path(case_dir)
    case = evaluator.load_case(case_dir)
    inputspec.require(spec)

    impl_path = Path(impl) if impl else case_dir / evaluator.version_path(case, version)
    # 缺陷树/修复树是两份 checkout 时，靠 PYTHONPATH 选树；env 必须跟着这次运行走。
    run_env = {} if impl else {
        key: value for key, value in evaluator.version_env(case, version).items()
        if key not in evaluator._PRIVATE_RUN_ENV}
    reference_path = case_dir / case["reference"]
    for label, path in (("实现", impl_path), ("参考", reference_path)):
        if not path.is_file():
            raise evaluator.CaseError(f"{label}不存在: {path}")

    gate = evaluator.gate_settings(case)
    # 同 evaluator：默认让 gpu 模块按远端空闲情况挑，调用方不必记得钉卡。
    if backend == "ssh" and gpu is None and gpu_choice in (None, "auto"):
        gpu, gpu_choice = gpu_mod.resolve(None, backend=backend, host=host, port=port,
                                          user=user, key_path=key_path)
    started = time.time()
    scratch = Path(tempfile.mkdtemp(prefix="repro-observe-"))
    try:
        manifest = binding.build_observe(
            scratch, impl=impl_path, reference=reference_path, spec=spec,
            gate_config=gate)
        log(f"[observe] 规格 {inputspec.digest(spec)[:12]} → {impl_path.name} "
            f"({manifest['files']['impl.py'][:12]})")
        # 卡的选择是**执行**事实，不是输入属性：它不进规格，所以同一份规格在另一张卡上
        # 仍然是同一批输入。GPU 忙的时候，观测不该因为默认卡被占就退化成一类「设备错误」。
        if backend == "ssh":
            result = remote.run(scratch, command="repro_observe.py --dir . "
                                                 "--spec inputspec.json "
                                                 "--out observation.json",
                                env={**run_env,
                                     **({"CUDA_VISIBLE_DEVICES": gpu} if gpu else {})},
                                fetch_names=("observation.json",), backend=backend,
                                host=host, port=port, user=user, key_path=key_path,
                                remote_root=remote_root, remote_python=remote_python,
                                timeout=timeout)
        else:
            local_env = {key: value for key, value in {**os.environ, **run_env}.items()
                         if key not in evaluator._PRIVATE_RUN_ENV}
            if gpu:
                local_env["CUDA_VISIBLE_DEVICES"] = str(gpu)
            try:
                completed = subprocess.run(
                    [sys.executable, "repro_observe.py", "--dir", ".",
                     "--spec", "inputspec.json", "--out", "observation.json"],
                    cwd=str(scratch), capture_output=True, text=True, timeout=timeout,
                    env=local_env)
                result = {"status": "ok", "returncode": completed.returncode,
                          "stdout": completed.stdout, "stderr": completed.stderr,
                          "stderr_tail": (completed.stderr or "")[-1500:],
                          "fetched": ["observation.json"]
                          if (scratch / "observation.json").exists() else [],
                          "identity": {"host": "local"}}
            except subprocess.TimeoutExpired:
                result = {"status": "infra", "reason": f"本地执行超时 ({timeout}s)",
                          "identity": {"host": "local"}}

        observation_path = scratch / "observation.json"
        observation = (json.loads(observation_path.read_text(encoding="utf-8"))
                       if observation_path.exists() else None)
    finally:
        if not keep:
            shutil.rmtree(scratch, ignore_errors=True)

    receipt = {
        "schema": SCHEMA,
        "case_id": case["case_id"],
        "spec": inputspec.summary(spec),
        "impl": {"version": version if not impl else "explicit",
                 "path": evaluator._portable(impl_path, case_dir),
                 "sha256": binding.sha256_file(impl_path)},
        "reference": {"path": evaluator._portable(reference_path, case_dir),
                      "sha256": binding.sha256_file(reference_path)},
        "gate": gate,
        "backend": backend,
        "host": ({"name": host, "port": port, "user": user,
                  "remote_python": remote_python, "gpu": gpu,
                  "gpu_choice": gpu_choice}
                 if backend == "ssh" else {"name": "local", "gpu": gpu,
                                           "gpu_choice": gpu_choice}),
        "observation": observation,
        "run": {"status": result.get("status"), "returncode": result.get("returncode"),
                "reason": result.get("reason"), "fetched": result.get("fetched"),
                "identity": result.get("identity"),
                "stderr_tail": result.get("stderr_tail")},
        "started_at": started,
        "finished_at": time.time(),
    }
    receipt["duration_s"] = round(receipt["finished_at"] - started, 3)
    if observation is None:
        receipt["status"] = "infra"
    else:
        receipt["status"] = ("ok" if observation.get("status") == "ok"
                             else observation.get("verdict"))

    if output:
        target = Path(output)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n",
                          encoding="utf-8")
    return receipt


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--case", required=True, type=Path)
    parser.add_argument("--spec", type=Path, default=None,
                        help="输入规格；省略则用 <case>/inputspec.json")
    parser.add_argument("--impl", type=Path, default=None,
                        help="显式指定被测实现；省略则按 --version 取 case 里那一版")
    parser.add_argument("--version", choices=["defect", "fix"], default="defect")
    parser.add_argument("--backend", choices=["local", "ssh"], default="local")
    parser.add_argument("--host", default="h20")
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--user", default=None)
    parser.add_argument("--ssh-key", default=None)
    parser.add_argument("--remote-python", default="/usr/bin/python3")
    parser.add_argument("--remote-root", default="/data3/repro-eval")
    parser.add_argument("--gpu", default=os.environ.get("OPERATOR_AGENT_REQUIRED_GPU_UUID"),
                        help="CUDA_VISIBLE_DEVICES 的值（序号或 UUID）；"
                             "`none` 表示不钉卡；省略则按远端当时的空闲显存自动挑一张。"
                             "环境变量 OPERATOR_AGENT_REQUIRED_GPU_UUID 存在时按显式钉卡处理")
    parser.add_argument("--timeout", type=float, default=900.0)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--keep", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    log = (lambda *a, **k: None) if args.quiet else (lambda message: print(message, flush=True))
    spec_path = args.spec or (args.case / "inputspec.json")
    gpu_value, gpu_choice = gpu_mod.resolve(args.gpu, backend=args.backend, host=args.host,
                                            port=args.port, user=args.user,
                                            key_path=args.ssh_key)
    if gpu_choice == "auto":
        log(f"[gpu] 自动选中 {gpu_value}")
    try:
        spec = inputspec.load(spec_path)
        receipt = observe(args.case, spec=spec, impl=args.impl, version=args.version,
                          backend=args.backend, host=args.host, port=args.port,
                          user=args.user, key_path=args.ssh_key,
                          remote_python=args.remote_python, remote_root=args.remote_root,
                          timeout=args.timeout, gpu=gpu_value, gpu_choice=gpu_choice,
                          output=args.output, keep=args.keep, log=log)
    except (evaluator.CaseError, inputspec.SpecError, OSError) as exc:
        print(f"观测没跑起来: {exc}", file=sys.stderr)
        return EXIT_INFRA

    summary = {"case": receipt["case_id"], "status": receipt["status"],
               "spec_sha256": receipt["spec"]["spec_sha256"],
               "impl": receipt["impl"]["sha256"][:12]}
    observation = receipt.get("observation") or {}
    summary["verdict"] = observation.get("verdict")
    summary["comparison"] = observation.get("comparison")
    if observation.get("error"):
        summary["error"] = observation["error"]["kind"]
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return EXIT_OK if receipt["status"] != "infra" else EXIT_INFRA


if __name__ == "__main__":
    raise SystemExit(main())
