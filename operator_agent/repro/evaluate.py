"""双版本评测的 CLI 入口。

    python -m operator_agent.repro.evaluate --case <export-dir> --fix <fixed.py>
    python -m operator_agent.repro.evaluate --case <case-dir> --backend ssh --host <ssh-host>

留出案例用密封目录：

    python -m operator_agent.repro.evaluate --case cases/<id>/agent \\
        --held-out-root ~/repro-held-out/<id> --key-file /path/to/key

退出码：0 = 判定为 reproduced；1 = 跑出了结论但不是 reproduced（单侧观测、未触发、
被静态守卫拒绝、flaky…），具体原因看回执的 `reason_code`；3 = 评测本身跑不起来
（环境、case 描述、密钥缺失）。三种分开，CI 里「没复现」和「没跑起来」才不会被混成
一件事。
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

from . import evaluator, held_out
from .infra import gpu as gpu_mod

EXIT_REPRODUCED = 0
EXIT_NOT_REPRODUCED = 1
EXIT_INFRA = 3


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--case", required=True, type=Path,
                        help="case 目录（开发案例里直接是材料目录；留出案例里是 Agent 可见目录）")
    parser.add_argument("--test", type=Path, default=None,
                        help="提交的测试文件。留出案例必填（它住在 Agent 侧，不在评测材料里）；"
                             "开发案例省略则用 case 描述里写的那一份")
    parser.add_argument("--fix", type=Path, default=None,
                        help="待评测的修复版文件。省略时使用 evaluator.json 的 versions.fix")
    parser.add_argument("--held-out-root", type=Path, default=None,
                        help="留出材料的密封目录（含 manifest.json 与 *.enc）")
    parser.add_argument("--key-file", type=Path, default=None,
                        help="密钥文件；不存在则读 REPRO_HELD_OUT_KEY。两者都没有就拒绝执行")
    parser.add_argument("--backend", choices=["local", "ssh"], default="local")
    parser.add_argument("--host", default="h20")
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--user", default=None)
    parser.add_argument("--ssh-key", default=None)
    # 默认用 H20 的**系统解释器**：2026-11-30 的 attention 标定就是它（torch 2.13.0+cu130 /
    # triton 3.7.1 / numpy 2.2.6）。`/data3/operator-work/.venv` 是插件跑核用的另一套
    # （torch 2.14），换过去就等于换了被记录的环境 —— 要换就显式传，并让回执里留下它。
    parser.add_argument("--remote-python", default="/usr/bin/python3")
    parser.add_argument("--remote-root", default="/data3/repro-eval")
    parser.add_argument("--gpu", default=os.environ.get("OPERATOR_AGENT_REQUIRED_GPU_UUID"),
                        help="CUDA_VISIBLE_DEVICES 的值（序号或 UUID）；`none` 表示不钉卡；"
                             "省略则按远端当时的空闲显存自动挑一张。卡的选择是执行事实，"
                             "不进规格")
    parser.add_argument("--repeats", type=int, default=None,
                        help="每个版本跑几轮；默认取 case 里的 repeats，最少 2")
    parser.add_argument("--timeout", type=float, default=1800.0,
                        help="单版本单轮的墙钟上限（秒）")
    parser.add_argument("--per-test-timeout", type=float, default=300.0)
    parser.add_argument("--max-attempts", type=int,
                        default=held_out.DEFAULT_MAX_ATTEMPTS)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--keep", action="store_true", help="保留绑定目录，便于人工核对")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    log = (lambda *a, **k: None) if args.quiet else (lambda message: print(message, flush=True))

    material_dir = args.case
    scratch = None
    case_sha = None
    try:
        if args.held_out_root:
            key = os.environ.get("REPRO_HELD_OUT_KEY", "")
            if args.key_file:
                if not args.key_file.exists():
                    print(f"密钥文件不存在: {args.key_file}", file=sys.stderr)
                    return EXIT_INFRA
                key = args.key_file.read_text(encoding="utf-8").strip()
            held_out.count_attempt(args.held_out_root, limit=args.max_attempts)
            scratch = Path(tempfile.mkdtemp(prefix="repro-material-"))
            files = held_out.unseal(args.held_out_root, scratch, key)
            material_dir = scratch
            # 密封清单逐文件记了明文摘要。`evaluator.json` 的那一条就是**这个 case 的
            # 身份** —— 留出案例没有导出回执，它的完整性由密封机制保证（解封时逐条核对过）。
            digests = {item["name"]: item["sha256"] for item in files}
            case_sha = digests.get("evaluator.json")
            submission = args.test
            if submission is None:
                # 留出案例里「提交物」必须来自 Agent 侧；材料里的那份是历史测试，不是提交物。
                candidate = args.case / "test_repro.py"
                submission = candidate if candidate.is_file() else None
            if case_sha is not None:
                # 冻结的留出案例**自带**回归测试（触发样本 + 通过对照）。提交物不是它的一部分，
                # 再交一份会和冻结内容打架 —— 那就以案例自带的为准。
                try:
                    frozen = bool(evaluator.load_case(material_dir).get("frozen_files"))
                except evaluator.CaseError:
                    frozen = False
                if frozen:
                    submission = None
            if submission is None and case_sha is None:
                print("留出案例必须用 --test 指出提交的测试（或把它放在 "
                      f"{args.case / 'test_repro.py'}）", file=sys.stderr)
                return EXIT_INFRA
        else:
            submission = args.test
        gpu_value, gpu_choice = gpu_mod.resolve(args.gpu, backend=args.backend,
                                                host=args.host, port=args.port,
                                                user=args.user, key_path=args.ssh_key)
        if gpu_choice == "auto":
            log(f"[gpu] 自动选中 {gpu_value}")
        receipt = evaluator.evaluate(
            material_dir, case_dir=args.case, submission_test=submission, fix_path=args.fix,
            backend=args.backend, host=args.host,
            port=args.port, user=args.user, key_path=args.ssh_key,
            remote_python=args.remote_python, remote_root=args.remote_root,
            repeats=args.repeats, timeout=args.timeout, gpu=gpu_value,
            gpu_choice=gpu_choice,
            per_test_timeout=args.per_test_timeout, output=args.output,
            keep=args.keep, log=log, expected_case_sha256=case_sha)
    except (evaluator.CaseError, held_out.HeldOutError, json.JSONDecodeError, OSError) as exc:
        print(f"评测输入不成立: {exc}", file=sys.stderr)
        return EXIT_INFRA
    finally:
        if scratch is not None:
            shutil.rmtree(scratch, ignore_errors=True)

    print(json.dumps({"case": receipt["case_id"], "verdict": receipt["verdict"],
                      "reason_code": receipt["reason_code"],
                      "reasons": receipt["reasons"]}, ensure_ascii=False, indent=2))
    if receipt["verdict"] == evaluator.REPRODUCED:
        return EXIT_REPRODUCED
    if receipt["verdict"] == evaluator.INFRA:
        return EXIT_INFRA
    return EXIT_NOT_REPRODUCED


if __name__ == "__main__":
    raise SystemExit(main())
