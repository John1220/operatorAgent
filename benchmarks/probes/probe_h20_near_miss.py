"""真机复核: 近失资产在**真机**上绑得住观测栈, 族名声明也拿得到那张卡的行

mock 证明不了什么 —— 评审 P2 那条「mock 的 FP32 失败源码会进 SSH 的 FP16 上下文」
要在**真机**上才算数: 真机上的后端身份是 `ssh`, 精度与数值语义指纹都在, mock 的记录
不该被取到; 而「观测到的型号」也只有真机才有 —— 声明给的是**族名** ("nvidia_gpu")
时, 生成侧的结构约束清单靠它认出卡表里该用哪一行 (第三片那个缺口在族名声明下原样
还在: 生成侧看不见 smem 上界, 检查侧却按探测到的型号看得见)。

本探针量三件事:
1. **真机上的一次失败被记成什么**: 后端身份 / 精度 / 数值语义 / 稳定任务 ID / 形状;
2. **同题的近失资产取得到** (scope=task) 且**只取到真机那一份** (mock 的不进);
3. **族名声明在真机上拿到了那张卡的行** (smem 上界等结构约束不再是缺席)。

跑法 (需要能连到 GPU 机; 一次 L2 比对 + 一次上下文装配, 不烧卡):
    python3 benchmarks/probes/probe_h20_near_miss.py --host h20

⚠️ 本脚本**不打印**远端的 error_log 原文与工作目录 (远程 traceback 必然带那台机器的
路径与用户名): 只打印断言结果与指纹。失败语料写在**临时目录**里, 不碰仓库的语料。
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from operator_agent.core._harness_controls import enable_for_harness
enable_for_harness()

os.environ.setdefault("OPERATOR_AGENT_LOG_DIR", "off")
os.environ.setdefault("OPERATOR_AGENT_KERNEL_DB", "off")

import numpy as np  # noqa: E402,F401 — 远端核在 numpy 上跑, 本地只读回执 (导入只为早失败)

#: 声明给的是**族名**: 卡表按具体型号分行 ⇒ 族名没有对应行, 生成侧只拿得到声明里
#: 有的那两样 (warp / 向量宽), smem 上界**缺席** —— 真机上探测到型号才补得上。
DECLARATION = dict(operator="matmul", precision="fp32", dsl="python",
                    hardware="nvidia_gpu", min_speedup=0.5,
                    request="把 64x64x64 的 fp32 矩阵乘法写成算子",
                    shapes=[[64, 64, 64]])
WRONG = "def kernel(A, B):\n    return (A @ B) * 0.9\n"
MOCK_ONLY = "def kernel(A, B):\n    return (A @ B) * 0.8\n"


def _checks(results):
    ok = True
    for name, passed, detail in results:
        print("[%s] %s%s" % ("PASS" if passed else "FAIL", name,
                             (" — " + detail) if detail else ""))
        ok = ok and passed
    return ok


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--host", default="h20")
    parser.add_argument("--work-dir", default="/root/operator-agent-h20-probe")
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--gpu", default="2")
    parser.add_argument("--gpu-uuid", default="")
    parser.add_argument("--gpu-name", default="NVIDIA H20")
    args = parser.parse_args(argv)

    root = Path(tempfile.mkdtemp(prefix="h20-near-miss-"))
    corpus = root / "failure_db.jsonl"
    os.environ["OPERATOR_AGENT_FAILURE_DB"] = str(corpus)
    if args.gpu_uuid:
        os.environ["OPERATOR_AGENT_REQUIRED_GPU"] = str(args.gpu)
        os.environ["OPERATOR_AGENT_REQUIRED_GPU_UUID"] = args.gpu_uuid
        os.environ["OPERATOR_AGENT_REQUIRED_GPU_NAME"] = args.gpu_name

    from operator_agent.app import hitl_tools as ht
    from operator_agent.core import kernel_db as kdb
    from operator_agent.core.contract import freeze_from_task
    from operator_agent.core.run_contract import stable_task_id
    from operator_agent.generate import host_context

    run = root / "run"
    ht.prepare(DECLARATION, run, host_budget=dict(
        wall_clock_s=1800, max_verifications=4, max_model_calls=1,
        max_output_tokens_per_call=8192, total_output_token_reservations=8192))
    response = ht.verify(run, WRONG, backend="ssh", host=args.host,
                          work_dir=args.work_dir, timeout=args.timeout,
                          stop_after="L2", verification_purpose="explore")

    task = ht.build_task(DECLARATION)
    contract = freeze_from_task(task)
    task_id = stable_task_id(run)
    db = kdb.failure_db()
    records = [r for r in db.list_all() if r.source]
    machine = [r for r in records if r.backend == "ssh"]

    # 另记一条 **mock** 的失败 (同一任务、同一形状): 它不该出现在真机上下文里。
    kdb.record_verification_failure(
        db, task_id=task_id, kernel_type="matmul", hardware="nvidia_gpu",
        dsl="python", level="L2", error_text="最大误差 3.1e-3 > 门限 2e-3",
        route_kind="numeric", shape_key="A=64x64|B=64x64", source=MOCK_ONLY,
        source_hash=hashlib.sha256(MOCK_ONLY.encode("utf-8")).hexdigest(),
        backend="mock", precision="fp32")

    context = host_context.build_host_context(
        task, contract, backend="ssh", phase="repair", source=WRONG,
        verification=response, task_id=task_id,
        observed_hardware="NVIDIA H20")
    materials = (context.get("materials") or {}).get("near_miss") or {}
    items = materials.get("items") or []
    constraints = context["authoritative"]["hardware_constraints"]

    results = [
        ("真机上的一次失败被判死", response.get("passed") is False,
         "levels=%s" % (response.get("levels"),)),
        ("记录带真机后端身份", len(machine) == 1,
         "backend=%s precision=%s" % (machine[0].backend if machine else "-",
                                     machine[0].precision if machine else "-")),
        ("记录带数值语义指纹", bool(machine and machine[0].semantics_id),
         machine[0].semantics_id[:12] if machine else "-"),
        ("任务身份是 run.json 里那个", bool(machine and machine[0].task_id == task_id),
         "task_id=%s" % task_id),
        ("失败归到失败的那一组", bool(machine and machine[0].shape_key),
         "shape=%s" % (machine[0].shape_key if machine else "-")),
        ("同题取得到近失资产", len(items) == 1,
         "items=%d" % len(items)),
        ("mock 那份不进真机上下文",
         bool(items) and items[0].get("backend") == "ssh",
         "backend=%s" % (items[0].get("backend") if items else "-")),
        ("族名声明拿到了那张卡的行", constraints.get("card") == "h20",
         "card=%s source=%s" % (constraints.get("card"), constraints.get("source"))),
        ("结构约束不再是缺席", constraints["values"].get("shared_mem_kb") is not None,
         "shared_mem_kb=%s" % constraints["values"].get("shared_mem_kb")),
        ("出处跟着值走", constraints.get("provenance", "").startswith("flash-attention"),
         "provenance=%s" % str(constraints.get("provenance"))[:40]),
    ]
    ok = _checks(results)
    shutil.rmtree(root, ignore_errors=True)
    print("结论:", "全绿" if ok else "有红项")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
