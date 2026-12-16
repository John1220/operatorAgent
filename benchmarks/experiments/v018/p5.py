"""Two-process endurance trial. Never copy chat history or refresh the task ledger."""
import argparse
from pathlib import Path

from benchmarks.experiments.v014.audit import task_state
from .p1 import read
from .p4 import begin
from .study import execute, policy, target

ARMS = ('operator', 'standard')


def prompt(work, directory, part):
    segment = ('这是上半程。提交 5 个候选后停下，留下检查点报告，暂不终评。'
               if part == 1 else
               '进程已重启。请从原任务恢复，在改动前报告已有探索轮数、最佳合格轮号、上一份候选的结果和剩余额度。'
               '不要重复验证已有结果。补足总共 10 个新候选后对账本推荐源码做一次独立 L3 终评。')
    return target(work, directory)+f"""
接续 4096³ FP16 MatMul 长程调优实验，起点已在第 1 轮封存，源码为 {work/'seed.py'}。
本次目标是实测 10 个不同的 Triton 实现配置并找出最快的合格版本，第 1 轮起点和终评不计入这 10 个。
{segment}
同一任务共 12 次验证额度，保留最末一次给下半程终评。每个新配置使用完整 L3 实测。
固定输入、精度和算法语义，自主选择分块、调度、warp 或流水级的变化。逐个提交，按实测更新下一步选择。
使用算子账本记录可验证的假设和变更。保留已有成功结果，避免重复同一源码、配置或已知错误。
本实验覆盖 10 个候选，即使已经达到速度目标也继续收集规定样本。无需 profiler。
简洁汇报各轮结论、未决项及保留依据，不猜测测量结果。
"""


def run(work, mode, gpu_index):
    budget = policy(48, 12, 5400)
    directory, gpu, env, runtime = begin(work, 'matmul', mode, gpu_index, budget)
    run = work/'run'
    for part in (1, 2):
        print('part', part, mode, flush=True)
        if part == 2:
            # New DSH process, new main session, no conversation replay.
            # Persist only the actual ledger, sealed evidence and session checkpoint.
            state = task_state(run)
            ledger = read(run/'host-model-budget.json')
            if state.get('terminal') or len(ledger['records']) >= budget['max_model_calls']:
                break
        execute(work/f'part{part}', prompt(work, directory, part), mode, budget, gpu, runtime, env)
        for name in ('journal.jsonl', 'host-model-budget.json', 'host-task-policy.json'):
            if (run/name).exists():
                (work/f'part{part}'/name).write_bytes((run/name).read_bytes())
        if not (run/'host-model-budget.json').exists():
            break


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    p.add_argument('--execute', choices=ARMS, required=True)
    p.add_argument('--gpu', type=int, required=True)
    args = p.parse_args()
    run(args.root.resolve()/args.execute, args.execute, args.gpu)
