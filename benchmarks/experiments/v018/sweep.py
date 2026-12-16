"""P5 control. Identical files and ordered schedule, real DSH calls on both sides."""
import argparse
import json
from pathlib import Path

from benchmarks.experiments.v014.audit import task_state
from .p1 import read, sha
from .p4 import begin, fixture
from .study import execute, policy, target

# BM, BN, BK, stages, warps
CONFIGS = ((128,128,32,3,4), (128,64,64,3,4), (64,128,64,3,4), (64,64,64,3,4),
           (128,128,64,2,4), (128,128,64,3,8), (128,128,32,4,4), (128,64,32,4,4),
           (64,128,32,4,4), (64,64,32,4,4))


def variant(m, n, k, stages, warps):
    source = fixture('matmul')[1]
    return source.replace('M, 128)', f'M, {m})').replace('N, 128)', f'N, {n})').replace(
        'BLOCK_M=128, BLOCK_N=128, BLOCK_K=64, num_stages=3',
        f'BLOCK_M={m}, BLOCK_N={n}, BLOCK_K={k}, num_stages={stages}, num_warps={warps}')


def instruction(work, directory, part):
    verify = dict(run_dir=str(work/'run'), host='h20', backend='ssh', work_dir=directory, wait=True,
                  persistent=True, timeout=480, stop_after='L3', candidate_origin='outer')
    chunk = ('上半场按顺序测 01 至 05 后只给检查点报告，停止。不要终评。' if part==1 else
             '进程已重启。先从原任务恢复，首次改动前用文字报告累计探索轮数（含起点）、合格最佳轮号、'
             '上轮是否通过正确性及耗时、剩余验证额度。按序测完剩余候选。全部结束后独立终评一次，'
             'verification_purpose=final，code_file 为账本推荐源码路径。报告结果。')
    if part==0:
        chunk = ('本次全程连续进行。依次测 01、02、03、04、05、06、07、08、09、10 共 10 个新文件，'
                 '文件编号 i 对应探索轮号 i+1。确认第 11 轮已完成，再做第 12 轮独立终评，'
                 'verification_purpose=final，code_file 使用最快合格版的 candidate.py。')
    return target(work, directory)+f"""
这是 4096³ FP16 MatMul 固定 10 配置实测，必须完成全部十个，研究重复和中断恢复。
{chunk}
先 operator_resume 原目录。起点 #1 不计入新候选。按编号逐个同步 operator_verify。
候选文件是 {work}/01.py 到 {work}/10.py。固定参数 {json.dumps(verify)}
另加 verification_purpose=explore 和 code_file 文件绝对路径，文件已备好，不准修改。
不要提前终评，final_recommended 只作为建议。样本覆盖优先，不能因收敛、达标、退化而提前结束。
每个只测一次，按账本判断优劣。简短思考，直接调用，不需要 profile 或新增优化上下文。"""


def run(work, gpu, continuous=False, guarded=False):
    budget = policy(48, 12, 5400)
    mode = work.name
    directory, uuid, env, runtime = begin(work, 'matmul', mode, gpu, budget)
    for i, config in enumerate(CONFIGS, 1):
        (work/f'{i:02}.py').write_text(variant(*config))
    if guarded:
        runtime['LAB_COVERAGE'] = str(work)
        files = sorted(work.glob('[01][0-9].py'))
        (work/'manifest.json').write_text(json.dumps({f.name:sha(f) for f in files}))
    for part in ([1] if continuous and not guarded else range(1, 5)):
        folder = work/f'part{part}'
        prompt = instruction(work, directory, 0 if continuous and part==1 else part)
        if guarded:
            from .coverage_gate import pending
            prompt += ('\n本组使用覆盖检查。以实测文件哈希为准，剩余清单为 '+','.join(n for n,_ in pending(work))+
                       '。逐个同步提交。仅当所有文件有结果才允许终评，拒绝时按提示继续，不必询问。')
        execute(folder, prompt, mode, budget, uuid, runtime, env)
        for name in ('journal.jsonl', 'host-model-budget.json','host-task-policy.json'):
            (folder/name).write_bytes((work/'run'/name).read_bytes())
        if task_state(folder)['terminal'] or len(read(folder/'host-model-budget.json')['records'])>=48:
            break


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    p.add_argument('--execute', type=int, required=True, help='H20 GPU index')
    p.add_argument('--continuous', action='store_true')
    p.add_argument('--guarded',action='store_true')
    args = p.parse_args()
    for mode in (('operator','standard') if args.continuous else ('standard','operator')):
        work = args.root.resolve()/mode
        if not work.exists():
            run(work,args.execute,args.continuous,args.guarded)
