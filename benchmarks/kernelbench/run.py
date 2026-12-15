"""Mini-5. Default mode validates all contracts without SSH or inference."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

from benchmarks.delivery.kb19_compact import preview
from benchmarks.experiments.v014.audit import sha
from operator_agent.app.mcp_server import _call_tool
from . import model, remote

ROOT = Path(__file__).resolve().parents[2]
SHAPES = {19: [4096, 4096], 23: [32, 393216], 24: [32, 393216]}


class BudgetExhausted(RuntimeError):
    pass


class Ledger:
    def __init__(self, total, per_task):
        self.total = total
        self.per_task = per_task
        self.used = self.current = self.reserved = 0

    @property
    def remaining(self):
        return min(self.total - self.used, self.per_task - self.current)

    def settle(self, work, rows):
        steps = [e.get('usage') for e in rows if e.get('phase') == 'step_end']
        request = work/'request.json'
        usage = steps[0] if len(steps) == 1 and isinstance(steps[0], dict) else {}
        count = usage.get('totalTokens', 0)
        keys = ('inputTokens', 'outputTokens', 'cacheReadTokens', 'cacheWriteTokens')
        valid = (request.exists() and type(count) is int and count > 0
                 and all(type(usage.get(k, 0)) is int and usage.get(k, 0) >= 0 for k in keys)
                 and count == sum(usage.get(k, 0) for k in keys))
        if not valid:
            count = 0
            if request.exists():
                try:
                    count = json.loads(request.read_text())['bound']
                    if type(count) is not int or count <= 0:
                        raise ValueError('Invalid reservation')
                except (OSError, ValueError, KeyError, TypeError):
                    count = self.remaining
            self.reserved += count
        overspend = count > self.remaining
        self.used += count
        self.current += count
        (work/'usage.json').write_text(json.dumps(dict(charged=count, confirmed=valid, steps=steps)))
        if overspend:
            self.total = self.used
            raise RuntimeError('Measured usage exceeded reservation')
        if not valid:
            raise RuntimeError('Missing or invalid model receipt. Check request.json and stderr')


def call(work, action, **args):
    reply = _call_tool('operator_'+action, dict(run_dir=str(work/'run'), **args))
    body = json.loads(reply['content'][0]['text'])
    if reply.get('isError') or body.get('error'):
        raise RuntimeError(body.get('error', 'MCP error'))
    return preview(body)


def prepare(work, row, args):
    i = int(row['id'])
    op = row['possible_op']
    shape = SHAPES.get(i, json.loads(row['shape']))
    problem = args.kernelbench/'KernelBench/level1'/(row['problem']+'.py')
    if sha(problem) != row['sha256']:
        raise ValueError('Upstream problem changed')
    (work/'problem.py').write_bytes(problem.read_bytes())
    calls = args.max_repairs + 1
    call(work, 'prepare', operator=op, request=op+' fp32', precision='fp32', hardware='h20',
         dsl='triton', shapes=[shape], min_speedup=1, required_caps=['real_device'],
         host_budget=dict(wall_clock_s=1200, max_verifications=calls+1, max_model_calls=calls,
                          max_output_tokens_per_call=args.max_output,
                          total_output_token_reservations=calls*args.max_output))
    ctx = call(work, 'context', phase='generate', backend='ssh')['context']
    return (f'KernelBench #{i} {op} FP32 H20. Keep reasoning brief. Pick a simple correct solution immediately. Return ONLY Python source for a standalone Triton '
            'kernel. No tools, library implementations, TF32 or historical solutions. Support arbitrary '
            'strides and tails. Use stable last-axis reductions for softmax and log_softmax. '
            f'Original shape {row["shape"]}. Contract: '+json.dumps(ctx['authoritative'], ensure_ascii=False))


def develop(work, args, prompt, propose, verify):
    feedback = ''
    seen = set()
    for index in range(args.max_repairs+1):
        code = propose(index, prompt+feedback)
        if code in seen:
            return dict(status='duplicate')
        seen.add(code)
        result = verify(code=code, verification_purpose='explore')
        if result['levels'].get('L2') is True:
            path = work/'run'/f'verify-{index+1}'/'candidate.py'
            if path.read_bytes() != code.encode():
                raise ValueError('Exploration source changed')
            final = verify(code_file=str(path), verification_purpose='final')
            if final['levels'].get('L2') is True and final.get('source_hash') != hashlib.sha256(code.encode()).hexdigest():
                return dict(status='final_source_mismatch', repairs=index)
            return dict(status='verified' if final['levels'].get('L2') is True else 'final_failed',
                        repairs=index)
        feedback = '\nCorrect the previous code:\n'+code+'\nEvidence: '+json.dumps(
            result.get('verdicts', []), ensure_ascii=False)[:4000]
    return dict(status='verification_failed', repairs=args.max_repairs)


def task(work, row, args, ledger, conf):
    os.environ.update(OPERATOR_AGENT_WORKFLOW='host', OPERATOR_AGENT_OUTPUT_DIR=str(work/'output'),
                      OPERATOR_AGENT_KERNEL_DB=str(work/'kernel_db.jsonl'),
                      OPERATOR_AGENT_FAILURE_DB=str(work/'failure_db.jsonl'))
    if args.execute and ledger.remaining < args.max_output + 1024:
        return dict(status='budget_exhausted')
    if args.execute:
        directory, gpu = remote.setup(args.host, work)
    prompt = prepare(work, row, args)
    if not args.execute:
        return dict(status='prepared')

    def propose(index, text):
        if ledger.remaining < len(text.encode()) + args.max_output + 1024:
            raise BudgetExhausted('Insufficient token budget')
        return model.generate(args, conf, work/f'call-{index}', text, ledger.remaining, ledger)

    def verify(**params):
        return call(work, 'verify', backend='ssh', host=args.host, work_dir=directory,
                    persistent=True, timeout=300, candidate_origin='outer', **params)

    result = develop(work, args, prompt, propose, verify)
    if result['status'] == 'verified':
        result.update(remote.score(args, work, directory, gpu))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tasks', default='1,8,19,23,24')
    parser.add_argument('--kernelbench', type=Path, default=ROOT.parent/'AI-infra-notes/labs/KernelBench')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--host', default='h20')
    parser.add_argument('--provider', default='scnet')
    parser.add_argument('--profile', type=Path, default=Path.home()/'.dsh/profiles/desktop/cordis.patch.yml')
    parser.add_argument('--model', default='DeepSeek-V4.1-Flash-1017-Event')
    parser.add_argument('--reasoning-effort', choices=['low','medium','high','xhigh'], default='low')
    parser.add_argument('--max-output', type=int, default=32768)
    parser.add_argument('--max-repairs', type=int, choices=range(3), default=2)
    parser.add_argument('--token-budget', type=int, default=0)
    parser.add_argument('--task-budget', type=int, default=100000)
    parser.add_argument('--check-profile', action='store_true')
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    tasks = args.tasks.split(',')
    if len(set(tasks)) != len(tasks) or not set(tasks) <= {'1','8','19','23','24'}:
        parser.error('Expected distinct Mini-5 IDs')
    if args.max_output <= 0 or (args.execute and min(args.token_budget,args.task_budget) <= 0):
        parser.error('Execution needs positive budgets')
    if subprocess.check_output(['git','rev-parse','HEAD'], cwd=args.kernelbench, text=True).strip() != remote.REV:
        parser.error('KernelBench revision mismatch')
    if subprocess.check_output(['git','status','--porcelain','--','src'], cwd=args.kernelbench):
        parser.error('KernelBench src has local changes')
    with (ROOT/'docs/benchmark/kernelbench-l1.csv').open() as f:
        rows = {r['id']: r for r in csv.DictReader(f)}
    conf = model.settings(args) if args.execute or args.check_profile else None
    out = args.output.resolve()
    out.mkdir(mode=0o700, parents=True)
    (out/'config.json').write_text(json.dumps(vars(args), default=str, indent=2))
    ledger = Ledger(args.token_budget, args.task_budget)
    results = {}
    for i in tasks:
        ledger.current = 0
        work = out/i
        work.mkdir()
        try:
            result = task(work, rows[i], args, ledger, conf)
        except model.OutputLimit:
            result = dict(status='output_limit')
        except BudgetExhausted:
            result = dict(status='budget_exhausted')
        except Exception as exc:
            (work/'failure.log').write_text(traceback.format_exc())
            result = dict(status='error', reason=type(exc).__name__)
        results[i] = dict(**result, tokens=ledger.current)
        print(i, results[i], flush=True)
        (out/'summary.json').write_text(json.dumps(dict(tasks=results, charged=ledger.used,
            confirmed=ledger.used-ledger.reserved, unconfirmed_reserved=ledger.reserved,
            remaining=args.token_budget-ledger.used, planned=len(tasks),
            passed=sum(r['status']=='passed' for r in results.values())), indent=2))
    return int(any(r['status'] not in ('prepared','passed') for r in results.values()))


if __name__ == '__main__':
    sys.exit(main())
