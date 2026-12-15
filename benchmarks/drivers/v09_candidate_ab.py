"""Same-budget single/dual candidate comparison from durable host receipts.

Cost viewing is always available. ``comparable_for_gain`` is stricter: distinct
runs must share seed, model, hardware, contract and budget, and must declare the
single/dual strategies they actually executed. GPU seconds remain unknown unless
a provider receipt supplies them; wall time is never relabeled as device time.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from operator_agent.execute.host_task_budget import HostTaskBudget
from operator_agent.execute.profile_budget import ProfileBudget


def _unique_json(rows):
    seen, out = set(), []
    for row in rows:
        key = json.dumps(row, sort_keys=True)
        if key not in seen:
            seen.add(key)
            out.append(row)
    return out


def summarize(run_dir, *, strategy='unknown'):
    run = Path(run_dir)
    contract = json.loads((run/'contract.json').read_text())
    contract_hash = contract['hash']
    budget = HostTaskBudget(run, contract_hash).snapshot()
    profiles = ProfileBudget(run).snapshot()
    records = budget['records']
    model = budget.get('model_budget') or {}
    calls = model.get('calls') or {}
    tokens = model.get('tokens') or {}
    output_tokens = tokens.get('api_output_tokens')
    verification_wall_s = sum(
        max(0.0, row.get('finished_epoch', 0) - row.get('reserved_epoch', 0))
        for row in records if type(row.get('finished_epoch')) in (int, float))
    profile_wall_s = sum(entry.get('wall_s') or 0 for entry in profiles['entries'])
    correct_hashes = {row['source_hash'] for row in records if row.get('full_l2_passed') is True}
    final = next((row for row in records if row.get('purpose') == 'final'), None)
    min_speedup = (contract.get('contract') or {}).get('min_speedup', 1.0)
    final_pass = bool(final and final.get('status') == 'completed'
                      and final.get('full_l2_passed') is True
                      and (min_speedup <= 1.0
                           or (final.get('performance') or {}).get('performance_verdict', {}).get('passed') is True))
    model_receipt = run/'host-model-budget.json'
    model_records = []
    if model_receipt.is_file():
        try:
            model_records = json.loads(model_receipt.read_text()).get('records') or []
        except (OSError, ValueError, AttributeError):
            model_records = []
    model_identities = _unique_json([
        dict(provider=row.get('provider'), model=row.get('model'))
        for row in model_records if isinstance(row, dict)])
    hardware_identities = _unique_json([
        dict(gpu_uuid=perf.get('gpu_uuid'), selected_gpu=perf.get('selected_gpu'),
             hw_name=perf.get('hw_name'), torch=perf.get('torch_version'),
             triton=perf.get('triton_version'), cuda=perf.get('cuda_version'))
        for row in records if isinstance((perf := row.get('performance')), dict)])
    seed = budget.get('seed') or {}
    return dict(
        run_dir=str(run.resolve()), task_id=budget['task_id'], strategy=strategy,
        contract_hash=contract_hash, policy_hash=budget['policy_hash'], limits=budget['limits'],
        seed_source_hash=seed.get('source_hash') or (records[0]['source_hash'] if records else None),
        model_identities=model_identities, hardware_identities=hardware_identities,
        phase=budget['phase'],
        # 「要不要花掉预留终评额度」的两格：**读不到就是未确立（null），不是 False**。
        # 老 run / legacy 目录没有 host 账，那和「判过、结论是不推荐」是两件事；
        # 早先这里是 `budget['…']`，于是「没这一格」被报成 KeyError —— 一次可解释的
        # 未确立变成了一次事故。
        final_recommended=budget.get('final_recommended'),
        final_recommendation_reason=budget.get('final_recommendation_reason'),
        final_pass_tasks=int(final_pass), final_pass_rate=float(final_pass),
        formal_delivery=budget['formal_delivery'],
        correct_candidates=len(correct_hashes),
        correct_measurements=sum(row.get('full_l2_passed') is True for row in records),
        duplicate_measurements=sum(row.get('full_l2_passed') is True for row in records)-len(correct_hashes),
        eligible_candidates=sum(row.get('full_l2_passed') is True
                                and (row.get('performance') or {}).get('measurement_validity') == 'valid'
                                for row in records),
        verification_dispatches=len(records), verification_wall_s=verification_wall_s,
        profile_count=len(profiles['entries']), profile_wall_s=profile_wall_s,
        model_calls=calls.get('reserved'), model_output_tokens=output_tokens,
        ptx_duplicates=budget.get('ptx_duplicates') or [],
        gpu_seconds=None, gpu_seconds_reason='no provider GPU-time receipt is bound to this run')


def compare(single_dir, dual_dir, *, single_strategy='unknown', dual_strategy='unknown'):
    single = summarize(single_dir, strategy=single_strategy)
    dual = summarize(dual_dir, strategy=dual_strategy)
    reasons = []
    same_contract = single['contract_hash'] == dual['contract_hash']
    same_budget = single['limits'] == dual['limits']
    if not same_contract:
        reasons.append('contract_mismatch')
    if not same_budget:
        reasons.append('budget_mismatch')
    if single['task_id'] == dual['task_id'] or single['run_dir'] == dual['run_dir']:
        reasons.append('same_run')
    if not single['seed_source_hash'] or single['seed_source_hash'] != dual['seed_source_hash']:
        reasons.append('seed_missing_or_mismatch')
    if not single['model_identities'] or single['model_identities'] != dual['model_identities']:
        reasons.append('model_missing_or_mismatch')
    if not single['hardware_identities'] or single['hardware_identities'] != dual['hardware_identities']:
        reasons.append('hardware_missing_or_mismatch')
    if (single_strategy, dual_strategy) != ('single', 'dual'):
        reasons.append('strategies_not_declared')
    if not single['verification_dispatches'] or not dual['verification_dispatches']:
        reasons.append('empty_arm')
    return dict(
        schema='operator-v09-candidate-ab-v1', ok=True,
        comparable_for_gain=not reasons, reasons=reasons,
        same_contract=same_contract, same_budget=same_budget,
        primary_metric='independent_final_pass_task_rate',
        single=single, dual=dual,
        delta=dict(
            final_pass_rate=dual['final_pass_rate']-single['final_pass_rate'],
            correct_candidates=dual['correct_candidates']-single['correct_candidates'],
            eligible_candidates=dual['eligible_candidates']-single['eligible_candidates'],
            verification_wall_s=dual['verification_wall_s']-single['verification_wall_s'],
            profile_wall_s=dual['profile_wall_s']-single['profile_wall_s'],
            model_output_tokens=(dual['model_output_tokens']-single['model_output_tokens']
                                 if type(dual['model_output_tokens']) in (int, float)
                                 and type(single['model_output_tokens']) in (int, float) else None)),
        note='Cost deltas are descriptive; gain claims require comparable_for_gain=true. '
             'GPU seconds require provider receipts.')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--single', required=True)
    parser.add_argument('--dual', required=True)
    parser.add_argument('--single-strategy', choices=('single', 'unknown'), default='unknown')
    parser.add_argument('--dual-strategy', choices=('dual', 'unknown'), default='unknown')
    parser.add_argument('--out', required=True)
    args = parser.parse_args(argv)
    result = compare(args.single, args.dual, single_strategy=args.single_strategy,
                     dual_strategy=args.dual_strategy)
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(dict(ok=result['ok'], comparable_for_gain=result['comparable_for_gain'],
                          reasons=result['reasons'], delta=result['delta']), ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
