"""Recompute a compact, path-free SwiGLU receipt from general worker evidence."""
import argparse
import hashlib
import json
from pathlib import Path

from operator_agent.decide.bench_cases import SWIGLU_SAMPLES


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def verified_candidate(path):
    folder = path.parent
    seal = json.loads((folder/'complete.json').read_bytes())
    files = seal['files_sha256']
    require(seal['evidence_complete'] and {'result.json','candidate.py'} <= files.keys(), 'Incomplete seal')
    for name, digest in files.items():
        member = (folder/name).resolve()
        require(member.is_relative_to(folder.resolve()) and sha(member) == digest, 'Changed evidence')
    data = json.loads((folder/'result.json').read_bytes())
    binding = data['binding']
    require(path.name == 'candidate.py' and seal['binding'] == binding
            and binding['source_hash'] == sha(path) and data['implementation_stable'], 'Binding drift')
    return data


def task_state(run):
    rows = map(json.loads,(run/'journal.jsonl').read_text().splitlines())
    states = [e['budget']['host_task'] for e in rows if 'host_task' in e.get('budget',{})]
    require(bool(states), 'No host budget')
    return states[-1]


def final_source(run):
    state = task_state(run)
    final = state['records'][-1]
    require(state['phase'] == 'final_complete' and final['purpose'] == 'final'
            and final['status'] == 'completed' and final['full_l2_passed'], 'No successful final L2')
    source = run/f"verify-{final['id']}"/'candidate.py'
    data = verified_candidate(source)
    require(final['source_hash'] == data['binding']['source_hash'] and
            state['final_selection']['actual_source'] == final['source_hash'] and
            any(r['purpose']=='explore' and r['source_hash']==final['source_hash']
                and r['full_l2_passed'] for r in state['records'][:-1]), 'No matching exploration')
    return source


def review(run, check=False):
    state = task_state(run)
    if not check:
        final_source(run)
    records = state['records']
    require([r['purpose'] for r in records] == (['explore'] if check else ['explore','final']),
            'Unexpected number or order of verifications')
    rounds = []
    for record in records:
        source = run/f"verify-{record['id']}"/'candidate.py'
        data = verified_candidate(source)
        binding = data['binding']
        require(record['full_l2_passed'] and record['status']=='completed'
                and record['source_hash']==binding['source_hash'] and binding['tool_version'] in (32, 33)
                and binding['contract_hash']==data['contract']['hash']
                and record['gpu_lease_key']=='h20|'+binding['pinned_target']['gpu'], 'Receipt drift')
        contract = data['contract']['contract']
        require(contract['tolerance']==dict(atol=0,rtol=0,rho=1), 'Wrong numerical gate')
        inputs = {c['case_id']:c['inputs']['capture_sha256'] for c in contract['correctness_suite']['cases']}
        rows = data['verdicts'][1]['metrics']['correctness']['cases']
        outputs = {}
        for row in rows:
            name = row['case_id']
            require(row['pattern']=='captured' and row['verdict']=='passed'
                    and row['determinism']=='passed', 'Incorrect case')
            for k in ('metrics','repeat_metrics'):
                m = row[k]
                require(m['input_fidelity_verified'] and m['coverage']==1 and m['bad_elements']==0
                        and m['max_error']==0 and m['reference_nonfinite']==0
                        and m['compared_elements']==SWIGLU_SAMPLES[name][1]*6144
                        and m['input_fidelity']['tensor_devices']==dict(gate='cuda:0',up='cuda:0')
                        and m['output_digest']==row['metrics']['output_digest'], 'Unverified tensor')
            outputs[name] = row['metrics']['output_digest']
        require(len(rows)==6 and inputs.keys()==outputs.keys()==SWIGLU_SAMPLES.keys(), 'Incomplete suite')
        summary = dict(levels=data['levels'], source=sha(source), contract=binding['contract_hash'],
                       gpu=binding['pinned_target']['gpu'], env=binding['environment'],
                       purpose=record['purpose'], inputs=inputs, outputs=outputs)
        if not check:
            m = data['verdicts'][2]['metrics']
            require(m['inputs_identity']=='exact_bytes' and m['baseline_type']=='pytorch_eager',
                    'Invalid timing inputs')
            summary['benchmark'] = {k:m[k] for k in ('baseline_time_ms','median_time_ms',
                'speedup_vs_baseline','measurement_validity','measurement_can_gate',
                'measurement_can_persist','candidate_peak_memory_bytes','baseline_peak_memory_bytes',
                'launch_floor_us','dispersion_max_over_median')}
        rounds.append(summary)
    return rounds


def audit(root):
    result = {}
    for arm in ('fixed32','dsh32'):
        main = root/arm/'session/run'
        explore, final = review(main)
        holdout, = review(root/(arm+'-check')/'session/run', True)
        require(explore['contract']==final['contract']!=holdout['contract'] and
                explore['outputs']==final['outputs'] and
                set(final['inputs'].values()).isdisjoint(holdout['inputs'].values()), 'Holdout leak')
        for k in ('gpu','source','env'):
            require(explore[k]==final[k]==holdout[k], 'Run identity drift')
        result[arm] = dict(explore=explore, final=final, holdout=holdout)
    for stage in ('final','holdout'):
        for k in ('inputs','outputs','env','gpu','contract'):
            require(result['fixed32'][stage][k]==result['dsh32'][stage][k], 'Arm mismatch')
    ledger = json.loads((root/'dsh32/session/run/host-model-budget.json').read_bytes())
    events = [json.loads(line) for line in (root/'dsh32/events').read_text().splitlines()]
    result['session'] = dict(calls=[r['tool'] for r in events if r['type']=='tool_call'],
                            steps=sum(r.get('phase')=='step_start' for r in events),
                            budget=ledger['limits'], model_records=[r['status'] for r in ledger['records']])
    require(result['session']['calls']==['mcp__operator__operator_'+name
            for name in ('prepare','context','verify','verify')], 'Unexpected DSH sequence')
    require(ledger['contract_hash']==result['dsh32']['final']['contract']
            and len(ledger['records'])<=ledger['limits']['max_model_calls']
            and len(ledger['records'])==result['session']['steps']-1
            and all(r['status']=='answered' for r in ledger['records']), 'Model budget drift')
    require(any(r.get('phase')=='turn_end' for r in events), 'Unfinished DSH session')
    fresh = json.loads((root/'fresh/fresh.json').read_bytes())
    require({k.removesuffix('.bf16'): v['sha256'] for k,v in fresh.items()} ==
            result['dsh32']['holdout']['inputs'], 'Unbound holdout')
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    print(json.dumps(audit(p.parse_args().root),indent=2,allow_nan=False))
