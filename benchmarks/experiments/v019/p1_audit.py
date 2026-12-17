"""Read sealed P1 records and emit only the evidence needed to reproduce the decisions."""
from decimal import Decimal
from itertools import combinations

from benchmarks.experiments.v014.audit import sha, task_state
from benchmarks.experiments.v018 import results
from benchmarks.experiments.v018.p1 import read, require
from operator_agent.core.contract import load_dict
from operator_agent.decide.noise_preflight import run_preflight
from operator_agent.decide.reference_contract import ATTENTION_PY312, validate_receipt
from operator_agent.execute import host_task_budget as host
from .decision import change
from .p1 import DOCS, ORDER, plan


def preflight(work, setup, expected):
    run = work / 'run'
    windows = [read(p) for p in sorted(work.glob('window-*.json'))]
    band = host._noise_band(run)
    require(1 <= len(windows) <= 3 and not any(w['action'] == 'start' for w in windows[:-1])
            and windows[-1] == read(run / 'preflight.json') and band['source'] == 'preflight'
            and band['gpu_uuid'] == setup['gpu'] and band['identity']['source_hash'] == expected['seed']
            and band['identity']['shape'] == expected['shape'], 'Preflight binding failed')
    samples = windows[-1]['costs_ms']
    require(len(samples) == 5, 'Incomplete preflight')
    replay = run_preflight(iter(samples).__next__, reps=5, planned_effect_pct=5.)
    require(replay['action'] == 'start' and replay['effective_band_pct'] == band['pct'],
            'Preflight noise band changed')
    return band, [dict(action=w['action'], samples_ms=w['costs_ms']) for w in windows]


def inspect_round(run, row, record, contract, fixture):
    result = read(run / f"verify-{row['verification_round']}" / 'result.json')
    verdicts = {v['level']: v for v in result['verdicts']}
    primary = verdicts['L2']['metrics']
    cases = primary['correctness']['cases']
    fidelity, = primary['input_fidelity_readings']
    require(row['device'] and not row['cache'] and row['suite'] == fixture['suite']
            and row['levels']['L1'] and row['n'] == row['verification_round']
            and record['finished_after_deadline'] is False and record.get('accepted_by_supervisor') is not False
            and sorted(c['case_id'] for c in cases) == sorted(fixture['cases'])
            and fidelity['input_fidelity_verified'] and primary['compared_elements'] > 0
            and primary['bad_elements'] == 0 and not primary.get('reference_identity_unknown'),
            'Unverified primary, suite or round')
    reference = contract.reference_contract
    expected_type = 'pytorch_sdpa' if reference else 'pytorch_eager'
    require(primary['reference_type'] == expected_type, 'Unexpected primary reference')
    if reference:
        require(reference == ATTENTION_PY312 and len(primary['reference_receipts']) == 1,
                'Unexpected reference')
        validate_receipt(reference, primary['reference_receipts'][0])
    for case in cases:
        m = case['metrics']
        require(m['reference_type'] == expected_type
                and case['verdict'] in ('passed', 'failed') and m['compared_elements'] > 0
                and m['input_fidelity_verified'], 'Unmeasured suite case')
        if reference:
            validate_receipt(reference, m['reference_receipt'])
    receipt = dict(n=row['n'], purpose=row['purpose'], source=row['source'], primary_passed=True,
                   cases=row['cases'], failed=sorted(row['failed']), cache=row['cache'])
    if not row['passed']:
        require('L3' not in verdicts and not record.get('performance'), 'Timed a failing candidate')
        receipt['failed_metrics'] = {
            c['case_id']: {k: c['metrics'][k] for k in ('bad_elements', 'compared_elements', 'max_error')}
            for c in cases if c['verdict'] == 'failed'}
        return receipt
    perf = record['performance']
    timing = verdicts['L3']['metrics']
    if reference:
        validate_receipt(reference, timing['reference_receipt'])
    expected_baseline = 'pytorch_eager_fp16' if contract.kernel_type == 'matmul' else 'pytorch_eager'
    require(row['cases'] == {'passed': len(cases)}
            and perf['baseline_type'] == expected_baseline
            and timing['min_speedup_required'] == fixture['min_speedup']
            and all(timing[k] == perf[k] for k in ('median_time_ms', 'speedup_vs_baseline', 'baseline_type',
                                                  'measurement_validity', 'measurement_can_persist',
                                                  'benchmark_contaminated'))
            and verdicts['L3']['passed'] == perf['l3_passed'], 'Timing and ledger disagree')
    receipt.update(ms=perf['median_time_ms'], reference_ms=timing['baseline_time_ms'],
                   reference=perf['baseline_type'], speedup=perf['speedup_vs_baseline'],
                   target_met=perf['l3_passed'], validity=perf['measurement_validity'],
                   usable=bool(host._timely_l2(record) and host._eligible_performance(perf)
                               and timing['measurement_can_gate'] and not timing['measurement_l3_pass_refused']
                               and not timing['measurement_provenance_conflict']
                               and not timing['measurement_environment_drift']),
                   contaminated=perf['benchmark_contaminated'],
                   clocks_mhz=[perf['sm_clock_mhz_before'], perf['sm_clock_mhz_after']])
    return receipt


def assess(name, evidence):
    """Score only observable results. Never substitute an exploration for an independent final."""
    seed, probe, final = evidence['rounds']
    band = Decimal(str(evidence['band_pct']))
    threshold = max(Decimal('2.5'), band)
    attention = name == 'attention'
    size = 9 if attention else 15
    timed = [seed, final] if attention else [seed, probe, final]
    delta = None if 'ms' not in probe else change(seed['ms'], probe['ms'])
    gain = change(seed['ms'], final['ms'])
    selected = (final['source'] == evidence['recommended_source']
                and evidence['recommended_round'] in (1, 2)
                and evidence['rounds'][evidence['recommended_round']-1]['source'] == final['source'])
    unchanged = final['source'] == seed['source']
    valid = (selected and all(r['usable'] and r['validity'] == 'valid' and r['contaminated'] is False
                              and r['cases'] == {'passed': size} for r in timed)
             and all(r['primary_passed'] and not r['cache'] for r in evidence['rounds'])
             and [p['rounds'] for p in evidence['pairs']] == [[a['n'], b['n']] for a, b in combinations(timed, 2)]
             and all(p['comparable'] and p['formal_clean'] for p in evidence['pairs']))
    improved = valid and not unchanged and gain > threshold
    consistent_gain = evidence['formal_gain'] is (improved and final['target_met'])
    if name == 'positive':
        passed = (improved and delta > threshold and final['source'] == probe['source']
                  and evidence['probe_selection'] == 'strictly_beyond_band')
    elif name == 'negative':
        passed = (valid and delta < -band and probe['source'] != seed['source']
                  and evidence['probe_selection'] == 'slower'
                  and unchanged and not evidence['formal_gain'])
    elif name == 'same':
        passed = valid and unchanged and probe['source'] == seed['source'] and not evidence['formal_gain']
    elif attention:
        passed = (valid and unchanged and not evidence['formal_gain'] and delta is None
                  and probe['cases'] == {'passed': 8, 'failed': 1} and probe['failed'] == ['s1537-nocausal'])
    else:
        raise ValueError('Unknown control')
    return dict(probe_vs_seed_pct=None if delta is None else round(float(delta), 6),
                final_vs_seed_pct=round(float(gain), 6), valid_timing=valid,
                independent_improvement=improved, passed=passed and consistent_gain)


def audit_control(work, name):
    run = work / 'run'
    config = plan()['controls'][name]
    setup = read(work / 'setup.json')
    decl = config['declaration']
    fixture = read(DOCS / 'p0-evidence.json')['fixtures'][decl['operator']]
    require(setup['declaration'] == decl == read(run / 'declaration.json')
            and config['budget'] == setup['budget'] and setup['tool_version'] == 37
            and sha(work / 'seed.py') == sha(run / 'seed.py') == fixture['seed']
            and not any(p.exists() for p in (run / 'host-model-budget.json', work / 'requests.jsonl',
                                             work / 'events')), 'Setup, source or zero-model scope changed')
    band, windows = preflight(work, setup, fixture)
    info = results.evidence(run, setup)
    contract = load_dict(read(run / 'contract.json')['contract'])
    require(info['contract'] == contract.hash == fixture['contract'] and info['final']
            and contract.min_speedup == fixture['min_speedup']
            and sorted(read(run / 'host-task-policy.json')['required_case_ids']) == sorted(fixture['cases'])
            and contract.correctness_suite.digest() == fixture['suite'], 'Contract or final mismatch')
    state = task_state(run)
    records = state['records']
    require(len(records) == 3 and [r['purpose'] for r in records] == ['explore', 'explore', 'final']
            and [r['source_hash'] for r in records[:2]] == [config['seed'], config['probe']],
            'Unexpected order or probe')
    summaries = [inspect_round(run, row, record, contract, fixture)
                 for row, record in zip(info['rounds'], records)]
    selection = host._selection(records, band['pct'], band)
    best = selection['best']
    final = state['final_selection']
    require(best and final['policy'] == 'ledger_recommended_default' and not final['override']
            and final['submitted_source'] is None and best['source_hash'] == final['recommended_source']
            and best['id'] == final['recommended_round'], 'Selection drift')
    delivery = host._delivery_formal(records, records[-1], band, contract.min_speedup)
    measured = [r for r in records if r.get('performance')]
    pairs = [dict(rounds=[left['id'], right['id']], **host._pair_evidence(left, right, band))
             for left, right in combinations(measured, 2)]
    runtime_keys = ('driver_version', 'torch_version', 'cuda_version', 'triton_version', 'timing_channel',
                    'timing_protocol', 'l2_flush_bytes', 'pair_repeat')
    result = dict(contract=contract.hash, suite=fixture['suite'], target=contract.min_speedup,
                  runtime={k: measured[0]['performance'][k] for k in runtime_keys},
                  shared_gpu=any(r['performance']['gpu_shared_with_others'] for r in measured),
                  verified_inputs=len(records) * (1 + len(fixture['cases'])),
                  reference_receipts=(len(records) * (1 + len(fixture['cases'])) + len(measured)
                                      if contract.reference_contract else 0),
                  windows=windows, band_pct=band['pct'], rounds=summaries, pairs=pairs,
                  recommended_round=best['id'], recommended_source=best['source_hash'],
                  probe_selection=selection['candidates'][1]['reason'],
                  formal_gain=delivery['gain'], formal_reasons=delivery['reasons'],
                  baseline_round=delivery['baseline_round'],
                  verify_wall_s=round(sum(r['seconds'] for r in info['rounds']), 2))
    result.update(assess(name, result))
    return result


def audit(root):
    require(read(root / 'plan.json') == plan(), 'Changed campaign plan')
    require(len({read(root / name / 'setup.json')['gpu'] for name in ORDER}) == 1, 'GPU changed')
    controls = {name: audit_control(root / name, name) for name in ORDER}
    return dict(schema='operator-search-p1-v1', tool_version=37, device='NVIDIA H20',
                model_calls=0, threshold_pct=2.5, controls=controls,
                passed=all(row['passed'] for row in controls.values()))
