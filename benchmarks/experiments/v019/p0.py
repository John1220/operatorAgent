"""Offline prefix replay and independent scoring of the published v0.18 histories."""
import argparse
import hashlib
from itertools import islice
import json
from pathlib import Path

from operator_agent.decide.noise_preflight import run_preflight
from .decision import Plan, change, decisions

DOCS = Path(__file__).resolve().parents[3] / 'docs'
EVIDENCE = DOCS / 'v019/p0-evidence.json'
CASES = DOCS / 'v019/p0-cases.json'
REPORT = DOCS / 'v019/p0.json'
# Only fields available on the settled verification are admitted to the policy.
FIELDS = ('n', 'purpose', 'source', 'status', 'passed', 'device', 'cache', 'kind',
          'levels', 'suite', 'cases', 'bad_elements', 'failed', 'timing')


def check(condition, message):
    if not condition:
        raise ValueError(message)


def plan_for(name, row, data):
    phase, op, _ = name.split('/')
    fixture = data['fixtures']['rmsnorm-large' if phase == 'p4-large' else op]
    check(row['contract'] == fixture['contract'] and row['operator'] == op
          and row['shape'] == fixture['shape'] and row['suite_size'] == len(fixture['cases']),
          'Wrong task identity')
    budget = row['sessions'][0]['budget']
    check(all(s['budget'] == budget for s in row['sessions']), 'Changed budget after resume')
    check(len(row['preflight_ms']) == 5, 'Missing preflight samples')
    receipt = run_preflight(iter(row['preflight_ms']).__next__, reps=5, planned_effect_pct=5.)
    check(receipt['action'] == 'start', 'Preflight refused')
    fixed = phase not in ('p4', 'p4-large', 'p5')
    return Plan(fixture['seed'], fixture['suite'], len(fixture['cases']), fixture['min_speedup'],
                receipt['effective_band_pct'], budget['max_verifications'], budget['max_model_calls'],
                budget['wall_clock_s'], 0 if phase.startswith('p4') else 10,
                tuple(data['fixed_sources']) if fixed else ())


def observations(rounds, points):
    used = elapsed = 0
    for n, r in enumerate(rounds, 1):
        obs = {k: r[k] for k in FIELDS if k in r}
        point = points[n-1]
        check(point['n'] == n, 'Out-of-order settlement')
        for key, prior in (('bound_used', used), ('elapsed_s', elapsed)):
            if key in point:
                check(type(point[key]) is int and point[key] >= prior, 'Budget moved backwards')
        used, elapsed = point.get('bound_used', used), point.get('elapsed_s', elapsed)
        obs.update(bound_used=point.get('bound_used'), elapsed_s=point.get('elapsed_s'), clean=point.get('clean'),
                   compile_failure=point.get('compile_failure'))
        yield obs


def histories():
    data = json.loads(EVIDENCE.read_bytes())
    check(data['contract_version'] == 37 and len(set(data['fixed_sources'])) == 10, 'Wrong freeze')
    for phase, digest in data['sources'].items():
        raw = (DOCS / 'v018' / (phase + '.json')).read_bytes()
        check(hashlib.sha256(raw).hexdigest() == digest, 'Archive changed: ' + phase)
        for op, arms in json.loads(raw)['tasks'].items():
            for arm, row in arms.items():
                name = f'{phase}/{op}/{arm}'
                points = data['traces'][name]['observations']
                check(len(row['rounds']) == len(points), 'Missing reservations: ' + name)
                yield name, plan_for(name, row, data), row, points


def audit(plan, row, steps):
    """Join historical labels only after exhausting the one-way policy iterator."""
    rounds = row['rounds']
    last = steps[-1]
    check(plan.band == row['selection_review']['band_pct'] == row['delivery']['band_pct'],
          'Noise band mismatch')
    check(last['best'] == row['selection_review']['best_round'], 'Different historical incumbent')
    flags = []
    measured_files = []
    for i, (s, r) in enumerate(zip(steps, rounds)):
        check(s.get('vs_best_pct') == r.get('delta_vs_incumbent_pct'), 'Historical delta mismatch')
        if i == 0:
            continue
        prior = steps[i-1]
        if s['purpose'] == 'final':
            if prior.get('gap'):
                flags.append(dict(at=i+1, issue='incomplete_final', missing=prior['gap'],
                                  feasible=prior['slots_left'] >= prior['gap']))
            continue
        if plan.files:
            number = plan.files.index(r['source']) + 1
            measured_files.append(number)
            if prior['next_file'] != number:
                flags.append(dict(at=i+1, issue='out_of_order', expected=prior['next_file'], actual=number))
        if prior['reason'] == 'retest_exhausted':
            flags.append(dict(at=i+1, issue='extra_retest'))
        if s.get('gap', 0) > s['slots_left'] and prior.get('gap', 0) <= prior['slots_left']:
            flags.append(dict(at=i+1, issue='coverage_unreachable'))
    if plan.files:
        check(measured_files == row['file_order'], 'File identity mismatch')
    if plan.required:
        check((last['gap'] == 0) == row['coverage_complete'], 'Coverage mismatch')
    final = last['purpose'] == 'final'
    if not final and last['best']:
        flags.append(dict(at=last['n'], issue='no_settled_final'))
    delivered = (final and rounds[-1]['passed'] and rounds[-1].get('cache') is False
                 and rounds[-1].get('cases') == {'passed': plan.cases}
                 and any(r['passed'] and r['source'] == rounds[-1]['source'] for r in rounds[:-1]))
    check(delivered == row['final'], 'Independent final mismatch')
    confirmed = delivered and last['result'] == 'confirmed'
    better = met = False
    if confirmed:
        t = rounds[-1]['timing']
        delta = change(rounds[0]['timing']['median_time_ms'], t['median_time_ms'])
        better = rounds[-1]['source'] != plan.seed and delta > max(2.5, plan.band)
        met = t['l3_passed'] and t['speedup_vs_baseline'] >= plan.target
        check(row['delivery']['submitted_source'] == rounds[-1]['source'], 'Final source mismatch')
    check((better and met) == row['formal_gain'] == row['delivery']['gain'], 'Formal gain mismatch')
    return dict(independent_l2=delivered, confirmed_timing=confirmed, lower_latency=better, target_met=met,
                formal_gain=row['formal_gain'], final_vs_seed_pct=last.get('vs_seed_pct'),
                delivery_reasons=row['delivery']['reasons'], historical_bound_calls=row['bound'], findings=flags)


def prefix(trace, through):
    """Print or test a decision without evaluating a later observation or scoring any label."""
    for name, plan, row, points in histories():
        if name == trace:
            stream = decisions(plan, observations(row['rounds'], points))
            if through > 0:
                result = next(islice(stream, through - 1, through), None)
                if result is not None:
                    return result
            raise ValueError('Invalid reservation index')
    raise ValueError('Unknown history: ' + trace)


def replay():
    traces = {}
    for name, plan, row, points in histories():
        steps = list(decisions(plan, observations(row['rounds'], points)))
        result = audit(plan, row, steps)
        traces[name] = dict(band_pct=plan.band, historical=result, steps=steps)
    # These labels are maintained by hand. Even --write must pass them first.
    for case in json.loads(CASES.read_bytes()):
        name, n = case['trace'], case['through']
        step = traces[name]['steps'][n-1]
        check(step['n'] == n and all(step[k] == v for k, v in case['expect'].items()),
              f'Decision case mismatch: {name} #{n}')
    return dict(schema='operator-search-p0-v1', contract_version=37,
                evidence_sha256=hashlib.sha256(EVIDENCE.read_bytes()).hexdigest(),
                reservations=sum(len(t['steps']) for t in traces.values()), traces=traces)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', action='store_true', help='Explicitly replace the replay snapshot')
    parser.add_argument('--trace', help='Print a single trace, e.g. p4/attention/operator')
    parser.add_argument('--through', type=int, help='Only decide at this prefix, without scoring')
    args = parser.parse_args()
    if args.through is not None:
        if not args.trace or args.write:
            parser.error('--through requires --trace and cannot update the snapshot')
        print(json.dumps(prefix(args.trace, args.through), indent=2))
        raise SystemExit
    data = replay()
    if args.write:
        REPORT.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n')
    check(json.loads(REPORT.read_bytes()) == data, 'Decision snapshot drift')
    print(f"Verified {len(data['traces'])} histories, {data['reservations']} reservations.")
    if args.trace:
        print(json.dumps(data['traces'][args.trace], indent=2))
