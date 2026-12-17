"""Apply the production selector to the published settlement prefixes.

The archive attests comparability as a boolean. Use a synthetic common timing
identity for that bit, and only historical medians, outcomes and budgets. Fixed
file runs test selection but retain their own dispatch rules.
"""
import json

from benchmarks.experiments.v019 import p0
from operator_agent.execute import host_task_budget as hb, search_policy
from tests.unit.host.test_v082_selection import rows, preflight_band


def test_search_projection_on_all_historical_prefixes():
    snapshot = json.loads(p0.REPORT.read_bytes())['traces']
    checked = decisions = 0
    for name, plan, row, points in p0.histories():
        records = []
        band = dict(preflight_band(), pct=plan.band)
        rules = dict(mode='coverage' if plan.required else 'improve_seed', count=plan.required,
                     version=1, final_calls=2, final_seconds=600)
        for obs in p0.observations(row['rounds'], points):
            n, src = obs['n'], obs['source']
            record = rows(1.)[0]
            record.update(id=n, source_hash=src, status=obs['status'], purpose=obs['purpose'],
                          role='baseline' if src == plan.seed else 'candidate',
                          evidence=f'/tmp/verify-{n}/result.json', full_l2_passed=obs['passed'],
                          search=dict(identity=dict(key=src), direction='historical'))
            if obs.get('timing'):
                assert obs['clean'] and obs['device'] and not obs['cache']
                record['performance'].update(obs['timing'])
                record['search_evidence'] = 'timing'
                if obs['purpose'] == 'final':
                    record['final_comparable'] = obs['clean']
            else:
                record['performance'] = None
                record['search_evidence'] = 'compile' if obs.get('compile_failure') else obs['kind']
            if n > 1 and src == records[-1]['source_hash']:
                record['search']['retest_of'] = n - 1
            records.append(record)
            selection = hb._selection(records, plan.band, band, strict=True)
            expected = snapshot[name]['steps'][n-1]
            assert selection['formal']['best_round'] == expected['best'], (name, n)
            checked += 1
            if plan.files:
                continue
            left = plan.calls - obs['bound_used']
            model = dict(receipt_verified=True, limits=dict(max_output_tokens_per_call=100),
                         calls=dict(remaining=left), tokens=dict(remaining_reservations=100*left))
            state = search_policy.project(rules, records, selection, target=plan.target,
                model=model, seconds=plan.seconds-obs['elapsed_s'], slots=plan.verifications-n-1)
            for key in ('best', 'action', 'result', 'reason', 'distinct', 'gap', 'vs_best_pct'):
                assert state.get(key) == expected.get(key), (name, n, key, state, expected)
            decisions += 1
    assert (checked, decisions) == (134, 46)
