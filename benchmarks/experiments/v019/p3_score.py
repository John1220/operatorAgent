"""P3 registered endpoints. Input timings are full precision sealed medians, before display rounding."""
from decimal import Decimal
from operator_agent.execute import host_task_budget as hb
from operator_agent.execute.search_policy import change


def clean(left, right, band):
    pair = hb._pair_evidence(left, right, band)
    return pair['comparable'] and pair['formal_clean']


def qualify(row, record, seed, band):
    return bool(row.get('usable') and row.get('contaminated') is False
                and hb._eligible_performance(record.get('performance'))
                and clean(seed, record, band))


def endpoints(records, inspected, band, target, *, strict=False):
    selection = hb._selection(records, band['pct'], band, strict=strict)
    best = selection['best']
    seed = records[0]
    final = records[-1] if records[-1]['purpose'] == 'final' else None
    delivered = hb._delivery_formal(records, final, band, target, strict=strict)
    d = bool(final and best and final['status'] == 'completed' and final['full_l2_passed']
             and final['source_hash'] == best['source_hash'] and inspected[-1].get('primary_passed')
             and not inspected[-1].get('failed') and inspected[-1].get('cache') is False
             and not final['finished_after_deadline'] and final.get('accepted_by_supervisor') is not False)
    v = bool(d and qualify(inspected[0], seed, seed, band)
             and qualify(inspected[-1], final, seed, band))
    delta = change(inspected[0]['ms'], inspected[-1]['ms']) if v else None
    limit = max(Decimal('2.5'), Decimal(str(band['pct'])))
    e = bool(v and delta > limit and best['source_hash'] != seed['source_hash']
             and not any(r['record_id'] == best['id'] and r['duplicate_of'] == seed['id']
                         for r in hb._ptx_duplicates(records)))
    g = bool(d and delivered['gain'])
    if g and not (e and inspected[-1]['target_met'] and inspected[-1]['speedup'] >= target):
        raise ValueError('Formal verdict disagrees with independent review')
    return dict(D=d, V=v, E=e, G=g, best_round=selection['formal']['best_round'],
                final_reasons=delivered['reasons'], threshold_pct=float(limit),
                delta_pct=None if delta is None else round(float(delta), 6))


def compare(b, c, left, right, band_b, band_c):
    threshold = max(2.5, band_b['pct'], band_c['pct'])
    # Apply each preflight to its own windows. Cross-pair tests compare the
    # hardware, protocol, clocks and span, without backdating a later preflight.
    matched = bool(b['V'] and c['V'] and all(clean(x, y, {}) for x in (left[0], left[-1])
                                                 for y in (right[0], right[-1])))
    if not matched:
        return dict(comparable=False, winner=None, threshold_pct=threshold)
    bm, cm = (r[-1]['performance']['median_time_ms'] for r in (left, right))
    lead_b, lead_c = change(cm, bm), change(bm, cm)
    cutoff = Decimal(str(threshold))
    winner = 'B' if lead_b > cutoff else 'C' if lead_c > cutoff else 'unresolved'
    return dict(comparable=True, winner=winner, threshold_pct=threshold,
                B_vs_C_pct=round(float(lead_b), 6), C_vs_B_pct=round(float(lead_c), 6))
