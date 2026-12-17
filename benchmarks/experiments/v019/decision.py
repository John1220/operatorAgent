"""P0 shadow policy. Inputs are a frozen plan and settled observations, never a session."""
from dataclasses import dataclass
from decimal import Decimal
import math

from operator_agent.execute.search_policy import change, next_action


@dataclass(frozen=True)
class Plan:
    seed: str
    suite: str
    cases: int
    target: float
    band: float
    verifications: int
    calls: int
    seconds: int
    required: int = 0
    files: tuple = ()


def positive(x):
    return type(x) in (int, float) and math.isfinite(x) and x > 0


def classify(plan, r):
    if r.get('status') == 'failed' and r.get('kind') == 'tool_failure':
        return 'tool_failure'
    if (r.get('status') != 'completed' or r.get('device') is not True
            or r.get('cache') is not False or r.get('suite') != plan.suite):
        return 'unknown'
    levels = r.get('levels') or {}
    if r.get('passed') is False and levels.get('L2') is False:
        if r.get('compile_failure') is True:
            return 'compile'
        if r.get('kind') == 'numeric' and (r.get('failed') or r.get('bad_elements')):
            return 'numeric'
        return 'unknown'
    if (r.get('passed') is not True or levels.get('L1') is not True or levels.get('L2') is not True
            or r.get('cases') != {'passed': plan.cases}):
        return 'unknown'
    t = r.get('timing') or {}
    if r.get('clean') is False or t.get('benchmark_contaminated') is True:
        return 'untrusted'
    if r.get('clean') is not True or t.get('benchmark_contaminated') is not False:
        return 'unknown'
    if t.get('measurement_validity') in ('degraded', 'uninformative'):
        return 'degraded'
    if (t.get('measurement_validity') != 'valid' or t.get('measurement_can_persist') is not True
            or not positive(t.get('median_time_ms')) or not positive(t.get('speedup_vs_baseline'))
            or type(t.get('l3_passed')) is not bool or t['l3_passed'] is not levels.get('L3')):
        return 'unknown'
    return 'measured'


def decisions(plan, observations):
    """One yield per reservation. No lookahead, including whether a final ever follows."""
    if not positive(plan.band):
        raise ValueError('Missing qualified preflight')
    best = best_source = best_ms = seed_ms = None
    seen, degraded = set(), set()
    previous_source = previous_result = None
    closed = False
    for n, r in enumerate(observations, 1):
        source, purpose = r.get('source'), r.get('purpose')
        if (closed or r.get('n') != n or purpose not in ('explore', 'final') or not source
                or (n == 1 and (source != plan.seed or purpose != 'explore'))
                or n > plan.verifications or (n == plan.verifications and purpose != 'final')):
            raise ValueError('Invalid prefix or final reservation')
        closed = purpose == 'final'
        calls, elapsed = r.get('bound_used'), r.get('elapsed_s')
        result = classify(plan, r)
        state = dict(n=n, purpose=purpose, slots_left=0 if closed else plan.verifications - n - 1,
                     calls_left=plan.calls - calls if type(calls) is int else None,
                     seconds_left=plan.seconds - elapsed if type(elapsed) is int else None)
        target_met = False
        repeated = result == 'degraded' and source in degraded
        if result == 'degraded':
            degraded.add(source)
        if result in ('numeric', 'compile'):
            # No branch IDs in old summaries. Only a repeated failure on this exact source is known.
            repeated = previous_source == source and previous_result in ('numeric', 'compile')
        if result == 'measured':
            t = r['timing']
            ms = t['median_time_ms']
            if closed:
                result = 'confirmed' if best and source == best_source else 'unmatched_final'
                if result == 'confirmed':
                    state['vs_seed_pct'] = round(float(change(seed_ms, ms)), 4)
            elif source == plan.seed:
                if best is None:
                    best, best_source, best_ms, seed_ms = n, source, ms, ms
                    result = 'seed'
                else:
                    result = 'duplicate'
            elif not best or (plan.files and source not in plan.files):
                result = 'unknown'
            elif source in seen:
                result = 'duplicate'
            else:
                seen.add(source)
                delta = change(best_ms, ms)
                band = Decimal(str(plan.band))
                state['vs_best_pct'] = round(float(delta), 4)
                if delta > band:
                    best, best_source, best_ms = n, source, ms
                    result = 'improved'
                    target_met = (t['l3_passed'] and t['speedup_vs_baseline'] >= plan.target
                                  and change(seed_ms, ms) > max(band, Decimal('2.5')))
                else:
                    result = 'slower' if delta < -band else 'inside_band'
        state.update(result=result, best=best, distinct=len(seen))
        if plan.required:
            state['gap'] = max(0, plan.required - len(seen))
        if plan.files and not closed:
            state['next_file'] = next((i for i, src in enumerate(plan.files, 1) if src not in seen), None)
        state['action'], state['reason'] = next_action(state, target_met, repeated)
        previous_source, previous_result = source, result
        yield state
