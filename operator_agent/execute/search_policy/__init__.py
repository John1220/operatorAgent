"""Deterministic decisions for bounded, single-shape operator search."""
from decimal import Decimal
import math
import re

from . import search_identity
from ..gpu_lease import full_uuid


# One verification timeout + reporting allowance. Keep two bound requests for final/report.
VERIFY_SECONDS = 480
REPORT_SECONDS = 120
FINAL_SECONDS = VERIFY_SECONDS + REPORT_SECONDS
FINAL_CALLS = 2
VERSION = 3


def change(before, after):
    # Compare before rounding, including at the threshold itself.
    a, b = Decimal(str(before)), Decimal(str(after))
    return (a - b) * 100 / a


def next_action(state, target_met, repeated):
    if state['purpose'] == 'final':
        return 'report', 'final_settled'
    result = state['result']
    if result in ('unknown', 'untrusted'):
        return 'pause', result
    if state['calls_left'] is None or state['seconds_left'] is None:
        return 'pause', 'budget_unknown'
    if state['calls_left'] < FINAL_CALLS or state['seconds_left'] < FINAL_SECONDS:
        return 'blocked', 'final_reserve_shortfall'
    finish = 'finalize' if state['best'] else 'blocked'
    gap = state.get('gap', 0)
    if gap > state['slots_left']:
        return finish, 'coverage_unreachable'
    if state.get('gap') == 0:
        return finish, 'coverage_met'
    if not state['slots_left']:
        return finish, 'verification_limit'
    if state['calls_left'] == FINAL_CALLS or state['seconds_left'] < FINAL_SECONDS + VERIFY_SECONDS:
        return finish, 'protect_final'
    if result == 'degraded':
        return (finish, 'retest_exhausted') if repeated else ('retest', 'same_source_only')
    if result == 'device_unavailable':
        return 'explore', 'device_unavailable'
    if result == 'tool_failure':
        return 'check_arguments', 'failed_reservation'
    if result == 'resource':
        return 'redirect', 'candidate_resource_limit'
    if result in ('numeric', 'compile'):
        return ('redirect', 'repair_exhausted') if repeated else ('repair', result)
    if state.get('next_file') is not None:
        return 'measure_file', 'first_missing_hash'
    if result == 'seed':
        return 'explore', 'coverage' if gap else 'improve_seed'
    if result == 'improved':
        return ('finalize', 'target_and_gain') if target_met and not gap else ('refine', 'new_best')
    return 'redirect', result


class SearchError(ValueError):
    def __init__(self, code, detail):
        super().__init__(detail)
        self.code = code


def freeze(request, seed, limits, *, matmul):
    if type(request) is not dict or request.get('mode') not in ('improve_seed', 'coverage'):
        raise ValueError('search_policy requires mode improve_seed or coverage')
    coverage = request['mode'] == 'coverage'
    if set(request) != ({'mode', 'count'} if coverage else {'mode'}):
        raise ValueError('Only coverage requires a count. No policy overrides are accepted.')
    candidate = search_identity.identity(seed)
    count = request.get('count', 1)
    if coverage and (not matmul or candidate.get('adapter') != 'matmul_grid'):
        raise ValueError('coverage requires a static MatMul launch and matching grid')
    if type(count) is not int or count < 1 or count > limits.max_verifications - 2:
        raise ValueError('Reserve one seed, at least count new candidates and one final.')
    if min(limits.max_model_calls, limits.total_output_token_reservations //
           limits.max_output_tokens_per_call) < FINAL_CALLS + count + 1:
        raise ValueError('Insufficient request or output reservations for seed, search and final.')
    if limits.wall_clock_s < FINAL_SECONDS + 2 * VERIFY_SECONDS:
        raise ValueError('Reserve time for seed, exploration, final and report.')
    return dict(request, version=VERSION, seed_identity=candidate, max_retests=1, max_repairs=1,
                final_calls=FINAL_CALLS, final_seconds=FINAL_SECONDS, verify_seconds=VERIFY_SECONDS,
                report_seconds=REPORT_SECONDS)


_SHARED_MEMORY = re.compile(
    r'Remote verification error: OutOfResources: out of resource: shared memory, '
    r'Required: ([1-9][0-9]{0,11}), Hardware limit: ([1-9][0-9]{0,11})\.'
    r'(?: Reducing block sizes or `num_stages` may help\.)?')


def _candidate_resource(full, verdict, record, case_ids):
    """Require the bound primary launch failure, never a substring in a suite or tool log."""
    facts = verdict.get('metrics') or {}
    suite = facts.get('correctness') or {}
    cases = suite.get('cases') or []
    binding = full.get('binding') or {}
    pin = binding.get('pinned_target') or {}
    error = verdict.get('error_log')
    match = _SHARED_MEMORY.fullmatch(error) if isinstance(error, str) else None
    return bool(match and int(match[1]) > int(match[2])
        and full['levels'].get('L1') is True and 'L3' not in full['levels']
        and full.get('implementation_stable') is True
        and binding.get('environment') == full.get('environment')
        and isinstance(pin, dict) and pin.get('host') and full_uuid(pin.get('gpu'))
        and record.get('gpu_lease_key') == f"{pin['host']}|{pin['gpu']}"
        and record.get('role') == 'candidate' and record.get('purpose') == 'explore'
        and facts.get('correctness_primary_verdict') == 'failed'
        and facts.get('input_fidelity_verified') is True
        and not facts.get('bad_elements') and not facts.get('candidate_compile_failure')
        and suite.get('verdict') == 'failed' and case_ids and len(cases) == len(case_ids)
        and all(isinstance(c, dict) and isinstance(c.get('case_id'), str)
                and c.get('verdict') == 'not_run' for c in cases)
        and {c.get('case_id') for c in cases} == set(case_ids))


def evidence_kind(full, *, version=2, record=None, case_ids=()):
    if (full.get('ok') is not True or full.get('backend') != 'ssh'
            or (full.get('environment') or {}).get('device') != 'cuda'
            or full.get('cache_hit') or full.get('cached_from')
            or full.get('binding', {}).get('cached_from')):
        return 'unknown'
    levels = full.get('levels', {})
    route = (full.get('route') or {}).get('kind')
    for verdict in full['verdicts']:
        facts = verdict.get('metrics') or {}
        if (facts.get('reference_error') or facts.get('reference_identity_unknown')
                or facts.get('correctness_primary_verdict') == 'unknown'
                or facts.get('input_fidelity_verified') is False):
            return 'unknown'
    if route == 'compile' and (levels.get('L1') is False or levels.get('L2') is False):
        return 'compile'
    if levels.get('L2') is False:
        for verdict in full['verdicts']:
            if verdict.get('level') != 'L2' or verdict.get('passed') is not False:
                continue
            metrics = verdict.get('metrics') or {}
            if (version == 3 and route == 'numeric' and record
                    and _candidate_resource(full, verdict, record, case_ids)):
                return 'resource'
            if route == 'numeric' and metrics.get('candidate_compile_failure'):
                return 'compile'
            cases = (metrics.get('correctness') or {}).get('cases') or []
            if route == 'numeric' and (
                    any(c.get('verdict') == 'failed' for c in cases)
                    or metrics.get('bad_elements')):
                return 'numeric'
    if levels.get('L1') is True and levels.get('L2') is True:
        l3 = [v.get('passed') for v in full['verdicts'] if v.get('level') == 'L3']
        if type(levels.get('L3')) is bool and l3 == [levels['L3']]:
            return 'timing'
    return 'unknown'


def feedback(row, record, band):
    if row['status'] != 'completed':
        return 'tool_failure' if row['status'] == 'failed' else 'unknown'
    if row['reason'] == 'compiled_duplicate':
        return 'duplicate'
    if row['reason'] == 'full_l2_not_passed':
        kind = record.get('search_evidence')
        return kind if kind in ('numeric', 'compile', 'resource') else 'unknown'
    if row['reason'] == 'untrusted_window':
        return 'untrusted'
    if not row['eligible']:
        if (row['reason'] == 'l3_not_valid_or_not_persistable'
                and row['measurement_validity'] in ('degraded', 'uninformative')):
            return 'degraded'
        return 'unknown'
    if row['role'] == 'baseline':
        return 'seed'
    if row['promoted']:
        return 'improved'
    return 'slower' if row['delta_vs_best_pct'] < -band else 'inside_band'


def project(policy, records, selection, *, target, model, seconds, slots, pending=False,
            stopped=None, context_block=None):
    """Reconstruct from the authoritative selection, never a model-supplied best."""
    rows = selection['candidates']
    best = selection['best']
    last = records[-1] if records else {}
    previous = last.get('search', {})
    formal = selection['formal']
    result = feedback(rows[-1], last, formal['band_pct']) if rows else 'pending_seed'
    # Only a reaped worker with affirmative no-launch evidence earns this distinction.
    # Keep ordinary failure, untrusted timing and budget/coverage stops unchanged.
    if (policy['version'] == 3 and result == 'tool_failure' and last['purpose'] == 'explore'
            and last.get('launch_refusal') in ('gpu_busy', 'gpu_memory_low')):
        result = 'device_unavailable'
    if result == 'resource' and (policy['version'] != 3 or not best
            or last.get('gpu_lease_key') != best.get('gpu_lease_key')
            or not last.get('gpu_lease_key')
            or last['gpu_lease_key'].split('|')[-1] != best['performance'].get('gpu_uuid')):
        result = 'unknown'
    seen = {r['search']['identity']['key'] for r, row in zip(records, rows)
            if row['eligible'] and row['role'] != 'baseline' and row['purpose'] == 'explore'}
    calls = None
    unbound = (model.get('enforcement') == 'not_bound'
               and not any(r['search'].get('calls_left') is not None for r in records))
    if model.get('receipt_verified'):
        calls = min(model['calls']['remaining'], model['tokens']['remaining_reservations']
                    // model['limits']['max_output_tokens_per_call'])
    state = dict(mode=policy['mode'], version=policy['version'], purpose=last.get('purpose', 'explore'),
                 slots_left=slots, calls_left=calls, seconds_left=max(0, math.floor(seconds)),
                 final_seconds=policy['final_seconds'], final_calls=policy['final_calls'],
                 result=result, best=formal['best_round'], distinct=len(seen),
                 latest_round=rows[-1]['round'] if rows else None,
                 last_direction=previous.get('direction'),
                 last_experiment=previous.get('experiment_id'))
    if previous.get('identity', {}).get('config'):
        state['last_config'] = previous['identity']['config']
    if rows and rows[-1]['delta_vs_best_pct'] is not None:
        state['vs_best_pct'] = round(rows[-1]['delta_vs_best_pct'], 4)
    if policy['mode'] == 'coverage':
        state.update(count=policy['count'], gap=max(0, policy['count']-len(seen)))
    if best:
        incumbent = best['search']['identity']
        state.update(parent_source_hash=best['source_hash'], parent_config=incumbent.get('config'))
        if incumbent.get('config'):
            attempted = {r['search']['direction'] for r in records if r['status'] == 'completed'
                         and r['search'].get('parent_source_hash') == best['source_hash']}
            state['untried'] = [k for k in search_identity.axes(incumbent)
                                if k not in attempted]
            if state['mode'] == 'improve_seed' and 'structure' not in attempted:
                state['untried'].append('structure')
    perf = (best or {}).get('performance') or {}
    target_met = (formal['gain'] and perf.get('l3_passed') is True and target is not None
                  and perf['speedup_vs_baseline'] >= target)
    repeated = bool(previous.get('retest_of') if result == 'degraded' else previous.get('repair_of'))
    # Unbound Python callers do not consume model credit. Never publish invented
    # remaining calls. A bound but unreadable receipt must fail closed.
    decision = dict(state, calls_left=FINAL_CALLS + 1) if unbound else state
    action, reason = next_action(decision, target_met, repeated)
    if pending or (model.get('calls') or {}).get('unfinished'):
        action, reason = 'wait', 'in_flight'
    elif stopped:
        action, reason = 'blocked', stopped
    elif state['purpose'] == 'final':
        state['result'] = ('confirmed' if best and last['source_hash'] == best['source_hash']
                           and last.get('full_l2_passed') and last.get('search_evidence') == 'timing'
                           and last.get('status') == 'completed' and last.get('final_comparable') is True
                           else 'unconfirmed')
    elif (calls == 1 and best and reason == 'final_reserve_shortfall'
          and seconds >= FINAL_SECONDS):
        # The request emitting the final tool call has itself already been charged.
        action, reason = 'finalize', 'report_reserved'
    elif not best and action not in ('blocked', 'pause', 'retest'):
        if not rows or result in ('tool_failure', 'device_unavailable'):
            action, reason = 'verify_seed', 'sealed_seed'
        else:
            action, reason = 'blocked', 'seed_not_established'
    if (action == 'redirect' and state['mode'] == 'improve_seed' and state.get('untried') == []
            and len(rows) >= 2 and all(row['eligible'] and not row['promoted'] for row in rows[-2:])):
        action, reason = 'finalize', 'directions_exhausted'
    if (policy['version'] == 3 and policy['mode'] == 'improve_seed' and best
            and action in ('explore', 'refine', 'redirect', 'repair')
            and context_block == dict(reserved=len(records), parent=state['best'],
                                      source_hash=best['source_hash'])):
        action, reason = 'finalize', 'optimization_context_exhausted'
    if action == 'retest':
        state['retest_source'] = last.get('source')
    if action == 'redirect':
        state['avoid_direction'] = previous.get('direction')
    # A clean gain may be confirmed before hitting the reference target.
    # Keep the search recommendation and the right to continue exploring.
    if policy['version'] in (2, 3):
        state['early_final_allowed'] = bool(
            policy['mode'] == 'improve_seed' and action in ('refine', 'redirect')
            and result in ('improved', 'inside_band', 'slower', 'resource')
            and best and formal['gain'] and not formal['pending'])
        if result == 'device_unavailable':
            state['device_event'] = last['launch_refusal']
            state['early_final_allowed'] = bool(
                action == 'explore' and policy['mode'] == 'improve_seed' and best
                and formal['gain'] and not formal['pending']
                and previous.get('parent_source_hash') == best['source_hash']
                and previous.get('previous_result') in ('improved', 'inside_band', 'slower', 'resource',
                                                         'device_unavailable'))
    return dict(state, action=action, reason=reason)


def authorize(snapshot, policy, source_hash, code, purpose, experiment_id, read_experiment):
    """Called under the reservation lock before acquiring a device or a credit."""
    state = snapshot['search']
    records = snapshot['records']
    action = state['action']
    best = snapshot['best_candidate']
    meta = dict(action=action, reason=state['reason'], experiment_id=experiment_id,
                calls_left=state['calls_left'], seconds_left=state['seconds_left'],
                slots_left=state['slots_left'], previous_result=state['result'],
                parent_source_hash=state.get('parent_source_hash'),
                parent_round=state['best'])
    if purpose == 'final':
        if not snapshot['can_reserve_final'] or not best or source_hash != best['source_hash'] or experiment_id:
            raise SearchError('search_final', 'Submit only the current recommended source when eligible.')
        if state.get('early_final_allowed'):
            meta.update(action='finalize', reason='early_gain')
    elif not snapshot['can_reserve_exploration']:
        raise SearchError('search_closed', f"{action}: {state['reason']}")
    try:
        identity = search_identity.identity(code, version=policy['version'])
    except (SyntaxError, ValueError, RecursionError, TypeError) as exc:
        raise SearchError('search_source', 'A parseable Python candidate is required.') from exc
    meta['identity'] = identity
    if purpose == 'final':
        return dict(meta, direction='confirm')
    if action == 'verify_seed':
        if source_hash != policy['seed_hash'] or experiment_id:
            raise SearchError('search_seed', 'Measure the sealed seed first.')
        return dict(meta, direction='seed')
    if (state['result'] == 'device_unavailable' and records[-1]['role'] == 'candidate'
            and records[-1]['search']['identity']['key'] == identity['key']):
        raise SearchError('search_unstarted_repeat',
                          'Device unavailable. No candidate result. Do not repeat this configuration. '
                          'Use another candidate or confirm the best if eligible. No credit spent.')
    if action == 'retest':
        last = records[-1]
        if source_hash != last['source_hash'] or experiment_id:
            raise SearchError('search_retest', 'Retest the exact same source without a new experiment.')
        return dict(meta, direction=last['search']['direction'], retest_of=last['id'])
    if any(r['status'] == 'completed' and (r['source_hash'] == source_hash
           or r['search']['identity']['key'] == identity['key']) for r in records):
        raise SearchError('search_duplicate', 'Already attempted. Change the effective configuration.')
    if policy['mode'] == 'coverage' and (
            identity.get('adapter') != 'matmul_grid'
            or identity.get('structure') != policy['seed_identity']['structure']):
        raise SearchError('search_configuration', 'Use the original MatMul structure and matching grid.')
    parent = next(r for r in records if r['source_hash'] == best['source_hash']
                  and r['status'] == 'completed' and r.get('performance')
                  and r['evidence'] == best['evidence'])
    try:
        direction = search_identity.direction(parent['search']['identity'], identity, version=policy['version'])
    except ValueError as exc:
        raise SearchError('search_change', str(exc)) from exc
    if direction == state.get('avoid_direction') and state.get('untried'):
        raise SearchError('search_direction', 'Return to the best and test another direction.')
    if (type(experiment_id) is not str or not re.fullmatch('[0-9a-f]{32}', experiment_id)
            or any(r['search'].get('experiment_id') == experiment_id for r in records)):
        raise SearchError('search_experiment', 'Register a fresh optimize experiment on the best round.')
    exp = read_experiment(experiment_id)
    if (not exp or exp.get('id') != experiment_id or exp.get('search_task_id') != snapshot['task_id']
            or exp.get('after_reservation') != snapshot['reserved']
            or exp.get('parent_source_hash') != best['source_hash']
            or exp.get('parent_verification_round') != best['round']
            or not all(isinstance(exp.get(k), str) and exp[k].strip() for k in
                       ('bottleneck_hypothesis', 'change_description', 'expected_metric_change'))):
        raise SearchError('search_experiment', 'Missing, incomplete, stale or mismatched experiment.')
    if action == 'repair':
        meta['repair_of'] = records[-1]['id']
    return dict(meta, direction=direction)
