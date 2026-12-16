from copy import deepcopy

import pytest

from benchmarks.experiments.v018 import natural34


def test_regression_pins_historical_contract_and_distinct_cards():
    gpus = dict(softmax=0, matmul=5, attention=3, fused=2)
    config = natural34.plan(gpus)
    assert config['tool_version'] == 34
    assert config['manifest'] == natural34.MANIFEST34 and config['preset'] == natural34.PRESET34
    assert config['model'] == natural34.MODEL
    assert config['budget']['max_model_calls'] == 12
    assert config['budget']['max_verifications'] == 4
    with pytest.raises(ValueError, match='distinct'):
        natural34.plan(dict(gpus, attention=gpus['softmax']))


def test_no_dispatch_when_archived_protocol_differs(tmp_path, monkeypatch):
    monkeypatch.setattr(natural34, 'TOOL_VERSION', 35)
    with pytest.raises(ValueError, match='Contract 34 required'):
        natural34.execute(tmp_path/'new', dict(softmax=0, matmul=5, attention=3, fused=2))
    assert not (tmp_path/'new').exists()


def test_final_omission_and_failed_final_are_distinct():
    success = dict(purpose='explore', passed=True)
    row = dict(rounds=[success], final=False, missing_final=True, missed_eligible_final=True)
    first = natural34.delivery(row)
    assert first['eligible'] and first['eligible_not_delivered'] and not first['final_reserved']
    none = natural34.delivery(dict(row, rounds=[], missed_eligible_final=False))
    assert not none['eligible'] and not none['eligible_not_delivered']
    final = dict(purpose='final', passed=False, cache=False)
    attempted = dict(row, missing_final=False, missed_eligible_final=False, rounds=[success, final])
    second = natural34.delivery(attempted)
    assert second['eligible_not_delivered'] and second['final_reserved']
    delivered = deepcopy(attempted)
    delivered.update(final=True, selection=dict(reason='sealed_ledger_source'))
    delivered['rounds'][-1]['passed'] = True
    third = natural34.delivery(delivered)
    assert third['sealed_final'] and not third['eligible_not_delivered']
    delivered['rounds'][-1]['cache'] = True
    with pytest.raises(ValueError, match='Invalid final'):
        natural34.delivery(delivered)


def test_receipt_costs_and_batched_tools_are_not_model_call_counts():
    steps = [dict(totalTokens=30, tools=['capabilities','prepare']),
             dict(totalTokens=45, tools=['context/repair']),
             dict(totalTokens=60, tools=['verify/final']),
             dict(totalTokens=75, tools=['verify/final']), dict(totalTokens=80, tools=[])]
    row = dict(steps=steps, calls=5, bound=4, injected=2, errors=[('verify/final','guard')])
    counts = natural34.tool_counts(row)
    assert counts['unbound_tokens'] == 30 and counts['bound_tokens'] == 260
    assert counts['final_calls'] == 2 and counts['final_errors'] == 1
    assert counts['rejected_by_guard'] == 1 and counts['automatic_repair']
    assert counts['explicit_repair'] == 1
    steps[3]['totalTokens'] = None
    assert natural34.tool_counts(row)['bound_tokens'] == 185


def test_paired_cost_keeps_failed_sessions_out_of_sensitivity_analysis_only():
    tasks = {'matmul': {'1-compact': dict(final=True,totalTokens=13),
                        '1-operator': dict(final=True,totalTokens=8),
                        '2-compact': dict(final=True,totalTokens=2),
                        '2-operator': dict(final=False,totalTokens=20)}}
    for row in tasks['matmul'].values():
        row['missing_usage'] = 0
    assert natural34.paired_success(tasks, 'compact') == dict(pairs=1, operator_lower=1,
                                                             baseline_tokens=13, operator_tokens=8)


def test_rejected_reservation_does_not_shift_bound_usage():
    steps = [dict(inputTokens=10, cacheReadTokens=1, cacheWriteTokens=0, outputTokens=i,
                  totalTokens=11+i) for i in (1, 2, 3)]
    row = dict(calls=3, bound=2, at_dispatch_cap=True, stop='error', steps=steps)
    records = [dict(status='answered', usage=steps[-1]), dict(status='failed', usage=None)]
    assert natural34.bound_usage(row, records, 2) == dict(bound=1, bound_reservations=2,
                                                          blocked_before_send=1)
    with pytest.raises(ValueError, match='Unexplained'):
        natural34.bound_usage(dict(row, at_dispatch_cap=False), records, 2)
    with pytest.raises(ValueError, match='usage differs'):
        natural34.bound_usage(row, [dict(records[0], usage=steps[1]), records[1]], 2)


def test_semantic_rejection_is_counted_only_when_the_profile_was_refused():
    args = dict(operator='fused_layernorm_residual', request='Triton FP16 eps=1e-5')
    events = []
    for i, message in enumerate(['内建 profile 不适用于', '不认识的键']):
        events.extend([dict(type='tool_call', tool='mcp__operator__operator_prepare', input=args, callId=i),
                       dict(type='tool_result', callId=i, result=message, status='error')])
    events.append(dict(type='tool_call', tool='mcp__operator__operator_verify',
                       input=dict(verification_purpose='final', stop_after='L2')))
    counts = natural34.verify_inputs(events)
    assert counts['unresolved_semantic_errors'] == 1 and counts['unknown_keys'] == 1
    assert counts['prepare_errors'] == 2 and counts['final_omitted_source'] == 1
    assert counts['omitted_stop_after'] == counts['explicit_l3'] == 0


@pytest.mark.parametrize('final,eligible,stage', [
    (True, False, 'after_final'),
    (False, True, 'after_eligible_explore'),
    (False, False, 'before_prepare'),
])
def test_quota_stage_does_not_reclassify_final_or_count_a_report(final, eligible, stage):
    events = [dict(phase='turn_end', reason=dict(error=dict(
        code='RATE_LIMIT', message='Token Plan quota has been exceeded')))]
    row = dict(final=final, missed_eligible_final=eligible, missing_usage=1,
               steps=[dict(totalTokens=None)], stop='error')
    assert natural34.outcome(events, row) == dict(quota_stage=stage, quota_rejected=True, final_and_report=False)
    assert row['final'] == final


def test_incomplete_provider_block_excludes_all_modes_not_local_failures(monkeypatch):
    tasks = {'test': {f'{i}-{a}': dict(final=a != 'compact', missing_usage=int(i == 2 and a == 'standard'))
                      for i in (1, 2) for a in natural34.study.MODES}}
    monkeypatch.setattr(natural34, 'group', lambda rows: [r['final'] for r in rows])
    report = natural34.matched_groups(tasks)
    assert report['complete_usage']['blocks'] == ['test/1']
    assert report['complete_usage']['totals'] == dict(standard=[True], compact=[False], operator=[True])
    assert report['all_succeeded']['blocks'] == []
