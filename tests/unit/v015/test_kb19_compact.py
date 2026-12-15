from benchmarks.delivery.kb19_compact import preview
from benchmarks.delivery.kb19_usage import analyze
import json


def test_preserve_binding_and_failure():
    for value in ({'generation_spec': {}}, {'resumed': True}, {'error': 'failed'}, {'cleanup': 'unknown'}):
        value.update(host_task={'policy_hash': 'test'}, contract_hash='abc')
        assert preview(value) == value


def test_preview_keeps_l3_failure():
    body = dict(host_task={'records': [1]}, levels={'L2': True, 'L3': False}, passed=False,
                source='candidate.py', verification_purpose='explore', validity='degraded')
    result = preview(body)
    assert result['passed'] is False and result['validity'] == 'degraded'
    assert 'code_file' in result['final_hint'] and result['source'] == body['source']
    assert body['host_task']['records'] == [1]


def test_usage_counts_multiple_calls_and_cache_once(tmp_path):
    path = tmp_path/'events'
    events = [dict(type='status', phase='step_start', step=1)]
    for i in range(2):
        events.extend([dict(type='tool_call', callId=i, tool='operator_verify'),
                       dict(type='tool_result', callId=i)])
    events.extend([dict(type='status', phase='step_end', usage=dict(inputTokens=5, outputTokens=3,
                      cacheReadTokens=7, totalTokens=15)),
                   dict(type='status', phase='turn_end', reason=dict(kind='completed'))])
    path.write_text(''.join(json.dumps(e)+'\n' for e in events))
    summary = analyze(path)
    assert len(summary['steps'][0]['receipts']) == 2
    assert summary['steps'][0]['input_with_cache'] == 12
    assert summary['totals']['totalTokens'] == 15
