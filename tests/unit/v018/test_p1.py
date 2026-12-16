import json

import pytest

from benchmarks.experiments.v018 import audit, p1


def test_fixed_inputs_only_change_mask():
    decl, seed = p1.inputs('attention')
    assert decl['attention_tail']
    original = (p1.ROOT/'docs/v016/p35_candidate.py').read_text()
    assert seed != original
    assert seed.replace('offs_m[:, None] >= offs_n[None, :]',
                        'offs_m[:, None] >= (start_n + offs_n)[None, :]') == original
    assert p1.inputs('matmul')[0]['shapes'] == [[8205, 5921, 2949]]
    assert p1.inputs('softmax')[0] == p1.inputs(p1.CONTROL)[0]
    assert not p1.inputs('softmax')[1] and p1.inputs(p1.CONTROL)[1]


def test_all_dispatches_and_cache_count_once(tmp_path):
    work = tmp_path
    (work/'run').mkdir()
    tools = ['mcp__operator__'+name for name in p1.read(p1.PLUGIN/'manifest.json')['host_tools']]
    request = dict(model=p1.MODEL, effort='low', limit=p1.LIMIT, tools=tools, dedicated=True, automatic=False)
    path = work/'requests.jsonl'
    path.write_text((json.dumps(request)+'\n')*2)
    first = dict(inputTokens=100, outputTokens=3, cacheReadTokens=15, totalTokens=118)
    last = dict(inputTokens=23, cacheWriteTokens=2, outputTokens=9, totalTokens=34)
    events = [dict(type='tool_call', tool='mcp__operator__operator_prepare', input={}),
              dict(phase='step_end', usage=first), dict(phase='step_end', usage=last),
              dict(phase='turn_end', reason=dict(kind='completed'))]
    (work/'events').write_text('\n'.join(map(json.dumps, events)))
    record = dict(model=p1.MODEL, provider='scnet', status='answered', usage=last)
    (work/'run/host-model-budget.json').write_text(json.dumps(dict(records=[record])))
    m = audit.measure(work, 'operator')
    assert (m['calls'], m['totalTokens'], m['tool_calls']) == (2, 152, 1)
    path.write_text(json.dumps(request)+'\n')
    with pytest.raises(ValueError, match='dispatch'):
        audit.measure(work, 'operator')


@pytest.mark.parametrize('bad', [{}, {'inputTokens': 1, 'totalTokens': 2},
                                 {'inputTokens': -2, 'outputTokens': 5, 'totalTokens': 3},
                                 {'inputTokens': True, 'totalTokens': 1}])
def test_do_not_estimate_missing_usage(bad):
    with pytest.raises(ValueError, match='usage'):
        audit.tokens(bad)


def test_softmax_control_excluded_from_totals(tmp_path, monkeypatch):
    (tmp_path/p1.CONTROL).mkdir()

    def inspect(work, task, arm):
        initial = dict(source='seed', failed={}, primary={})
        return dict(gpu='h20', contract=task, suite=task, rounds=[initial], calls=2, totalTokens=5,
                    tool_calls=1, final_pass=task != 'attention', repairs=1, inputTokens=4,
                    outputTokens=1, cacheReadTokens=0, cacheWriteTokens=0)

    monkeypatch.setattr(audit, 'inspect', inspect)
    result = audit.report(tmp_path)
    assert len(result['pairs']) == 4
    assert result['totals']['generic']['totalTokens'] == 15
    assert result['totals']['operator']['final_pass'] == 2
