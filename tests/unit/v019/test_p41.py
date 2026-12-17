"""The public projection keeps P4's actual outcomes separate from replay decisions."""
from collections import Counter
import json
import re

from benchmarks.experiments.v018.p1 import read
from benchmarks.experiments.v019 import p41, p4_audit
from operator_agent.app.host_workflow import CONTEXT_REPLY_LIMIT
from operator_agent.core.run_contract import digest


def test_replayed_every_slot_and_kept_failures_separate():
    old, replay = read(p4_audit.TARGET), read(p41.TARGET)
    assert replay['source'] == digest(old)
    rows = replay['slots']
    assert len(rows) == 24 and sum(r['calls'] for r in rows.values()) == 251
    assert sum(r['verifications'] for r in rows.values()) == 81
    for task, group in old['tasks'].items():
        for name, slot in group['slots'].items():
            row = rows[task+'/'+name]
            assert row['arm'] == slot['arm'] and row['failure'] == slot['failure']
            assert row['recovery_eligible'] == (row['arm']=='B' and slot['failure']=='output_limit')
            assert row['calls'] == slot['costs']['calls'] and row['verifications'] == len(slot['rounds'])
            for kind, tool in [('contexts','context'), ('proposals','verify')]:
                expected = [(s['step'],s.get('error','admit')) for s in slot['costs']['trace']
                            if s['tool']==tool and (tool=='verify' or s.get('phase')=='optimize')
                            and s.get('error') != 'directory_guard']
                assert [(c['step'],c['original']) for c in row[kind]] == expected
    assert sum(r['recovery_eligible'] for r in rows.values()) == 5
    assert not re.search(r'GPU-[a-f0-9]{8}|/(?:Users|home|data3|private|var|tmp)/|Bearer |api_key|kb-[\da-f]{32}',
                         json.dumps(replay), re.I)


def test_regression_gates_on_p4():
    rows = read(p41.TARGET)['slots']
    contexts = [c for row in rows.values() for c in row['contexts']]
    for c in contexts:
        if c['original'] in ('context_too_large','admit'):
            assert c['gate']=='admit' and c['inline'] <= CONTEXT_REPLY_LIMIT
        else:
            assert c['gate']==c['original']
    assert sum(c['original']=='context_too_large' for c in contexts) == 17
    assert sum(c['gate']=='admit' for c in contexts) == 84
    attempts = [c for row in rows.values() if row['arm']=='B' for c in row['proposals']]
    changed = [c for c in attempts if c['original']=='search_direction']
    assert Counter(c['gate'] for c in changed) == {'admit':6, 'search_change':3, 'search_experiment':1}
    assert all(c['axis'] in ('num_warps','num_stages') for c in changed if c['gate']=='admit')
    assert sum(c['original']=='admit' and c['gate']=='search_change' for c in attempts) == 2
    assert all(c['gate']=='search_change' for c in attempts if c['axis']=='multiple')
    finals = [c for c in attempts if c['purpose']=='final']
    assert len(finals)==7 and all(c['gate']=='admit' for c in finals)
    early, = [c for c in finals if c['original']=='search_final']
    assert early['reason']=='early_gain' and early['parent']==2 and early['step']==19
