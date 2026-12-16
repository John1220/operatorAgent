"""Read-only v0.18 replay. No DSH request, GPU, journal append or timestamp reset."""
import argparse
import json
import os
from unittest.mock import patch
from pathlib import Path

from operator_agent.app.hitl_tools import _sealed_final
from operator_agent.app.host_workflow import prepared_task, reply_size, resume, resume_preview
from operator_agent.execute.host_task_budget import _candidate_progress, freeze_candidate_plan, HostTaskLimits
from .p1 import read, require
from .results import task_state


def replay(work):
    run = work/'run'
    limits = HostTaskLimits.from_dict(read(run/'host-task-policy.json')['limits'])
    records = task_state(run)['records']
    plan = freeze_candidate_plan(dict(level='L3', files=[str(work/f'{i:02}.py') for i in range(1,11)]),
                                 limits, records[0]['source_hash'])
    for n in range(1, 12):
        state = _candidate_progress(plan, records[:n])
        require(state['completed']==n-1, 'Coverage drift')
        if n<=10:
            require(state['next_candidate']['source_hash']==records[n]['source_hash'], 'Wrong next candidate')
    result = resume(run,backend='ssh')
    # Reconstruct the v33 wire projection from the very same live snapshot.
    previous = {k:v for k,v in result['host_task'].items() if k not in ('records_count','unfinished_records')}
    previous['candidates'] = result['candidates']
    old = reply_size(dict(result, host_task=previous))
    _, _, contract = prepared_task(run)
    with patch.dict(os.environ, OPERATOR_AGENT_REQUIRED_GPU_UUID=read(work/'setup.json')['gpu']):
        _, selection = _sealed_final(run, contract, result['host_task'], dict(backend='ssh', host='h20'))
    require(selection['actual_source']==records[-1]['source_hash'], 'Selected source drift')
    preview = resume_preview(result)
    new = reply_size(preview)
    require(result['best_candidate']==preview['best_candidate'] and result['final_selection']==preview['final_selection']
            and result['next_action']==preview['next_action'], 'Changed delivery decision')
    return dict(covered=state['completed'], old_units=old, new_units=new,
                reduction_pct=round((1-new/old)*100,1), recommended_round=result['final_selection']['recommended_round'])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    root=parser.parse_args().root.resolve()
    print(json.dumps({arm:replay(root/arm) for arm in ('standard','operator')},indent=2))
