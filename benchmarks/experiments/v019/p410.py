"""Offline decision check on the unmodified P4.8 archive. Never submit a new tool."""
import argparse
from contextlib import contextmanager, ExitStack
from copy import deepcopy
import json
from pathlib import Path
from unittest.mock import patch

from benchmarks.experiments.v018.p1 import ROOT, read, require, sha
from operator_agent.core.run_contract import digest
from operator_agent.execute import host_task_budget as hb, search_policy
from operator_agent.execute.backend_ownership import cleanup_state
from . import p3, p4, p41, p42, p44, p48, p49

TARGET = p4.DOCS/'p410.json'
CHANGED = ('operator_agent/app/tool_calls.py', 'operator_agent/execute/host_task_budget.py',
           'operator_agent/execute/search_policy.py','operator_agent/app/hitl_tools.py',
           'operator_agent/execute/shared_gpu.py','operator_agent/execute/remote_executor.py')


def current_path(path):
    # Hash keys use the sealed P4.8 layout. Production now groups all search files.
    for name in ('search_policy', 'search_identity', 'shared_gpu'):
        if path == f'operator_agent/execute/{name}.py':
            filename = '__init__' if name == 'search_policy' else name
            return ROOT/f'operator_agent/execute/search_policy/{filename}.py'
    return ROOT/path


@contextmanager
def frozen_runtime(root):
    """The original controls hash the then-current checkout. Use the sealed B tree for those files."""
    tree = root/'pack/runtime/2'
    require(p3.tree_hash(tree) == read(p48.TARGET)['trees']['2'], 'P4.8 runtime drift')
    with ExitStack() as stack:
        for module in (p4, p42, p44, p48):
            stack.enter_context(patch.object(module, 'ROOT', tree))
        yield


def replay(root):
    historical = p49.replay(root)
    require(historical == read(p49.TARGET), 'Original P4.9 replay changed')
    cfg = read(p48.TARGET)
    frozen = {**cfg['schedule'], **cfg['treatment']}
    current = {p: sha(current_path(p)) for p in frozen}
    require({p for p,v in current.items() if frozen[p] != v} == set(CHANGED), 'Unexpected code changes')
    # Counterfactual at the very first lost credit. Do not use the next reservation or the final
    # to choose a response. Only then test the recorded next request against that response.
    run = root/'attention-4/attention/4-2/run'
    states, _ = p49.prefix_states(run, True)
    state = deepcopy(states[3])
    last = state['records'][-1]
    owner = last['owner_invocation_id']
    folder = run/'tool-calls'/owner
    body = json.loads(read(folder/'result.json')['content'][0]['text'])
    event = body['device_event']
    require(last['status']=='failed' and last['gpu_lease_owner']==owner==body['invocation_id']
            and body['verification_reserved'] and event['stage']=='launch'
            and event['reason']==body['error']=='gpu_busy'
            and event['execution']==cleanup_state(folder,owner)=='not_started'
            and not any(folder.glob('owned-session-ready-*')), 'Unverified launch')
    policy, ledger = read(run/hb.POLICY), read(run/hb.MODEL_STATE)
    before = p49.gate(run,policy,ledger,state,8,None)
    last['launch_refusal'] = event['reason']
    after = p49.gate(run,policy,ledger,state,8,None)
    code = read(folder/'request.json')['arguments']['code']
    repeat = p49.gate(run,policy,ledger,state,9,dict(code=code, verification_purpose='explore'))
    final = p49.gate(run,policy,ledger,state,9,dict(verification_purpose='final'))
    require(before['action']=='check_arguments' and not before['can_finalize']
            and before['best']==after['best']==2 and before['exploration_left']==after['exploration_left']==1
            and after['can_finalize'] and after['early'] and after['feedback']=='device_unavailable'
            and repeat['gate']=='search_unstarted_repeat' and final['authorized']=='early_gain',
            'Charge or decision drift')
    return dict(schema='operator-search-p410-v1', version=search_policy.VERSION,
                p49=digest(historical), old={p:frozen[p] for p in CHANGED}, new={p:current[p] for p in CHANGED},
                before=before, after=after, same_candidate=repeat['gate'], final=final['authorized'],
                reservations=len(state['records']), refunds=0, new_executions=0)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--write',action='store_true')
    args=parser.parse_args()
    data=replay(args.root.resolve())
    if args.write:
        p3.save(TARGET,data)
    require(read(TARGET)==data,'Replay drift')
    print(json.dumps(data,indent=2))
