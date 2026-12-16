"""Replay natural34 prepare arguments offline. Never invoke a model or run candidate code."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from operator_agent.app import hitl_tools, mcp_server
from operator_agent.core.contract import freeze_from_task
from operator_agent.decide.reference_contract import PROFILE_FUSED_LN_RESIDUAL
from operator_agent.execute.host_task_budget import POLICY
from . import natural34
from .p1 import model, read, require


def original_calls(events):
    outcomes = {e['callId']: e for e in events if e.get('type') == 'tool_result'}
    for event in events:
        if event.get('type') != 'tool_call' or event['tool'] != 'mcp__operator__operator_prepare':
            continue
        outcome = outcomes[event['callId']]
        text = str(outcome.get('result', ''))
        if outcome['status'] == 'completed':
            kind = 'accepted'
        elif '内建 profile 不适用于' in text:
            kind = 'profile_refused'
        elif '不认识的键' in text:
            kind = 'unknown_parameter'
        elif '不能改目录补额度' in text:
            kind = 'host_guard'
        else:
            raise ValueError('Unclassified historical prepare result')
        yield kind, event['input']


def replay_one(args, before, session, run):
    # Match the original transport's budget override. Use a fresh directory even
    # for retries so a newly accepted call cannot influence the next replay.
    payload = dict(args, host_budget=session['budget'], run_dir=str(run))
    try:
        result = mcp_server._call_tool('operator_prepare', payload)
    except hitl_tools.ToolError as error:
        require(not any((run/name).exists() for name in
                ('run.json', 'contract.json', 'declaration.json', 'journal.jsonl', 'seed.py', 'seed.json', POLICY)),
                'Rejected prepare left a task behind')
        return error.code
    body = json.loads(result['content'][0]['text'])
    policy = read(run/POLICY)
    require(body['ok'] and body['host_task']['reserved'] == 0, 'Prepare spent verification credit')
    if before == 'profile_refused':
        decl = read(run/'declaration.json')
        canonical = hitl_tools.build_task(dict(decl, request='fused_layernorm_residual'))
        require(body['correctness_profile'] == PROFILE_FUSED_LN_RESIDUAL
                and len(policy['required_case_ids']) == 32
                and body['contract_hash'] == freeze_from_task(canonical).hash,
                'Fused reference, suite or contract changed')
    if before == 'accepted':
        if hitl_tools.TOOL_VERSION == 37 and args['operator'] == 'attention' and not args.get('attention_tail'):
            # The only permitted change is appending the exact noncausal tail.
            from operator_agent.decide.correctness_profiles import attention_suite, restore_legacy_attention
            task = hitl_tools.build_task(read(run/'declaration.json'))
            current = freeze_from_task(task)
            require(current.hash == body['contract_hash'] and current.correctness_suite.digest() == attention_suite().digest(),
                    'Incomplete new Attention suite')
            restore_legacy_attention(task)
            require(freeze_from_task(task).hash == session['contract'], 'Historical Attention contract drift')
        else:
            require(body['contract_hash'] == session['contract'], 'Previously accepted contract changed')
        if session['with_l3']:
            require(policy.get('stop_after') == body['host_task'].get('stop_after') == 'L2',
                    'Unintended performance dispatch is still possible')
    return 'accepted'


def report(root):
    require(hitl_tools.TOOL_VERSION in (35, 36, 37), 'Unsupported prepare version')
    campaign = natural34.report(root)
    changes, prior_l3, retried = {}, Counter(), []
    with TemporaryDirectory() as folder, patch.dict(os.environ, OPERATOR_AGENT_WORKFLOW='host',
                                                   OPERATOR_AGENT_INSTALLED_PY312='1'):
        for task, sessions in campaign['tasks'].items():
            for key, session in sessions.items():
                events = model.harness.session_events(root/'p2'/task/key/'events')
                rows = []
                for i, (before, args) in enumerate(original_calls(events)):
                    if before == 'host_guard':
                        after = 'not_dispatched'
                    else:
                        run = Path(folder)/task/key/str(i)
                        after = replay_one(args, before, session, run)
                        if after in ('seed_source_path', 'seed_source_placeholder'):
                            retry = dict(args)
                            del retry['seed_source']
                            require(replay_one(retry, before, session, run) == 'accepted',
                                    'Removing the invalid seed did not allow a retry')
                            retried.append(task+'/'+key)
                    rows.append([before, after])
                    if before == 'accepted' and session['with_l3']:
                        require(after == 'accepted', 'Former L3 task no longer prepares')
                        prior_l3['sessions'] += 1
                        for record in session['rounds']:
                            if 'L3' in record.get('levels', {}):
                                prior_l3[record['purpose']] += 1
                changes[task+'/'+key] = rows
    totals = {}
    for rows in changes.values():
        for before, after in rows:
            totals.setdefault(before, Counter())[after] += 1
    return dict(source='natural34', tool_version=hitl_tools.TOOL_VERSION, sessions=len(changes),
                replayed=sum(len(v) for v in changes.values()) - totals.get('host_guard', {}).get('not_dispatched', 0),
                transitions=totals, accepted_after_omitting_seed=retried,
                prior_l3_now_capped=prior_l3, calls=changes)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    print(json.dumps(report(parser.parse_args().root.resolve()), indent=2, ensure_ascii=False))
