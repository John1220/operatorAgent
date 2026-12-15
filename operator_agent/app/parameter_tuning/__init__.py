"""Host-side parameter search over trusted operator adapters.

The adapter measures complete batches against the sealed parent. Scores are
paired latency reductions in percent. Only host verification can promote code.
"""
import json
from pathlib import Path

from .. import host_workflow as host
from .ranking import search


def tune(run_dir, parent_round, configs, workloads, adapter, *, hypothesis, change,
         backend='ssh', **policy):
    """Plan through the normal host decision and seal one composite proposal.

    adapter.measure(parent, mode, subset, stage, output) checks correctness
    and returns per-key scores. adapter.build_candidate(parent, choices) accepts None
    for workloads that must keep their parent parameters.
    """
    run, _, contract = host.prepared_task(Path(run_dir))
    parent, receipt, _ = host._verification_materials(run, contract, backend, parent_round)
    if not receipt['levels'].get('L2'):
        raise ValueError('Tuning requires a correct parent')
    opt = host.context(run, phase='optimize', backend=backend, verification_round=parent_round,
                       hypothesis=hypothesis, expected_metric_change='decrease latency',
                       change_description=change)['context']['optimization']
    exp = opt['experiment']
    if (opt['decision']['action'] != 'design_experiment'
            or exp['parent_source_hash'] != host.code_hash(parent)
            or exp['parent_verification_round'] != parent_round):
        raise ValueError('Host did not authorize this experiment')
    out = run/'tuning'/exp['id']
    out.mkdir(parents=True, mode=0o700)
    plan = dict(schema='operator-parameter-search-v1', experiment_id=exp['id'],
                contract_hash=contract.hash, parent_round=parent_round,
                parent_hash=exp['parent_source_hash'], configs=configs,
                workloads=list(workloads), policy=policy)

    def save(name, data):
        host.write_once_artifact(out/name, json.dumps(data, sort_keys=True, allow_nan=False).encode())

    save('plan.json', plan)

    def measure(mode, keys, stage):
        return adapter.measure(parent, mode, {k: configs[k] for k in keys}, stage, out)

    results = search(configs, workloads, measure, **policy)
    choices = {m: configs[r['winner']] if r['winner'] is not None else None for m,r in results.items()}
    source = adapter.build_candidate(parent, choices) if any(v is not None for v in choices.values()) else parent
    if not isinstance(source, str) or not source.strip():
        raise ValueError('Invalid rendered candidate')
    host.write_once_artifact(out/'candidate.py', source.encode())
    decision = dict(experiment_id=exp['id'], parent_hash=plan['parent_hash'],
                    source_hash=host.code_hash(source), results=results, changed=source != parent)
    save('selection.json', decision)
    return decision, out/'candidate.py'


def verify_selection(run_dir, decision, submit):
    """Pass only the sealed proposal to the host verifier, then check its event."""
    import re
    run = Path(run_dir)
    key = decision['experiment_id']
    if not re.fullmatch('[0-9a-f]{32}', key):
        raise ValueError('Invalid experiment id')
    out = run/'tuning'/key
    candidate = out/'candidate.py'
    event = run/'experiments'/(key+'.json')
    before = json.loads(event.read_text())
    if (not decision['changed'] or decision != json.loads((out/'selection.json').read_text())
            or host.code_hash(candidate.read_text()) != decision['source_hash']
            or before['parent_source_hash'] != decision['parent_hash']
            or before['status'] not in ('planned', 'observed')):
        raise ValueError('Missing or stale proposal')
    result = submit(candidate, experiment_id=key)
    after = json.loads(event.read_text())
    if (after['status'] != 'verified' or after['child_source_hash'] != decision['source_hash']
            or result['source_hash'] != decision['source_hash']
            or after['child_verification_round'] != result['round']):
        raise ValueError('Unbound experiment result')
    return result
