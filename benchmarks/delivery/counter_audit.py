"""Audit completed DSH sessions using tool order and independently checked comparisons."""
import argparse
import json
import re
from pathlib import Path

from .autonomous_prompt import experiment_summary


def _read(path):
    return json.loads(path.read_bytes())


def _calls(work):
    rows = [json.loads(line) for line in (work/'session-stdout.jsonl').read_text().splitlines()
            if line.strip()]
    results = {r['callId']: (i, r) for i, r in enumerate(rows) if r['type'] == 'tool_result'}
    for i, row in enumerate(rows):
        if row['type'] == 'tool_call':
            end, result = results.get(row['callId'], (None, {}))
            # DSH truncates tool JSON. Only use the complete manifest path in its prefix.
            match = re.search(r'"evidence"\s*:\s*"[^"]*/profile-(\d+)/complete\.json"',
                              str(result.get('result', '')))
            yield dict(tool=row['tool'].split('__')[-1], args=row.get('input') or {},
                       start=i, end=end, ok=result.get('status') == 'completed',
                       profile_id=int(match[1]) if match else None)


def _decisions(run, calls):
    contexts = []
    for path in (run/'contexts').glob('*.json'):
        opt = _read(path).get('optimization')
        if opt and opt.get('experiment'):
            exp = opt['experiment']
            if exp['id'] != path.stem:
                raise ValueError('context experiment mismatch')
            contexts.append((exp['created_at'], exp, opt['decision']))
    optimize = [c for c in calls if c['ok'] and c['tool'] == 'operator_context'
                and c['args'].get('phase') == 'optimize']
    contexts.sort(key=lambda x: x[0])
    if len(set(t for t, _, _ in contexts)) != len(contexts) or len(contexts) != len(optimize):
        raise ValueError('cannot align optimize contexts')
    for call, (_, exp, decision) in zip(optimize, contexts):
        if exp['parent_verification_round'] != call['args'].get('verification_round'):
            raise ValueError('optimize round mismatch')
        yield call, exp, decision


def _followed(link, start, calls, pair):
    if not pair:
        return False
    steps = link.get('capture_steps', [])
    if len(steps) != link['captures_needed']:
        return False
    for role in ('parent', 'child'):
        if link.get(role + '_profile_id') not in (None, pair[role]['profile_id']):
            return False
    for call in calls:
        args = call['args']
        if not (call['ok'] and call['start'] > start and call['tool'] == 'operator_context'
                and args.get('phase') == 'profile_compare'
                and args.get('experiment_id') == link['experiment_id']
                and args.get('verification_round') == link['child_round']
                and args.get('parent_profile_id') == pair['parent']['profile_id']
                and args.get('profile_id') == pair['child']['profile_id']):
            continue
        pending = list(steps)
        for capture in calls:
            a = capture['args']
            if not (capture['ok'] and start < capture['start'] < capture['end'] < call['start']
                    and capture['tool'] == 'operator_profile' and a.get('kind', 'ncu') == 'ncu'):
                continue
            for step in pending:
                if (capture['profile_id'] == pair[step['role']]['profile_id']
                        and a.get('verification_round') == step['verification_round']
                        == pair[step['role']]['verification_round']
                        and a.get('metric_group', 'basic') == step['metric_group']
                        and a.get('case_index', 0) == step.get('case_index', 0)):
                    pending.remove(step)
                    break
        if not pending:
            return True
    return False


def measure(calls, decisions, pairs):
    records = {}
    for end, decision in decisions:
        if decision.get('action') == 'verify_counter_hypothesis':
            link = decision['link']
            eid = link['experiment_id']
            if eid not in records:
                records[eid] = dict(experiment_id=eid, captures_needed=link['captures_needed'],
                                    followed=_followed(link, end, calls, pairs.get(eid)))
    return dict(opportunities=len(records), followed=sum(r['followed'] for r in records.values()),
                records=list(records.values()))


def revision_trace(contexts, calls, verified, revisions):
    """Count only a later registration, never the request that first saw the advice."""
    offered = {}
    for call, exp, decision in contexts:
        eid = exp['id']
        if eid in verified:
            for prior, row in offered.items():
                if row.get('next_experiment') or call['start'] <= row['end']:
                    continue
                if not any(c['tool'] == 'operator_verify' and c['ok'] and c['start'] > call['end']
                           and c['args'].get('experiment_id') == eid for c in calls):
                    continue
                hypothesis = call['args'].get('hypothesis') or ''
                prediction = call['args'].get('metric_prediction') or {}
                if (hypothesis != exp.get('bottleneck_hypothesis')
                        or prediction != exp.get('metric_prediction')):
                    continue
                row.update(next_experiment=eid, next_round=verified[eid],
                           cited=prior in hypothesis, next_metric=prediction.get('metric'))
        revision = decision.get('revision')
        if revision:
            prior = revision['experiment_id']
            if revision == revisions.get(prior):
                offered.setdefault(prior, dict(experiment_id=prior, end=call['end'],
                                               metric=revision['metric'], l3=revision['l3']))
    return [{k: v for k, v in row.items() if k != 'end'} for row in offered.values()]


def analyse(work):
    work = Path(work).resolve()
    run = work/'session/run'
    evidence = _read(work/'dsh-evidence.json')
    final = evidence['final']
    summary = experiment_summary(run, final, include_reviews=True)
    from operator_agent.generate.optimize_diagnoser import counter_revision
    pairs = {}
    revisions = {}
    trials = []
    for trial in summary['trials']:
        status = trial['counter_check']
        prediction = trial['prediction'] or {}
        row = dict(parent=trial['parent'], child=trial['child'], counter_check=status,
                   prediction=prediction, child_ms=trial['l3'].get('child_median_time_ms'),
                   parent_delta_pct=trial['l3'].get('parent_delta_pct'))
        trials.append(row)
        if 'review' not in trial:
            continue
        eid = trial['experiment_id']
        record, report = trial['review']
        parent, child = report['observations']
        revisions[eid] = counter_revision([(record, report)], record['child_source_hash'])
        row['outcome'] = report['l3']['outcome']
        row['counters'] = {k: v for k, v in (report['counters']['delta'] or {}).items()
                           if k in (prediction.get('metric'), 'l2_hit_pct')}
        pairs[eid] = dict(parent=parent, child=child)

    def timing(number):
        result = _read(run/f'verify-{number}/result.json')
        metrics, = [v['metrics'] for v in result['verdicts'] if v['level'] == 'L3']
        return dict(source_hash=result['source_hash'], median_ms=metrics['candidate_median_time_ms'],
                    speedup=metrics['speedup_vs_baseline'], validity=metrics['measurement_validity'])

    calls = list(_calls(work))
    contexts = list(_decisions(run, calls))
    decisions = [(c['end'], decision) for c, exp, decision in contexts]
    verified = {t['experiment_id']: t['child'] for t in summary['trials']}
    trace = revision_trace(contexts, calls, verified, revisions)
    profiles = run/'profiles.json'
    entries = _read(profiles)['entries'] if profiles.exists() else []
    return dict(session=work.name, arm=evidence.get('counter_arm'), model=evidence['model'],
                wall_s=round(evidence['wall_s'], 2), model_steps=evidence['model_steps'],
                tool_calls=len(calls), failed_calls=sum(not c['ok'] for c in calls),
                optimize_contexts=len(decisions), checked_pairs=len(pairs),
                captures=[dict(kind=e.get('kind', 'ncu'), status=e['status'],
                               wall_s=e.get('wall_s'))
                          for e in entries],
                seed=timing(1), final=timing(final['round']), final_levels=summary['final_levels'],
                seed_retained=summary['seed_retained'], trials=trials,
                **(dict(revisions=trace) if trace or evidence.get('prompt_variant') == 'revision' else {}),
                **measure(calls, decisions, pairs))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sessions', nargs='+', type=Path)
    print(json.dumps([analyse(work) for work in parser.parse_args().sessions], indent=2))
