"""Offline audit of the two P4.2 trials. Export only experiment evidence."""
import argparse
import json
from pathlib import Path

from .optimize import ROOT, read, sha
from .paired_trial import qualified, summary
from .proposal import CAP, parse


def require(condition, label):
    if not condition:
        raise ValueError(label)


def audit(w):
    base = (w/'base.py').read_text()
    frozen = read(ROOT/'docs/v016/p35.json')['stages'][-1]
    turns, billing, scores, used = [], [], [], 0
    for key in ('turn1', 'turn2_truncated', 'turn2'):
        work = w/key
        usage, request = read(work/'usage.json'), read(work/'request.json')
        step, = usage['steps']
        require(request['model'] == 'DeepSeek-V4.1-Flash-1017-Event' and request['effort'] == 'low'
                and request['limit'] == 8192, 'Model settings')
        require(usage['confirmed'] and usage['charged'] == step['totalTokens'] ==
                sum(step.get(k,0) for k in ('inputTokens','outputTokens','cacheReadTokens','cacheWriteTokens'))
                and 0 < usage['charged'] <= request['bound'] <= CAP-used, 'Usage drift')
        used += usage['charged']
        text = (work/'prompt.txt').read_text()
        require(text.endswith(base), 'Parent drift')
        evidence = json.loads(text[:-len(base)].strip().splitlines()[-1])
        billing.append(dict(key=key, prompt_hash=sha(work/'prompt.txt'), usage=step, request=request))
        if key == 'turn2_truncated':
            require(step['outputTokens'] == request['limit'] and not (work/'candidate.py').exists(),
                    'Unexpected second candidate')
            continue
        data, src = parse(base, (work/'answer.json').read_text())
        require((work/'candidate.py').read_text() == src, 'Patch drift')
        exp = read(work/'experiment.json')
        bound = read(w/'run/experiments'/(exp['id']+'.json'))
        require(bound['status'] == 'verified' and bound['child_source_hash'] == sha(work/'candidate.py')
                and bound['parent_source_hash'] == frozen['source_hash']
                and bound['child_verification_round'] == len(turns)+2
                and exp['metric_prediction'] == dict(metric=data['metric'],direction=data['direction']),
                'Unbound trial')
        turns.append(dict(key=key, evidence=evidence, proposal=data, source_hash=sha(work/'candidate.py')))
    comparison = read(w/'turn1/comparison.json')
    for obs in comparison['observations']:
        path = w/'run'/f"profile-{obs['profile_id']}"/'receipt.json'
        require(sha(path) == obs['receipt_sha256'] and read(path)['source_hash'] == obs['source_hash'],
                'NCU receipt drift')
    for i, file in enumerate(('base','child1','child2','final'),1):
        if not (w/file).exists():
            break
        v = read(w/f'run/verify-{i}/result.json')
        m = next(row['metrics'] for row in v['verdicts'] if row['level']=='L3')
        c = next(row['metrics']['correctness'] for row in v['verdicts'] if row['level']=='L2')
        require(v['source_hash'] == read(w/file)['source_hash'] and v['implementation_stable']
                and v['contract_hash'] == frozen['contract_hash']
                and len(c['cases']) == 9 and all(r['verdict']=='passed' for r in c['cases']),
                'Verification drift')
        scores.append(dict(stage=file, source_hash=v['source_hash'], levels=v['levels'],
                           validity=v['validity'], ms=m['median_time_ms'], speedup=m['speedup_vs_baseline']))
    require(scores[1]['source_hash'] == turns[0]['source_hash']
            and scores[2]['source_hash'] == turns[1]['source_hash'], 'Wrong candidate')
    pairs = summary(qualified(w), w/'pairs')
    probes = {}
    if len(scores) == 4:
        require(scores[-1]['source_hash'] == sha(w/'generated.py') == frozen['source_hash'], 'Rollback drift')
        for mode, size in [('fresh',6),('stress',2)]:
            probe = read(w/(mode+'.json'))
            require(probe['source_hash']==scores[-1]['source_hash'] and len(probe['results'])==size,
                    'Probe drift')
            probes[mode] = probe['results']
    return dict(cap=CAP, used=used, remaining=CAP-used, billing=billing, trials=turns,
                scores=scores, comparison=comparison, timing=pairs, probes=probes)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    data = audit(p.parse_args().root)
    require(len(data['scores']) == 4, 'Missing final')
    print(json.dumps(data, allow_nan=False, indent=2))
