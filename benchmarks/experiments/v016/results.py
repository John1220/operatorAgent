"""Summarize matched P3 runs without storing model traces or machine paths."""
import argparse
import json
from pathlib import Path

from benchmarks.kernelbench.run import ROOT, sha


def read(path):
    return json.loads(path.read_text())


def summarize(root, name):
    work = root/name
    usage = read(work/'usage.json')
    request = read(work/'request.json')
    if not usage['confirmed'] or request['effort'] != 'low' or request['limit'] != 17000:
        raise ValueError('Unconfirmed usage or different configuration')
    row = dict(arm=name, request=request, usage=usage['steps'][0],
               prompt_hash=sha(work/'prompt.txt'), status=(work/'status').read_text())
    if not (work/'candidate.py').exists():
        if row['status'] != 'OutputLimit' or row['usage']['outputTokens'] != request['limit']:
            raise ValueError('Unexpected model failure')
        return row
    parent = read(ROOT/'docs/v016/p2.json')[int(name.startswith('scale'))]
    if row['status'] != sha(work/'candidate.py'):
        raise ValueError('Candidate drift')
    check = work/'h20'
    for i, phase in enumerate(('explore', 'final'), 1):
        receipt = read(check/'run'/f'verify-{i}'/'result.json')
        if receipt['source_hash'] != row['status']:
            raise ValueError('Scored a different candidate')
        if receipt['contract_hash'] != parent['bindings']['contract_hash']:
            raise ValueError('Different contract from P2')
        verdict = next((v for v in receipt['verdicts'] if v['level'] == 'L2'), {})
        c = verdict.get('metrics', {}).get('correctness', {})
        if receipt['levels'].get('L2') and (c['suite_hash'] != parent['suite_hash']
                or len(c['cases']) != parent['case_count']
                or any(r['verdict'] != 'passed' for r in c['cases'])):
            raise ValueError('Inconsistent suite result')
        row[phase] = dict(contract_hash=receipt['contract_hash'], levels=receipt['levels'],
                          cases={r['case_id']: r['verdict'] for r in c.get('cases', [])})
        if not receipt['levels'].get('L2'):
            return row
    probe = read(check/'holdout.json')
    if probe['source_hash'] != row['status'] or len(probe['results']) != 6:
        raise ValueError('Holdout binding drift')
    row['holdout'] = probe['results']
    stress = read(check/'stress.json')
    if stress['source_hash'] != row['status'] or len(stress['results']) != 2:
        raise ValueError('Stress binding drift')
    row['posthoc_stress'] = stress['results']
    return row


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    rows = [summarize(args.root, name) for name in ('seedA', 'seedB', 'scaleB', 'scaleA')]
    print(json.dumps(dict(budget=100000, used=sum(r['usage']['totalTokens'] for r in rows),
                          runs=rows), indent=2))
