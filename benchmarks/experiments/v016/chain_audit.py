"""Rebuild P3.5 lineage from local artifacts, without running kernels or inference."""
import argparse
import json
import os
from pathlib import Path

from .chain import BUDGET, ROOT, apply_edits, pair, project, read, sha


def require(condition, message):
    if not condition:
        raise ValueError(message)


def audit(root):
    os.environ['OPERATOR_AGENT_WORKFLOW'] = 'host'
    case = read(ROOT/'benchmarks/repro/attention_causal_20261109/case.json')
    source = case['origin']['source_hash']
    stages, edits, probes = [], [], {}
    used = 0
    expanded_hash = None
    final = 'repaired' if (root/'turn2').exists() else 'expanded'
    for name in ('seed', 'original', 'expanded', 'repaired'):
        parent = root/name
        current = sha(parent/'generated.py')
        require(current == source, 'Broken source chain')
        for index in range(1, 3 if name == final else 2):
            receipt = read(parent/'run'/f'verify-{index}'/'result.json')
            contract = receipt['contract_hash']
            if name == 'expanded' and index == 1:
                expanded_hash = contract
                require(contract != case['contract_hash'], 'Missing expanded suite')
            require(contract == (expanded_hash or case['contract_hash']), 'Contract drift')
            phase = 'explore' if index == 1 else 'final'
            require(receipt['source_hash'] == current and read(parent/phase)['source_hash'] == current,
                    'Changed verification source')
            c = next(v for v in receipt['verdicts'] if v['level'] == 'L2')['metrics']['correctness']
            cases = {r['case_id']: r['verdict'] for r in c['cases']}
            require(len(cases) == (9 if expanded_hash else 8), 'Incomplete suite')
            require(receipt['levels']['L2'] == (name not in ('seed', 'expanded') or name == final),
                    'Unexpected intermediate verdict')
            stages.append(dict(stage=name, phase=phase, contract_hash=contract,
                               source_hash=current, levels=receipt['levels'], cases=cases))
        if name == final:
            break
        if name == 'original':
            continue
        work = root/('turn1' if name == 'seed' else 'turn2')
        report = read(work/'diagnosis.json')
        require(project(parent) == report, 'Diagnosis drift')
        src, prompts = pair(parent)
        require(prompts['B'] == (work/'prompt.txt').read_text(), 'Prompt drift')
        reply = (work/'answer.json').read_text()
        require(apply_edits(src, reply) == (work/'candidate.py').read_text(), 'Edit drift')
        source = sha(work/'candidate.py')
        usage, request = read(work/'usage.json'), read(work/'request.json')
        step, = usage['steps']
        billed = sum(step.get(k, 0) for k in ('inputTokens', 'cacheReadTokens', 'cacheWriteTokens', 'outputTokens'))
        require(usage['confirmed'] and request['effort'] == 'low'
                and request['model'] == 'DeepSeek-V4.1-Flash-1017-Event'
                and usage['charged'] == step['totalTokens'] == billed
                and usage['charged'] <= request['bound'] <= BUDGET-used, 'Invalid billing')
        used += usage['charged']
        edits.append(dict(parent=current, candidate=source, diagnosis=report['findings'],
                          request=request, usage=usage, edits=json.loads(reply.strip().removeprefix('`' * 3 + 'json').removesuffix('`' * 3)),
                          prompt_hash=sha(work/'prompt.txt')))
    expected = dict(fresh=[(n, c) for n in (1001, 2049, 3584) for c in (False, True)],
                    stress=[(1024, False), (1025, False)])
    for mode, pairs in expected.items():
        probe = read(root/final/(mode+'.json'))
        observed = [(r['length'], r['causal']) for r in probe['results']]
        require(probe['source_hash'] == source and observed == pairs, 'Probe drift')
        probes[mode] = probe['results']
    return dict(budget=BUDGET, used=used, stages=stages, turns=edits, probes=probes)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    print(json.dumps(audit(p.parse_args().root.resolve()), indent=2))
