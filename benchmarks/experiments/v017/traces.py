"""Reconstruct the P0 development patches without opening any held-out run."""
from collections import Counter
from difflib import unified_diff
import json

from benchmarks.experiments.v014.audit import require, verified_candidate
from benchmarks.experiments.v08.failure_replay import _case_rows
from benchmarks.kernelbench.run import ROOT
from operator_agent.core.run_contract import code_hash, digest
from .campaign import Campaign, read
from .policy import BASE, revision_prompt
from .replay import DEV, Fixture


def transitions(suite, before, after):
    ids = {case.case_id for case in suite.cases}

    def index(rows):
        by_id = {r['case_id']: r['verdict'] for r in rows}
        require(len(by_id) == len(rows) and by_id.keys() <= ids, 'Invalid case identity')
        return by_id

    old, new = index(before), index(after)
    labels = {('failed', 'passed'): 'fixed', ('failed', 'failed'): 'persistent',
              ('passed', 'failed'): 'regression', ('passed', 'passed'): 'stable'}
    cases = {}
    groups = Counter()
    for case in suite.cases:
        name = case.case_id
        pair = old.get(name), new.get(name)
        label = labels.get(pair, 'unknown')
        if pair[0] == 'not_run' and pair[1] in ('passed', 'failed'):
            label = 'previously_unrun'
        cases[name] = dict(before=pair[0], after=pair[1], change=label)
        groups[case.layout, case.inputs.tensors[0].shape[-1], *pair] += 1
    return dict(cases=cases, groups=[dict(layout=k[0], width=k[1], before=k[2], after=k[3], count=v)
                                     for k, v in groups.items()])


def snapshot(work, expected):
    path = work/'run/verify-1/candidate.py'
    receipt = verified_candidate(path)
    source = path.read_bytes().decode()
    require(receipt['source_hash'] == code_hash(source) == expected, 'Source drift')
    return source, _case_rows(receipt)


def reconstruct(root):
    archive = Campaign(root, audit=True)
    history = read(ROOT/'docs/v017/p0.json')['history']
    observations = {name: archive.observe(name) for name in DEV}
    traces = []
    for i, trial in enumerate(history):
        key = 'dev/' + str(i)
        archive.bind(key+'/trial.json', trial)
        for name in DEV:
            run = key+'/'+name
            result = archive.repair(run, trial['policy'], name, observations[name])
            require(result == trial['results'][name], 'Development archive mismatch')
            fixture = Fixture.load(name)
            parent = code_hash(fixture.source)
            src, before = snapshot(root/'seeds'/name, parent)
            child, after = snapshot(root/run/'gpu', result['source'])
            diff = ''.join(unified_diff(src.splitlines(True), child.splitlines(True),
                                        fromfile='seed', tofile='candidate', n=0))
            traces.append(dict(trial=i, task=name, parent=parent, child=result['source'], diff=diff,
                               **transitions(fixture.contract.correctness_suite, before, after)))
    return dict(history=history, observations=observations, traces=traces)


def prompts(data):
    a = revision_prompt(digest(BASE), data['history'], data['observations'])
    expected = [(i, n) for i in range(len(data['history'])) for n in DEV]
    require([(t['trial'], t['task']) for t in data['traces']] == expected, 'Invalid development traces')

    def view(field):
        return json.dumps([dict(trial=t['trial'], task=t['task'], **{field: t[field]})
                           for t in data['traces']], separators=(',', ':'))

    b = a + '\nDevelopment edits (zero-based trial index, relative to original seed): ' + view('diff')
    c = b + '\nCase counts by input layout, last dimension and outcome: ' + view('groups')
    return dict(A=a, B=b, C=c)
