"""Two-generation search, frozen decisions and a family-separated transfer panel."""
import argparse
import json
from pathlib import Path
import sys
import time

from benchmarks.experiments.v014.audit import require, task_state
from benchmarks.kernelbench.run import model
from operator_agent.core.run_contract import code_hash, digest
from .campaign import MODEL, PER_REQUEST, read
from .p2_cases import fixture
from .p31 import IdleCampaign, cases
from .policy import BASE, parse_policy, promote, repair_prompt

ARMS = ('fixed', 'independent', 'inherited')
DEV = ('address', 'padding')
TEST = ('scale', 'family', 'cross')
LIMIT = 4096
PREFIX = ('Self-contained text only. No tools, files or shell access. Return only the requested JSON, '
          'without markup or explanation. Keep reasoning short.\n')


def fixtures():
    address, scale, padding = cases()
    family = fixture('family', Path(__file__).with_name('p4_family.py.txt').read_text(),
                     'softmax', 'fp16')
    # Padding contributes after centering only when the width is not a power of two.
    want = family.case['expected']
    want['levels']['L2'] = False
    tail = 'auto-cols33-rows8-fp16-random-contiguous'
    want['passing_cases'].remove(tail)
    want['failing_cases'].append(dict(case_id=tail))
    cross = fixture('cross', Path(__file__).with_name('p4_cross.py.txt').read_text(),
                    'relu', 'fp16', stride=True)
    return {f.name: f for f in (address, padding, scale, family, cross)}


def plan():
    tasks = fixtures()
    require(len({code_hash(f.source) for f in tasks.values()}) == len(tasks), 'Repeated source')
    return dict(schema='frozen-transfer-v1', model=MODEL, provider='scnet', effort='low',
                python='3.12', hardware='H20', text_only=True, max_new_requests=42,
                per_call=dict(max_output=LIMIT, request=PER_REQUEST), base=BASE, prefix=PREFIX,
                development=DEV, evaluation=TEST, arms=ARMS, shared='base development panel',
                tasks={k: dict(**f.manifest(), expected=f.case['expected']) for k, f in tasks.items()},
                generations=2, repeats=2, attempts=1, order='rotate by task and reverse second repeat',
                proposal='parent and its own development panel only; independent always restarts at base',
                gate='P0 promotion required in both panels; invalid or unchanged actions use their slot',
                independent='best eligible by total passes then tokens then earlier generation',
                transfer='freeze before test; require both repeats against independent on unseen family')


def proposal(parent, observations):
    require(set(observations) == set(DEV), 'Development only')
    traces = []
    for panel in parent['panels']:
        require(set(panel) == set(DEV), 'Development only')
        traces.append({name: {k: row.get(k) for k in ('tokens', 'reason', 'evidence')}
                       for name, row in panel.items()})
    return (PREFIX + 'Improve a reusable repair policy for Triton kernels. Follow the parent review '
            'guidance. Preserve solved tasks. Solve more or reduce total repair tokens by at least '
            '10% at equal nonzero coverage. Change repair guidance and review method. Do not include '
            'task names, identifiers, literal patches, shapes or case IDs. No changes to grading, '
            'budget or tools. Return an object with exactly four fields: repair (instruction, 1-800 '
            'characters), review (instruction, 1-400 characters), examples (integer 1-8 failed cases '
            'to show), controls (integer 0-4 passing cases to show).\nParent policy: '
            + json.dumps(parent['policy'], sort_keys=True) + '\nInitial observations: '
            + json.dumps(observations, sort_keys=True) + '\nParent results: ' + json.dumps(traces, sort_keys=True))


def decision(parent, child):
    require(len(parent['panels']) == len(child['panels']) == 2, 'Incomplete repeats')
    checks = [promote(a, b, tasks=DEV) for a, b in zip(parent['panels'], child['panels'], strict=True)]
    return dict(accepted=all(ok for ok, _ in checks), reasons=[why for _, why in checks])


def rank(record):
    rows = [r for panel in record['panels'] for r in panel.values()]
    return -sum(r['status'] == 'passed' for r in rows), sum(r['tokens'] for r in rows), record['generation']


def choose(history):
    base = history['fixed'][0]
    independent = [r for r in history['independent'] if r['accepted']]
    inherited = [r for r in history['inherited'] if r['accepted']]
    return dict(fixed=base, independent=min(independent, key=rank, default=base),
                inherited=inherited[-1] if inherited else base)


def evaluate(history, results, calls):
    chosen = choose(history)
    costs = {}
    for arm in ARMS:
        billed = {k: v['tokens'] for k, v in calls.items() if k.split('/')[1] == arm}
        review = sum(v for k, v in billed.items() if k.endswith('/review'))
        dev = sum(v for k, v in billed.items() if k.startswith('dev/')) - review
        test = sum(v for k, v in billed.items() if k.startswith('test/'))
        costs[arm] = dict(review=review, development_repairs=dev, evaluation=test, total=review+dev+test)
    require(sum(x['total'] for x in costs.values()) == sum(v['tokens'] for v in calls.values()), 'Cost drift')
    line = history['inherited']
    consecutive = (len(line) == 2 and all(r['accepted'] for r in line)
                   and line[1]['parent'] == line[0]['hash'])
    comparisons = {}
    for arm in ('fixed', 'independent'):
        comparisons[arm] = {}
        for task in TEST:
            # A different review string or a larger, unused evidence window can
            # change the policy hash without changing anything the solver saw.
            distinct = chosen[arm]['hash'] != chosen['inherited']['hash'] and all(
                calls[f'test/{arm}/0/{i}/{task}/model']['prompt_hash'] !=
                calls[f'test/inherited/0/{i}/{task}/model']['prompt_hash'] for i in range(2))
            checks = [promote({task: a[task]}, {task: b[task]}, tasks=(task,))
                      for a, b in zip(results[arm], results['inherited'], strict=True)]
            require(len(checks) == 2, 'Missing transfer repeat')
            comparisons[arm][task] = dict(distinct=distinct,
                                          reasons=[why for _, why in checks],
                                          repeated_gain=distinct and all(ok for ok, _ in checks))
    return dict(costs=costs, consecutive=consecutive, comparisons=comparisons,
                cross_gain=comparisons['independent']['cross']['repeated_gain'])


class Transfer(IdleCampaign):
    reverse_devices = True

    def __init__(self, root, audit=False):
        super().__init__(root, plan(), audit)
        self.args.max_output = LIMIT
        self.tasks = fixtures()
        self.observations = {}

    def measure(self, names, stage):
        for name in names:
            f = self.tasks[name]
            key = stage + '/seeds/' + name
            self.observations[name] = self.check(key, f, f.source, seed=True)
            records = task_state(self.root/key/'run')['records']
            self.seconds[key] = round(sum(r['finished_epoch']-r['reserved_epoch'] for r in records), 3)
        self.bind(stage+'/seeds/trial.json', {n: self.observations[n] for n in names})

    def panel(self, stage, arms, names, generation):
        panels = {arm: [{}, {}] for arm in arms}
        for repeat in range(2):
            for i, name in enumerate(names):
                f = self.tasks[name]
                keys = [a for a in ARMS if a in arms]
                j = (i+generation) % len(keys)
                order = keys[j:] + keys[:j]
                for arm in order[::-1] if repeat else order:
                    key = f'{stage}/{arm}/{generation}/{repeat}/{name}'
                    policy = arms[arm]['policy']
                    message = PREFIX + repair_prompt(policy, f, self.observations[name])
                    answer, tokens = self.ask(key+'/model', message)
                    result = self.submit(key+'/gpu', f, f.source, answer, {code_hash(f.source)})
                    panels[arm][repeat][name] = dict(result, tokens=tokens)
        return panels

    def search(self):
        base = dict(generation=0, policy=BASE, hash=digest(BASE))
        base['panels'] = self.panel('dev', {'fixed': base}, DEV, 0)['fixed']
        self.bind('dev/fixed/trial.json', base)
        history = dict(fixed=[base], independent=[], inherited=[])
        spent = dict.fromkeys(ARMS, 0)
        for gen in (1, 2):
            previous = choose(history)
            candidates = {}
            for arm in ARMS[1:] if gen == 1 else ARMS[:0:-1]:
                parent = base if arm == 'independent' else previous[arm]
                key = f'dev/{arm}/{gen}'
                text, cost = self.ask(key+'/review', proposal(parent, self.observations))
                entry = dict(generation=gen, parent=parent['hash'], review=cost, accepted=False)
                try:
                    policy = parse_policy(text or '')
                    require(any(repair_prompt(policy, self.tasks[n], self.observations[n]) !=
                                repair_prompt(parent['policy'], self.tasks[n], self.observations[n])
                                for n in DEV), 'Unchanged repair')
                except ValueError:
                    entry.update(reasons=['invalid_or_unchanged'])
                else:
                    entry.update(policy=policy, hash=digest(policy))
                    candidates[arm] = entry
                history[arm].append(entry)
            panels = self.panel('dev', candidates, DEV, gen) if candidates else {}
            for arm in ARMS[1:]:
                current = history[arm][-1]
                if arm in candidates:
                    current['panels'] = panels[arm]
                    parent = base if arm == 'independent' else previous[arm]
                    current.update(decision(parent, current))
                spent[arm] += current['review'] + sum(r['tokens'] for p in current.get('panels', [])
                                                      for r in p.values())
                current['cumulative'] = spent[arm]
                self.bind(f'dev/{arm}/{gen}/trial.json', current)
                print('Generation', gen, arm, current['reasons'], flush=True)
        return history

    def run(self):
        self.bind('plan.json', self.limits)
        self.measure(DEV, 'dev')
        history = self.search()
        chosen = choose(history)
        lock = dict(history=digest(history), selected={k: v['hash'] for k, v in chosen.items()})
        self.bind('selection.json', lock)
        self.measure(TEST, 'test')
        results = self.panel('test', chosen, TEST, 0)
        report = evaluate(history, results, self.calls)
        self.bind('inputs.json', dict(observations=self.observations, answers=self.answers))
        elapsed = round(time.time() - (self.root/'plan.json').stat().st_mtime, 3)
        if (self.root/'report.json').exists():
            elapsed = read(self.root/'report.json')['elapsed_seconds']
        report.update(plan=self.limits, history=history, frozen=lock, evaluation=results, calls=self.calls,
                      verification_seconds=self.seconds, elapsed_seconds=elapsed,
                      charged=sum(r['tokens'] for r in self.calls.values()))
        self.bind('report.json', report)
        print('Consecutive', report['consecutive'], 'transfer', report['cross_gain'], 'charged', report['charged'])
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    mode = parser.add_mutually_exclusive_group()
    for flag in ('execute', 'resume', 'audit'):
        mode.add_argument('--'+flag, action='store_true')
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 12):
        parser.error('Use Python 3.12')
    root = args.root.resolve()
    experiment = Transfer(root, audit=args.audit)
    if not (args.execute or args.resume or args.audit):
        print(json.dumps(experiment.limits, indent=2))
        return
    if args.execute or args.resume:
        model.settings(experiment.args)
    if args.execute:
        root.mkdir(mode=0o700, parents=True)
    elif not (root/'plan.json').is_file():
        parser.error('Missing plan')
    experiment.run()


if __name__ == '__main__':
    main()
