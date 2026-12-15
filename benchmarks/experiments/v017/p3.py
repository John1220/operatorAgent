"""P3: paired, bounded two-submission repair with a shared measured first attempt."""
import argparse
import json
from pathlib import Path
import sys

from benchmarks.experiments.v014.audit import require, task_state
from benchmarks.kernelbench.run import ROOT, model
from operator_agent.core.run_contract import code_hash, digest
from .campaign import Campaign, LIMIT, MODEL, PER_REQUEST, read
from .policy import BASE, promote, repair_prompt
from .replay import DEV, Fixture
from .traces import snapshot
from .workflow import ARMS, PAGES, edit, pages, parse_action, patch_prompt, review_prompt


def plan():
    return dict(schema='paired-workflow-v1', model=MODEL, provider='scnet', effort='low',
                hardware='H20', python='3.12', text_only=True,
                tasks=[Fixture.load(n).manifest() for n in DEV], baseline=BASE,
                per_arm_task=dict(calls=3, submissions=2, explore=2, final=1,
                                  max_request=PER_REQUEST, max_output=LIMIT, tokens=3*PER_REQUEST),
                first='P0 sealed seed feedback; one new shared attempt per task',
                arms=ARMS, order='alternate by task, reverse on confirmation',
                fixed='review then examples then repair', adaptive=['read','reproduce','submit','stop'],
                pages=PAGES, success='automatic keep only after independent final, otherwise stop on final failure',
                gate='P0 promotion on full costs, require repeat gain on same checkpoints in new sessions',
                supplement='P0 initial failed checkpoint only if fresh first has no second-stage comparison; excluded',
                max_new_requests=18)


def seeds(root):
    archive = Campaign(root, audit=True)
    result = {n: archive.observe(n) for n in DEV}
    public = read(ROOT/'docs/v017/p0-inputs.json')['observations']
    require(all(result[n] == public[n] for n in DEV), 'Historical seed drift')
    return result


def totals(arms):
    """Attribute the first attempt to each workflow, never twice to the actual bill."""
    return {a: dict(passed=sum(r['status'] == 'passed' for r in group.values()),
                    tasks=len(group), tokens=sum(r['tokens'] for r in group.values()),
                    calls=sum(r['calls'] for r in group.values()),
                    submissions=sum(r['submissions'] for r in group.values()),
                    duplicates=sum(r['reason'] == 'duplicate' for r in group.values()),
                    first_success_calls={n: r['calls'] if r['status'] == 'passed' else None
                                         for n, r in group.items()})
            for a, group in arms.items()}


class TextCampaign(Campaign):
    """Metered text requests and isolated H20 submissions for paired trials."""
    def __init__(self, root, limits, audit=False):
        super().__init__(root, audit)
        self.limits = limits
        self.args.text_only = True
        self.seconds = {}
        self.answers = {}

    def ask(self, key, prompt):
        require(len(self.calls) < self.limits['max_new_requests'], 'Request budget')
        answer, cost = super().ask(key, prompt)
        req = read(self.root/key/'request.json')
        require(req.get('text_only') is True, 'Expected pure text')
        self.answers[key] = answer
        return answer, cost

    def submit(self, key, f, source, answer, seen):
        candidate, status = edit(source, answer, seen)
        if not candidate:
            return dict(status='failed', reason=status, rounds=[])
        result = self.check(key, f, candidate)
        records = task_state(self.root/key/'run')['records']
        self.seconds[key] = round(sum(r['finished_epoch']-r['reserved_epoch'] for r in records), 3)
        passed = result['status'] == 'passed'
        reason = 'keep' if passed else 'final_failed' if len(records) > 1 else 'explore_failed'
        print(key, reason, [r['cases_passed'] for r in result['rounds']], flush=True)
        return dict(result, reason=reason)


class Workflow(TextCampaign):
    def __init__(self, root, p0, audit=False):
        super().__init__(root, plan(), audit)
        self.p0 = p0

    def first(self, observations):
        shared = {}
        for name in DEV:
            f = Fixture.load(name)
            key = 'dev/first/'+name
            text, tokens = self.ask(key+'/model', repair_prompt(BASE, f, observations[name]))
            r = self.submit(key+'/gpu', f, f.source, text, {code_hash(f.source)})
            shared[name] = dict(r, tokens=tokens)
        self.bind('dev/first/trial.json', shared)
        return shared

    def checkpoint(self, f, first, *, historical=False):
        if historical:
            archive = Campaign(self.p0, audit=True)
            first = archive.repair('dev/0/'+f.name, BASE, f.name, archive.observe(f.name))
            expected = read(ROOT/'docs/v017/p0.json')['history'][0]['results'][f.name]
            require(first == expected, 'P0 checkpoint drift')
            work = self.p0/'dev/0'/f.name/'gpu'
        else:
            work = self.root/'dev/first'/f.name/'gpu'
        _, before = snapshot(self.p0/'seeds'/f.name, code_hash(f.source))
        source, after = snapshot(work, first['source'])
        summary, available = pages(f, source, before, after, first['evidence'])
        replay = [dict(case=r['case_id'], verdict=r['verdict'], bad=r['metrics'].get('bad_elements'),
                       max_error=r['metrics'].get('max_error')) for r in after]
        return dict(first=first, source=source, summary=summary, pages=available, replay=replay)

    def branch(self, key, arm, f, state):
        first = state['first']
        source = state['source']
        feedback = first['evidence']
        available = state['pages']
        review = review_prompt(f, source, state['summary'], feedback, list(available), arm)
        answer, spent = self.ask(key+'/review', review)
        trace = dict(parent=first['source'], checkpoint=digest(state), tokens=first['tokens']+spent,
                     calls=2, submissions=1, status='failed', rounds=[])
        if answer is None:
            return dict(trace, reason='review_output_limit')
        try:
            choice = parse_action(answer, arm, available)
        except ValueError:
            return dict(trace, reason='invalid_action')
        action = choice['action']
        trace['decision'] = choice
        if action == 'stop':
            return dict(trace, reason='stop')
        if action == 'submit':
            text = json.dumps(choice['edits'])
        else:
            evidence = state['replay'] if action == 'reproduce' else available[choice['page']]
            trace['evidence_hash'] = digest(evidence)
            text, tokens = self.ask(key+'/patch', patch_prompt(f, source, feedback, choice, evidence))
            trace['tokens'] += tokens
            trace['calls'] += 1
        trace['submissions'] += 1
        result = self.submit(key+'/gpu', f, source, text, {code_hash(f.source), first['source']})
        return dict(trace, **result)

    def compare(self, stage, checkpoints, shared):
        results = {a: {} for a in ARMS}
        for i, name in enumerate(DEV):
            if name not in checkpoints:
                if stage != 'supplement':
                    for arm in ARMS:
                        results[arm][name] = dict(shared[name], calls=1, submissions=1, shared=True)
                continue
            order = ARMS if (i + (stage == 'confirm')) % 2 == 0 else ARMS[::-1]
            for arm in order:
                key = f'dev/{stage}/{arm}/{name}'
                results[arm][name] = self.branch(key, arm, Fixture.load(name), checkpoints[name])
        caps = self.limits['per_arm_task']
        for group in results.values():
            for row in group.values():
                require(all(0 < row[k] <= caps[k] for k in ('calls', 'submissions', 'tokens')),
                        'Workflow exceeded allowance')
        self.bind('dev/'+stage+'/trial.json', results)
        return results

    def run_workflow(self):
        spec = self.limits
        self.bind('plan.json', spec)
        observations = seeds(self.p0)
        self.bind('observations.json', observations)
        shared = self.first(observations)
        current = {n: self.checkpoint(Fixture.load(n), r) for n, r in shared.items()
                   if r['reason'] == 'explore_failed'}
        self.bind('checkpoints.json', current)
        screen = self.compare('screen', current, shared)
        gain, reason = promote(screen['fixed'], screen['adaptive'])
        confirm = self.compare('confirm', current, shared) if gain else {}
        repeat = promote(confirm['fixed'], confirm['adaptive']) if gain else None
        decision = dict(screen=reason, confirm=repeat[1] if repeat else None,
                        selected='adaptive' if repeat and repeat[0] else 'fixed',
                        evidence=digest([shared, screen, confirm]))
        self.bind('main.json', decision)
        # The supplement is intentionally excluded from both promotion decisions.
        historical = {n: self.checkpoint(Fixture.load(n), None, historical=True) for n in DEV if n not in current}
        self.bind('historical.json', historical)
        extra = self.compare('supplement', historical, shared) if historical else {}
        self.bind('selection.json', decision)
        report = dict(plan=spec, shared=shared, screen=screen, confirm=confirm, supplement=extra,
                      totals=dict(screen=totals(screen), confirm=totals(confirm), supplement=totals(extra)),
                      selection=decision, verification_seconds=self.seconds, calls=self.calls,
                      charged=sum(r['tokens'] for r in self.calls.values()))
        self.bind('inputs.json', dict(seeds=observations, checkpoints=current, historical=historical,
                                      answers=self.answers))
        self.bind('report.json', report)
        print('Selected', decision['selected'], 'charged', report['charged'])
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--p0', type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    for flag in ('execute', 'resume', 'audit'):
        mode.add_argument('--'+flag, action='store_true')
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 12):
        parser.error('Use Python 3.12')
    root = args.root.resolve()
    run = Workflow(root, args.p0.resolve(), args.audit)
    if not (args.execute or args.resume or args.audit):
        seeds(run.p0)
        print(json.dumps(plan(), indent=2))
        return
    if args.execute or args.resume:
        model.settings(run.args)
    if args.execute:
        root.mkdir(mode=0o700, parents=True)
    elif not (root/'plan.json').is_file():
        parser.error('Missing workflow plan')
    run.run_workflow()


if __name__ == '__main__':
    main()
