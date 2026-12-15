"""P2 diagnostic probe: freeze a proposed rule, then run matched repair arms."""
import argparse
import json
from pathlib import Path
import sys

from benchmarks.experiments.v014.audit import require, task_state, verified_candidate
from benchmarks.experiments.v08.failure_replay import _case_rows
from benchmarks.kernelbench.run import model
from operator_agent.core.run_contract import code_hash, digest
from .campaign import Campaign, LIMIT, MODEL, PER_REQUEST, read
from .diagnostic_rule import CHECKS, automatic, development, facts, manual, parse_rule, rule_prompt
from .p2_cases import cases
from .policy import BASE, promote, repair_prompt

ARMS = ('off', 'manual', 'auto')
LABELS = dict(rename=True, loop=True, scale=False, padding=False, fixed=False)
TASKS = tuple(k for k in LABELS if k != 'fixed')


def plan(samples):
    return dict(schema='stride-rule-v1', source=digest(samples), prompt=code_hash(rule_prompt(samples)),
                model=MODEL, provider='scnet', effort='low', max_output=LIMIT, max_request=PER_REQUEST,
                max_calls=25, hardware='H20', python='3.12', base=BASE, checks=CHECKS,
                probes=[dict(**f.manifest(), expected=f.case['expected'], missing_stride=LABELS[f.name])
                        for f in cases()], arms=ARMS, order='alternating, reversed on confirmation',
                gate='all diagnostic labels correct and P0 gain vs both other arms twice',
                scope='rank-two Triton, full numerical suite with verified layouts, advisory only')


def confusion(diagnoses, arm):
    require(diagnoses.keys() == LABELS.keys(), 'Missing probe')
    counts = dict(tp=0, fp=0, tn=0, fn=0)
    for name, positive in LABELS.items():
        hit = bool(diagnoses[name]['hints'][arm])
        counts[('t' if hit == positive else 'f') + ('p' if hit else 'n')] += 1
    return counts


def evaluate(rows, matrix):
    if any(r['status'] == 'unresolved' for group in rows.values() for r in group.values()):
        return dict(comparisons=None, eligible=False, reason='incomplete_model_receipt')
    gains = {arm: promote(rows[arm], rows['auto'], tasks=TASKS) for arm in ('off', 'manual')}
    return dict(comparisons=gains, eligible=matrix['auto']['fp'] == matrix['auto']['fn'] == 0
                and all(win for win, _ in gains.values()))


def timings(root, stages, *, include_probes=False):
    tags = ['dev/probes/'+n for n in LABELS] if include_probes else []
    tags.extend(f'dev/{stage}/{arm}/{n}/gpu' for stage, group in stages.items()
                for arm, results in group.items() for n, r in results.items() if 'source' in r)
    seconds = {}
    for tag in tags:
        records = task_state(root/tag/'run')['records']
        seconds[tag] = round(sum(r['finished_epoch'] - r['reserved_epoch'] for r in records), 3)
    return seconds


class Probe(Campaign):
    def __init__(self, root, audit=False):
        super().__init__(root, audit)
        self.unresolved = {}

    def repair_fixture(self, key, policy, f, observation):
        # On explicit resume, quarantine a rejected tool turn with no submission.
        # Never treat it as a verified receipt, generate a replacement, or promote.
        name = key+'/model'
        work = self.root/name
        if (work/'usage.json').is_file() and read(work/'usage.json').get('confirmed') is False:
            prompt = repair_prompt(policy, f, observation)
            request, usage = read(work/'request.json'), read(work/'usage.json')
            events = model.harness.session_events(work/'events')
            calls = [e for e in events if e.get('type') == 'tool_call']
            results = [e for e in events if e.get('type') == 'tool_result']
            ends = [e['reason'] for e in events if e.get('phase') == 'turn_end']
            steps = [e['usage'] for e in events if e.get('phase') == 'step_end']
            require((work/'prompt.txt').read_text() == prompt and request['model'] == MODEL
                    and request['effort'] == 'low' and request['limit'] == LIMIT
                    and type(request['bound']) is int and 0 < request['bound'] <= PER_REQUEST
                    and usage['charged'] == request['bound'] and usage['steps'] == steps
                    and len(calls) == len(results) == len(ends) == 1 and results[0]['status'] == 'error'
                    and results[0]['callId'] == calls[0]['callId'] and ends[0]['kind'] == 'error'
                    and not any(e.get('type') in ('text', 'final') and e.get('text') for e in events)
                    and not (work.parent/'gpu').exists(), 'Unresolved turn requires inspection')
            self.unresolved[name] = dict(prompt_hash=code_hash(prompt), events_hash=digest(events),
                                         reserved=request['bound'], tool=calls[0]['tool'], steps=steps)
            print('Unresolved, no resubmission', name, flush=True)
            return dict(status='unresolved', tokens=None, evidence={})
        return super().repair_fixture(key, policy, f, observation)

    def diagnose(self, f, rule):
        key = 'dev/probes/' + f.name
        result = self.check(key, f, f.source, seed=f.name != 'fixed')
        if f.name == 'fixed':
            require(result['status'] == 'passed', 'Correct control did not pass')
        receipt = verified_candidate(self.root/key/'run/verify-1/candidate.py')
        rows = _case_rows(receipt)
        flags = facts(f, f.source, rows)
        hint, reason = manual(f, receipt)
        return dict(source=code_hash(f.source), contract=f.contract.hash, receipt=digest(receipt),
                    observation=result, flags=flags, manual_reason=reason,
                    hints=dict(off='', manual=hint, auto=automatic(rule, flags)))

    def compare(self, stage, probes, diagnoses, *, tasks=TASKS):
        rows = {arm: {} for arm in ARMS}
        for i, f in enumerate(probes):
            if f.name not in tasks:
                continue
            d = diagnoses[f.name]
            for arm in (ARMS if (i + (stage != 'screen')) % 2 == 0 else ARMS[::-1]):
                hint = d['hints'][arm]
                policy = dict(BASE, repair=BASE['repair'] + (' Diagnostic hypothesis: ' + hint if hint else ''))
                key = f'dev/{stage}/{arm}/{f.name}'
                rows[arm][f.name] = self.repair_fixture(key, policy, f, d['observation'])
        self.bind('dev/'+stage+'/trial.json', rows)
        return rows

    def run_probe(self, samples):
        spec = plan(samples)
        self.bind('plan.json', spec)
        self.bind('development.json', samples)
        raw, _ = self.ask('dev/rule/model', rule_prompt(samples))
        rule = parse_rule(raw)
        self.bind('dev/rule/trial.json', dict(rule=rule, inputs=spec['source'], plan=digest(spec)))
        probes = cases()
        diagnoses = {f.name: self.diagnose(f, rule) for f in probes}
        self.bind('dev/probes/trial.json', diagnoses)
        matrix = {arm: confusion(diagnoses, arm) for arm in ARMS}
        print('Diagnostics', matrix, flush=True)
        screen = self.compare('screen', probes, diagnoses)
        initial = evaluate(screen, matrix)
        confirm = self.compare('confirm', probes, diagnoses) if initial['eligible'] else {}
        final = evaluate(confirm, matrix) if confirm else None
        decision = dict(screen=initial, confirm=final, selected='auto' if final and final['eligible'] else 'off',
                        evidence=digest([rule, diagnoses, screen, confirm]))
        self.bind('selection.json', decision)
        require(len(self.calls) + len(self.unresolved) <= spec['max_calls'], 'Call limit exceeded')
        seconds = timings(self.root, dict(screen=screen, confirm=confirm), include_probes=True)
        report = dict(plan=spec, rule=rule, diagnoses=diagnoses, confusion=matrix, screen=screen,
                      confirm=confirm, selection=decision, verification_seconds=seconds,
                      calls=self.calls, unresolved=self.unresolved,
                      reserved=sum(r['reserved'] for r in self.unresolved.values()),
                      charged=sum(r['tokens'] for r in self.calls.values()))
        self.bind('report.json', report)
        print('Selected', decision['selected'], 'charged', report['charged'])
        return report


def supplement(root, report, *, audit):
    """One separate, reverse-order block for incomplete tasks. Never changes selection."""
    missing = [n for n in TASKS if any(report['screen'][a][n]['status'] == 'unresolved' for a in ARMS)]
    total = len(report['calls']) + len(report['unresolved']) + len(ARMS) * len(missing)
    require(missing and total <= report['plan']['max_calls'], 'No incomplete block or insufficient allowance')
    run = Probe(root/'supplement', audit=audit)
    run.args.text_only = True
    plan = dict(main=digest(report), tasks=missing, order='reverse screen', for_selection=False,
                text_only=True)
    run.bind('plan.json', plan)
    rows = run.compare('supplement', cases(), report['diagnoses'], tasks=missing)
    seconds = timings(run.root, dict(supplement=rows))
    removed = {}
    for key in [*run.calls, *run.unresolved]:
        req = read(run.root/key/'request.json')
        require(req.get('text_only') is True, 'Expected text-only supplemental request')
        removed[key] = req['removed_tools']
    data = dict(plan=plan, removed_tools=removed, supplement=rows, calls=run.calls, unresolved=run.unresolved,
                reserved=sum(r['reserved'] for r in run.unresolved.values()), verification_seconds=seconds,
                charged=sum(r['tokens'] for r in run.calls.values()))
    run.bind('report.json', data)
    print('Supplement only, charged', data['charged'])
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--p1', type=Path, required=True)
    parser.add_argument('--supplement', action='store_true',
                        help='After the main report, independently repeat incomplete blocks in reverse order')
    mode = parser.add_mutually_exclusive_group()
    for flag in ('execute', 'resume', 'audit'):
        mode.add_argument('--'+flag, action='store_true')
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 12):
        parser.error('Use Python 3.12')
    samples = development(args.p1.resolve())
    if not (args.execute or args.resume or args.audit):
        print(json.dumps(plan(samples), indent=2))
        return
    root = args.root.resolve()
    experiment = Probe(root, audit=args.audit)
    if args.supplement and args.execute:
        parser.error('Use --resume --supplement on a completed main run')
    if args.execute or args.resume:
        model.settings(experiment.args)
    if args.execute:
        root.mkdir(mode=0o700, parents=True)
    elif not (root/'plan.json').is_file():
        parser.error('Missing comparison plan')
    if args.supplement and not (root/'report.json').is_file():
        parser.error('Supplement requires a completed main report')
    report = experiment.run_probe(samples)
    if args.supplement:
        supplement(root, report, audit=args.audit)


if __name__ == '__main__':
    main()
