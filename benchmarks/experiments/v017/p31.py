"""P3.1: three small FP16 probes for optional evidence acquisition."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from benchmarks.experiments.v014.audit import require, verified_candidate
from benchmarks.experiments.v08.failure_replay import _case_rows
from benchmarks.kernelbench.run import model
from operator_agent.core.run_contract import code_hash, digest
from .campaign import LIMIT, MODEL, PER_REQUEST, read
from .p2_cases import fixture
from .p3 import TextCampaign
from .policy import promote
from .replay import verify
from .workflow import pages, parse_action

ARMS = ('direct', 'full', 'adaptive')
MENU = ('launch', 'examples', 'pairs')
TASKS = ('address', 'scale', 'padding')
TEXT_PROTOCOL = ('This is a self-contained text-only experiment. No shell, files or external tools are '
                 'available. Any omitted context is intentional. Use only the information here and the '
                 'JSON actions specified below. Return exactly one bare JSON object, no other text, '
                 'markup, XML tags or tool calls.\n')


def cases():
    base = Path(__file__).with_name('p31_softmax.py.txt').read_text()
    sources = (base.replace('step = X.stride(1)', 'step = 1'),
               base.replace('gain = 1.0', 'gain = X.stride(1)'),
               base.replace('other=-float("inf")', 'other=0.0'))
    return [fixture(n, src, 'softmax', 'fp16', stride=True, tail=n == 'padding')
            for n, src in zip(TASKS, sources, strict=True)]


def split_source(source):
    start = source.index('def _parameters(')
    end = source.index('def kernel(')
    require(start < end, 'Unexpected source structure')
    return source[:start] + '# _parameters definition omitted here\n\n' + source[end:], source[start:end]


def plan(explicit=False):
    spec = dict(schema='evidence-selection-v1', model=MODEL, provider='scnet', effort='low',
                text_only=True, hardware='H20', python='3.12', max_new_requests=12,
                per_task_arm=dict(max_output=LIMIT, request=PER_REQUEST, calls=2, submissions=1,
                                  explore=1, final=1), pages=MENU,
                tasks=[dict(**f.manifest(), expected=f.case['expected']) for f in cases()],
                order={n: ARMS[i:]+ARMS[:i] for i, n in enumerate(TASKS)},
                comparison='one-shot summary, one-shot all pages, optional single read then submit',
                informative='launch on matched first two; last task is a visible-fault control',
                gate='exploratory only; require active lookup, no loss of solved tasks and >=10% cheaper '
                     'at equal nonzero coverage against both controls for a savings signal')
    if explicit:
        spec.update(schema='evidence-selection-explicit-v1', prefix=TEXT_PROTOCOL,
                    order={n: seq[::-1] for n, seq in spec['order'].items()})
    return spec


def prompt(f, initial, mode, evidence=None, *, explicit=False):
    require(mode in (*ARMS, 'after_read'), 'Unsupported mode')
    source, _ = split_source(f.source)
    instructions = ('Fix this FP16 Triton row softmax on H20. Preserve the public ABI, arbitrary strides '
                    'and tails, FP32 accumulation. No library fallback or test specialization. '
                    'One patch only. Keep the response brief. Return JSON only. '
                    'To submit use {"action":"submit","hypothesis":"short suspected cause",'
                    '"edits":[["old","new"]]}. Exact substring edits on the original file, all occurrences '
                    'replaced sequentially. Omission markers are not file content. '
                    'You may instead return {"action":"stop","hypothesis":"short reason"}. '
                    'Hypothesis must be 1-350 printable characters. ')
    if mode == 'adaptive':
        instructions += ('You may submit now or inspect one page before submitting. '
                         'For a lookup return {"action":"read","page":"...","hypothesis":"short question"}. '
                         'Pages: launch (host parameter definitions), examples (measured numerical errors), '
                         'pairs (matched strided and contiguous input observations). ')
    return ((TEXT_PROTOCOL if explicit else '') + instructions + '\nTask: ' + f.case['declaration']['request']
            + '\nTolerance: ' + json.dumps(f.contract.tolerance, sort_keys=True)
            + '\nH20 suite summary: ' + json.dumps(initial, sort_keys=True)
            + ('\nEvidence: ' + json.dumps(evidence, sort_keys=True) if evidence is not None else '')
            + '\nSource excerpt:\n' + source)


def parse(answer, mode):
    obj = parse_action(answer, 'adaptive', MENU, allowed_pages=MENU)
    require(obj['action'] in ('submit', 'stop') or
            (mode == 'adaptive' and obj['action'] == 'read'), 'Action out of turn')
    return obj


def idle_h20(*, reverse=False):
    listing = subprocess.check_output(['ssh', 'h20', 'nvidia-smi '
        '--query-gpu=index,name,memory.used,utilization.gpu --format=csv,noheader,nounits'],
        text=True, timeout=30)
    lines = listing.splitlines()
    for line in reversed(lines) if reverse else lines:
        index, name, used, util = [s.strip() for s in line.split(',')]
        if name == 'NVIDIA H20' and used.isdecimal() and util.isdecimal() and int(used) <= 32 and int(util) <= 5:
            return int(index)
    raise RuntimeError('No idle H20 for verification')


class IdleCampaign(TextCampaign):
    # A confirmed empty completion uses its turn and tokens, but earns no submission.
    allow_empty = True
    reverse_devices = False

    def check(self, key, fixture, source, seed=False):
        work = self.root/key
        if self.read_only(key) or work.exists():
            return super().check(key, fixture, source, seed)
        index = idle_h20(reverse=self.reverse_devices)
        print('H20', key, 'GPU', index, flush=True)
        return verify(work, fixture, source, seed=seed, gpu_index=index)


class Selection(IdleCampaign):
    def __init__(self, root, audit=False, *, explicit=False):
        super().__init__(root, plan(explicit), audit)
        self.explicit = explicit

    def prepare(self, f):
        key = 'dev/seeds/'+f.name
        feedback = self.check(key, f, f.source, seed=True)
        receipt = verified_candidate(self.root/key/'run/verify-1/candidate.py')
        rows = _case_rows(receipt)
        # The projection validates full numerical observations and input readbacks.
        _, bundle = pages(f, f.source, rows, rows, feedback)
        _, launch = split_source(f.source)
        initial = dict(total=len(rows), failed=sorted(r['case_id'] for r in rows if r['verdict'] == 'failed'))
        return dict(initial=initial, receipt=digest(receipt), source=code_hash(f.source),
                    pages=dict(launch=launch, examples=feedback, pairs=bundle['pairs']))

    def trial(self, key, arm, f, data):
        exposed = data['pages'] if arm == 'full' else None
        mode = arm
        actions = []
        cost = 0
        for turn in (1, 2):
            message = prompt(f, data['initial'], mode, exposed, explicit=self.explicit)
            text, tokens = self.ask(f'{key}/{turn}', message)
            cost += tokens
            trace = dict(calls=turn, tokens=cost, actions=actions, status='failed', rounds=[])
            if not text:
                return dict(trace, reason='output_limit' if text is None else 'empty_response')
            try:
                choice = parse(text, mode)
            except ValueError:
                return dict(trace, reason='invalid_action')
            actions.append(choice)
            if choice['action'] == 'stop':
                return dict(trace, reason='stop')
            if choice['action'] == 'read':
                page = choice['page']
                exposed = {page: data['pages'][page], 'question': choice['hypothesis']}
                mode = 'after_read'
                continue
            result = self.submit(key+'/gpu', f, f.source, json.dumps(choice['edits']), {code_hash(f.source)})
            return dict(trace, **result)
        raise AssertionError('Unexpected third action')

    def run(self, *, reference=None):
        self.bind('plan.json', self.limits)
        probes = cases()
        if self.explicit:
            require(reference is not None, 'Recheck needs an audited primary run')
            prepared = reference
        else:
            prepared = {f.name: self.prepare(f) for f in probes}
        for arm in ('direct', 'adaptive'):
            a, b = [prompt(f, prepared[f.name]['initial'], arm, explicit=self.explicit) for f in probes[:2]]
            require(a == b, 'Matched failure prompts diverged')
        self.bind('dev/seeds/trial.json', prepared)
        results = {arm: {} for arm in ARMS}
        for f in probes:
            for arm in self.limits['order'][f.name]:
                key = 'dev/'+f.name+'/'+arm
                results[arm][f.name] = self.trial(key, arm, f, prepared[f.name])
            self.bind('dev/'+f.name+'/trial.json', {a: results[a][f.name] for a in ARMS})
        report = summarize(results)
        report.update(plan=self.limits, results=results, calls=self.calls, verification_seconds=self.seconds,
                      charged=sum(r['tokens'] for r in self.calls.values()))
        self.bind('inputs.json', dict(prepared=prepared, answers=self.answers))
        self.bind('report.json', report)
        print(report['totals'], 'charged', report['charged'], flush=True)
        return report


def summarize(results):
    totals = {}
    for arm, group in results.items():
        reads = {n: r['actions'][0]['page'] for n, r in group.items()
                 if r['actions'] and r['actions'][0]['action'] == 'read'}
        totals[arm] = dict(reads=reads, calls=sum(r['calls'] for r in group.values()),
                           tokens=sum(r['tokens'] for r in group.values()),
                           passed=sum(r['status'] == 'passed' for r in group.values()))
    relative = {arm: promote(results[arm], results['adaptive'], tasks=TASKS)[1] for arm in ('direct', 'full')}
    savings = bool(totals['adaptive']['reads']) and all(r == 'lower_cost' for r in relative.values())
    return dict(totals=totals, comparison=relative, savings_signal=savings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--recheck', type=Path, help='Audit the original run, reuse its sealed probes and reverse order')
    mode = parser.add_mutually_exclusive_group()
    for flag in ('execute', 'resume', 'audit'):
        mode.add_argument('--'+flag, action='store_true')
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 12):
        parser.error('Use Python 3.12')
    root = args.root.resolve()
    experiment = Selection(root, audit=args.audit, explicit=args.recheck is not None)
    if not (args.execute or args.resume or args.audit):
        print(json.dumps(experiment.limits, indent=2))
        return
    reference = None
    if args.recheck:
        original = args.recheck.resolve()
        Selection(original, audit=True).run()
        reference = read(original/'inputs.json')['prepared']
    if args.execute or args.resume:
        model.settings(experiment.args)
    if args.execute:
        root.mkdir(mode=0o700, parents=True)
    elif not (root/'plan.json').is_file():
        parser.error('Missing plan')
    experiment.run(reference=reference)


if __name__ == '__main__':
    main()
