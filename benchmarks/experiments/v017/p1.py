"""P1: controlled comparison of evidence supplied to a repair-policy reviewer."""
import argparse
import json
from pathlib import Path
import sys

from benchmarks.experiments.v014.audit import require, task_state
from benchmarks.kernelbench.run import model
from operator_agent.app.hitl_tools import build_task
from operator_agent.core.contract import freeze_from_task
from operator_agent.core.run_contract import code_hash, digest
from .campaign import Campaign, LIMIT, MODEL, PER_REQUEST
from .policy import BASE, parse_policy, promote
from .replay import DEV, Fixture, inspect_run
from .traces import prompts, reconstruct


def holdout():
    declaration = dict(operator='softmax', request='fp16 32x4096 softmax over the last dimension',
                       precision='fp16', hardware='nvidia_gpu', dsl='triton', shapes=[[32, 4096]],
                       min_speedup=1.0)
    contract = freeze_from_task(build_task(declaration))
    source = Path(__file__).with_name('softmax_seed.py.txt').read_text()
    expected = dict(levels=dict(L1=True, L2=False),
                    passing_cases=['auto-cols32-rows8-fp16-random-contiguous'],
                    failing_cases=[dict(case_id='auto-cols33-rows8-fp16-random-contiguous')])
    case = dict(declaration=declaration, contract_hash=contract.hash, expected=expected,
                origin=dict(source_hash=code_hash(source)))
    return Fixture('softmax_p1', case, source, contract)


def plan(data):
    f = holdout()
    return dict(schema='repair-evidence-v1', model=MODEL, provider='scnet', effort='low',
                max_output=LIMIT, max_request=PER_REQUEST, max_calls=17, parent=BASE,
                hardware='H20', python='3.12', p0_development=digest(data),
                development=[Fixture.load(n).manifest() for n in DEV],
                holdout=dict(**f.manifest(), expected=f.case['expected']),
                prompts={k: code_hash(p) for k, p in prompts(data).items()},
                order=['ABC', 'CBA'], reuse='identical_failed_source_within_screen_only',
                gate='P0 promotion vs A; rank by passes, lower repair cost, alphabetical',
                confirm='winner vs A and BASE in fresh sessions, reverse paired order',
                transfer='A vs confirmed winner, otherwise unpromoted finalist or C as shadow')


def finalist(screen):
    eligible = [arm for arm in ('B', 'C') if promote(screen['A'], screen[arm])[0]]

    def rank(arm):
        results = screen[arm].values()
        return (-sum(x['status'] == 'passed' for x in results), sum(x['tokens'] for x in results), arm)

    return min(eligible, key=rank, default=None)


class Comparison(Campaign):
    def __init__(self, root, audit=False):
        super().__init__(root, audit)
        self.failed = {}
        self.gpu_seconds = {}

    def check(self, key, fixture, source, seed=False):
        cache_key = fixture.name, fixture.contract.hash, code_hash(source)
        screen = key.startswith('dev/screen/')
        if screen and cache_key in self.failed:
            original = self.failed[cache_key]
            result = inspect_run(self.root/original, fixture, source)
            require(result['status'] == 'failed', 'Can only reuse a failure')
            return dict(result, reused=original)
        result = super().check(key, fixture, source, seed)
        if screen and result['status'] == 'failed':
            self.failed[cache_key] = key
        records = task_state(self.root/key/'run')['records']
        self.gpu_seconds[key] = round(sum(r['finished_epoch'] - r['reserved_epoch'] for r in records), 3)
        return result

    def compare(self, stage, policies, observations, order):
        rows = {arm: {} for arm in order}
        for name, sequence in zip(DEV, [order, order[::-1]], strict=True):
            for arm in sequence:
                key = 'dev/'+stage+'/'+arm+'/'+name
                rows[arm][name] = self.repair(key, policies[arm], name, observations[name])
        self.bind('dev/'+stage+'/trial.json', rows)
        return rows

    def run_comparison(self, data):
        spec = plan(data)
        self.bind('plan.json', spec)
        self.bind('development.json', data)
        policies = dict(base=BASE)
        for arm, prompt in prompts(data).items():
            answer, _ = self.ask('dev/review/'+arm, prompt)
            require(answer is not None, 'Truncated review, comparison incomplete')
            policies[arm] = parse_policy(answer)
        self.bind('dev/review/trial.json', policies)
        observations = {n: self.observe(n) for n in DEV}
        require(observations == data['observations'], 'Development seed drift')
        screen = self.compare('screen', policies, observations, list(spec['order'][0]))
        winner = finalist(screen)
        confirm, accepted = {}, False
        if winner:
            confirm = self.compare('confirm', policies, observations, [winner, 'A', 'base'])
            accepted = all(promote(confirm[arm], confirm[winner])[0] for arm in ('A', 'base'))
        challenger = winner or 'C'
        locked = dict(selected=winner if accepted else 'base', finalist=winner,
                      challenger=challenger, shadow=not accepted, policies=policies,
                      development=digest([screen, confirm]))
        self.bind('selection.json', locked)
        f = holdout()
        obs = self.check('seeds/'+f.name, f, f.source, seed=True)
        transfer = {k: self.repair_fixture('holdout/'+k, policies[k], f, obs) for k in ('A', challenger)}
        require(len(self.calls) <= spec['max_calls'], 'Call limit exceeded')
        report = dict(plan=spec, screen=screen, confirm=confirm, selection=locked,
                      holdout=transfer, holdout_observation=obs, calls=self.calls,
                      verification_seconds=self.gpu_seconds, charged=sum(r['tokens'] for r in self.calls.values()))
        self.bind('report.json', report)
        print('Selected', locked['selected'], 'charged', report['charged'])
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
    data = reconstruct(args.p0.resolve())
    if not (args.execute or args.resume or args.audit):
        print(json.dumps(plan(data), indent=2))
        return
    root = args.root.resolve()
    experiment = Comparison(root, audit=args.audit)
    if args.execute or args.resume:
        model.settings(experiment.args)
    if args.execute:
        root.mkdir(mode=0o700, parents=True)
    elif not (root/'plan.json').is_file():
        parser.error('Missing comparison plan')
    experiment.run_comparison(data)


if __name__ == '__main__':
    main()
