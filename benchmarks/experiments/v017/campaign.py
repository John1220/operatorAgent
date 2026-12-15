"""Bounded prompt evolution with a development-only selection gate and a sealed holdout."""
import argparse
import json
from pathlib import Path
import sys

from benchmarks.experiments.v014.audit import require
from benchmarks.experiments.v016.ablation import apply_edits
from benchmarks.kernelbench.run import Ledger, model
from operator_agent.core.run_contract import atomic_json, code_hash, digest
from .policy import BASE, parse_policy, promote, repair_prompt, revision_prompt
from .replay import DEV, HOLDOUT, Fixture, inspect_run, verify

MODEL = 'DeepSeek-V4.1-Flash-1017-Event'
LIMIT = 16000
GENERATIONS = 2
# A single request is bounded by DSH's encoded body + output reservation.
# The schedule, not the previous version's token balance, bounds total calls.
PER_REQUEST = 65536


def read(path):
    return json.loads(path.read_bytes())


def receipt(work, prompt, *, allow_empty=False, limit=LIMIT):
    request = read(work/'request.json')
    usage = read(work/'usage.json')
    rows = model.harness.session_events(work/'events')
    step, = [r['usage'] for r in rows if r.get('phase') == 'step_end']
    end, = [r['reason']['kind'] for r in rows if r.get('phase') == 'turn_end']
    parts = [step.get(k, 0) for k in ('inputTokens', 'cacheReadTokens', 'cacheWriteTokens', 'outputTokens')]
    require((work/'prompt.txt').read_text() == prompt and end in ('completed', 'max-tokens')
            and not any(r.get('type') == 'tool_call' for r in rows)
            and request['model'] == MODEL and request['effort'] == 'low'
            and type(request['limit']) is int and request['limit'] == limit <= LIMIT
            and type(request['bound']) is int and type(step['totalTokens']) is int
            and type(usage['charged']) is int and usage['confirmed'] is True and digest(usage['steps']) == digest([step])
            and all(type(x) is int and x >= 0 for x in parts) and parts[-1] <= limit
            and 0 < sum(parts) == step['totalTokens'] == usage['charged'] <= request['bound'] <= PER_REQUEST,
            'Model receipt mismatch')
    answer = ''.join(r['text'] for r in rows if r.get('type') == 'text').strip()
    require(answer or end == 'max-tokens' or allow_empty, 'Missing model answer')
    return (answer if end == 'completed' else None), dict(
        tokens=usage['charged'], output=parts[-1], prompt_hash=code_hash(prompt),
        answer_hash=code_hash(answer), finish=end)


class Campaign:
    allow_empty = False

    def __init__(self, root, audit=False):
        self.root = root
        self.audit = audit or (root/'report.json').exists()
        self.calls = {}
        self.args = argparse.Namespace(profile=Path.home()/'.dsh/profiles/desktop/cordis.patch.yml',
                                      provider='scnet', model=MODEL, reasoning_effort='low', max_output=LIMIT)

    def bind(self, name, data):
        path = self.root/name
        if self.audit or path.exists():
            require(digest(read(path)) == digest(data), 'Artifact mismatch: ' + name)
        else:
            atomic_json(path, data, readonly=True)

    def ask(self, key, prompt):
        work = self.root/key
        require(key not in self.calls, 'Duplicate call')
        if not self.read_only(key) and not work.exists():
            work.parent.mkdir(parents=True, exist_ok=True)
            ledger = Ledger(PER_REQUEST, PER_REQUEST)
            print('DSH', key, flush=True)
            try:
                model.generate(self.args, model.settings(self.args), work, prompt, ledger.remaining, ledger)
            except model.OutputLimit:
                pass
            except model.EmptyResponse:
                if not self.allow_empty:
                    raise
        answer, meta = receipt(work, prompt, allow_empty=self.allow_empty, limit=self.args.max_output)
        self.calls[key] = meta
        print(key, meta['finish'], meta['tokens'], flush=True)
        return answer, meta['tokens']

    def read_only(self, key):
        if self.audit or (self.root/'inputs.json').exists():
            return True
        # Trials may seal an entire stage, one generation, or just the test seeds.
        # Even a missing work directory below a seal must never trigger a new call.
        if any((self.root/parent/'trial.json').exists() for parent in Path(key).parents):
            return True
        return (self.root/'selection.json').exists() and (
            key.startswith('dev/') or key in {'seeds/'+name for name in DEV})

    def check(self, key, fixture, source, seed=False):
        work = self.root/key
        if self.read_only(key) or work.exists():
            return inspect_run(work, fixture, source, seed=seed)
        print('H20', key, flush=True)
        return verify(work, fixture, source, seed=seed)

    def observe(self, name):
        f = Fixture.load(name)
        return self.check('seeds/'+name, f, f.source, seed=True)

    def repair(self, key, policy, name, observation):
        return self.repair_fixture(key, policy, Fixture.load(name), observation)

    def repair_fixture(self, key, policy, f, observation):
        text, tokens = self.ask(key+'/model', repair_prompt(policy, f, observation))
        if text is None:
            return dict(status='output_limit', evidence={}, tokens=tokens)
        try:
            source = apply_edits(f.source, text)
            require(source != f.source, 'Empty edit')
        except (ValueError, SyntaxError, TypeError):
            return dict(status='invalid_patch', evidence={}, tokens=tokens)
        result = self.check(key+'/gpu', f, source)
        print(key, result['status'], flush=True)
        return dict(result, tokens=tokens)

    def run(self):
        dev = {name: self.observe(name) for name in DEV}
        history = []
        selected = None
        policies = set()
        for generation in range(GENERATIONS + 1):
            key = 'dev/' + str(generation)
            parent = selected['decision'] if selected else None
            policy = BASE
            if generation:
                answer, _ = self.ask(key+'/revision', revision_prompt(parent, history, dev))
                if answer is None:
                    break
                try:
                    policy = parse_policy(answer)
                except ValueError:
                    self.bind(key+'/rejected.json', dict(reason='invalid_policy', parent=parent))
                    break
                if digest(policy) in policies:
                    break
            policies.add(digest(policy))
            results = {name: self.repair(key+'/'+name, policy, name, dev[name]) for name in DEV}
            accepted, reason = promote(selected['results'], results) if selected else (True, 'baseline')
            trial = dict(generation=generation, parent=parent, policy=policy, results=results,
                         decision=digest(policy) if accepted else parent, reason=reason)
            self.bind(key+'/trial.json', trial)
            history.append(trial)
            if accepted:
                selected = trial
            print('Generation', generation, reason, flush=True)

        # Lock the comparison BEFORE reproducing or scoring any held-out task.
        # If nothing improved, evaluate the last distinct proposal as a shadow only.
        challenger = selected if selected['generation'] else history[-1]
        arms = {'baseline': BASE}
        if challenger['generation']:
            arms['challenger'] = challenger['policy']
        locked = dict(selected=selected['generation'], challenger=challenger['generation'],
                      history_hash=digest(history), arms=arms)
        self.bind('selection.json', locked)
        holdout = {}
        for i, name in enumerate(HOLDOUT):
            evidence = self.observe(name)
            order = list(arms) if i % 2 == 0 else list(reversed(arms))
            holdout[name] = {arm: self.repair('holdout/'+name+'/'+arm, arms[arm], name, evidence)
                             for arm in order}
        totals = {arm: dict(passed=sum(result[arm]['status'] == 'passed' for result in holdout.values()),
                            tokens=sum(result[arm]['tokens'] for result in holdout.values()))
                  for arm in arms}
        summary = dict(plan=plan(), history=history, selection=locked, holdout=holdout, totals=totals,
                       calls=self.calls, charged=sum(r['tokens'] for r in self.calls.values()))
        self.bind('report.json', summary)
        print(totals, 'charged', summary['charged'], flush=True)
        return summary


def plan():
    return dict(schema='rsi-repair-pilot-v1', model=MODEL, provider='scnet', effort='low',
                max_output=LIMIT, generations=GENERATIONS, baseline=BASE,
                development=[Fixture.load(name).manifest() for name in DEV],
                holdout=[Fixture.load(name).manifest() for name in HOLDOUT],
                gate='strict_superset_or_same_nonempty_set_with_10pct_lower_repair_cost',
                transfer='selected_or_last_distinct_shadow', hardware='H20', python='3.12')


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
    experiment = Campaign(root, audit=args.audit)
    if not (args.execute or args.resume or args.audit):
        print(json.dumps(plan(), indent=2))
        return
    if args.execute or args.resume:
        model.settings(experiment.args)
    if args.execute:
        root.mkdir(mode=0o700, parents=True)
    elif not (root/'plan.json').is_file():
        parser.error('Missing campaign plan')
    experiment.bind('plan.json', plan())
    experiment.run()


if __name__ == '__main__':
    main()
