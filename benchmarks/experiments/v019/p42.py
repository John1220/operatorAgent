"""P4.2. Pin v2 against the unchanged P4 control. Only --execute dispatches."""
import argparse
from pathlib import Path
import shutil

from benchmarks.experiments.v018.p1 import ROOT, read, require, sha
from operator_agent.core.run_contract import digest
from . import p3, p4, p4_score

TARGET = p4.DOCS/'p42-plan.json'
SUBJECT = {'matmul':0, 'attention':3, 'rmsnorm':5}
V2 = ('operator_agent/execute/search_policy.py', 'operator_agent/execute/search_identity.py',
      'operator_agent/execute/host_task_budget.py', 'operator_agent/app/host_workflow.py',
      'integrations/dsh-operator/host-model-budget.mjs', 'integrations/dsh-operator/host-model-ledger.mjs',
      'integrations/dsh-operator/operator-preset.mjs')


def plan():
    prior = read(p4.DOCS/'p4-plan.json')
    data = p4.plan()
    require(dict(data, search=prior['search'], trees=prior['trees']) == prior,
            'Only the treatment runtime may change')
    return dict(data, schema='operator-search-p42-v1', p4=digest(prior),
                launcher=sha(Path(__file__)), policy_version=2,
                treatment={path:sha(ROOT/path) for path in V2},
                recovery=dict(max_per_task=1, trigger='max-tokens', charged=True,
                              track=['truncated_slots','dispatched','resumed','final','D','V','E','G']))


def stage(root):
    require(not TARGET.exists(), 'P4.2 already registered')
    data = plan()
    root.mkdir(parents=True, mode=0o700)
    p3.stage(root/'pack')
    base = read(root/'pack/plan.json')
    require(dict(base, runtimes=data['runtimes']) == read(p4.DOCS/'p3-plan.json')
            and base['runtimes']['1'] == data['runtimes']['1'], 'Staging drift')
    data.update(runtimes=base['runtimes'], pack=digest(base), trees={})
    for num in ('1','2'):
        tree = root/'pack/runtime'/num
        for src in (Path(p4.__file__).relative_to(ROOT), Path('docs/v016/p35_candidate.py'),
                    Path('docs/v012/repair/evidence.json')):
            (tree/src).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT/src, tree/src)
        (tree/p4.CAPTURES).parent.mkdir(parents=True)
        (tree/p4.CAPTURES).symlink_to(ROOT/p4.CAPTURES, target_is_directory=True)
        data['trees'][num] = p3.tree_hash(tree)
    require(data['trees']['1'] == read(p4.DOCS/'p4-plan.json')['trees']['1']
            and data['treatment'] == {path:sha(root/'pack/runtime/2'/path) for path in V2},
            'Incorrect pinned arms')
    p3.save(root/'plan.json', data)
    for num in data['trees']:
        p4.invoke(root/'pack/runtime'/num, root, '--check', num)
    p3.save(TARGET, data)
    print('P4.2 frozen', digest(data), flush=True)


def frozen_plan(root):
    data = read(root/'plan.json')
    base = read(root/'pack/plan.json')
    require(data == read(TARGET) == dict(plan(), trees=data['trees'], runtimes=base['runtimes'],
                                         pack=digest(base)), 'Plan drift')
    for num, expected in data['trees'].items():
        require(p3.tree_hash(root/'pack/runtime'/num) == expected, 'Frozen runtime changed')
    return data


def execute(root, task):
    data = frozen_plan(root)
    folder = root/task
    folder.mkdir(mode=0o700, exist_ok=True)
    for name, arm in p4_score.sequence():
        work = folder/name
        if (work/'finished.json').exists():
            continue
        require(not work.exists(), 'Unsettled slot. Never resample.')
        num = '1' if arm=='A' else '2'
        tree = root/'pack/runtime'/num
        require(p3.tree_hash(tree)==data['trees'][num], 'Runtime drift')
        print('Start', task, name, arm, flush=True)
        p4.invoke(tree, work, '--slot', arm, '--gpu', str(SUBJECT[task]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--stage', action='store_true')
    action.add_argument('--execute', choices=p4_score.TASKS)
    args = parser.parse_args()
    if args.stage:
        stage(args.root.resolve())
    else:
        execute(args.root.resolve(), args.execute)
