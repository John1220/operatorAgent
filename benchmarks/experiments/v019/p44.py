"""P4.4. Four one-shot pairs per task. The frozen P4 slot runner owns all model and GPU work."""
import argparse
import json
from pathlib import Path
import shutil

from benchmarks.experiments.v018.p1 import ROOT, read, require, sha
from operator_agent.core.run_contract import digest
from operator_agent.execute import search_policy
from . import p3, p4, p4_score, p42

TARGET = p4.DOCS/'p44-plan.json'
GPU = {task:p42.SUBJECT[task] for task in ('rmsnorm', 'attention')}
V3 = (*p42.V2, 'operator_agent/generate/host_context.py')


def plan():
    data = p42.plan()
    require(search_policy.VERSION == 3 and data['provider']=='minimax-m-plan'
            and data['model']=='DeepSeek-Flash' and data['effort']=='low'
            and data['thinking_budget']==2048, 'P4.4 requires MiniMax low and policy v3')
    return dict(data, schema='operator-search-p44-v1', launcher=sha(Path(__file__)),
                policy_version=3, tasks={name:data['tasks'][name] for name in GPU},
                gpu_index=GPU, treatment={path:sha(ROOT/path) for path in V3},
                recovery=dict(data['recovery'], track=[
                    'truncated_slots','dispatched','resumed','registered_after','explored_after',
                    'completed_after','final_after','D','V','E','G','tokens_after']),
                analysis=dict(pairs=8, per_arm=8, budget_reference='P4', replace_failures=False,
                    full_p4_verdict=False, token_ceiling_ratio=1.2,
                    exploration='new candidate verification after resume, excluding seed and final',
                    endpoints='same D V E G as P4, split by task and recovery'))


def stage(root):
    require(not TARGET.exists(), 'P4.4 already registered')
    data = plan()
    root.mkdir(parents=True, mode=0o700)
    p3.stage(root/'pack')
    base = read(root/'pack/plan.json')
    require(dict(base, runtimes=data['runtimes']) == read(p4.DOCS/'p3-plan.json')
            and base['runtimes']['1'] == data['runtimes']['1'], 'Staging drift')
    data.update(runtimes=base['runtimes'], pack=digest(base), trees={})
    for num in ('1','2'):
        tree = root/'pack/runtime'/num
        for src in (Path(p4.__file__).relative_to(ROOT),Path('docs/v016/p35_candidate.py'),
                    Path('docs/v012/repair/evidence.json')):
            (tree/src).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT/src, tree/src)
        (tree/p4.CAPTURES).parent.mkdir(parents=True)
        (tree/p4.CAPTURES).symlink_to(ROOT/p4.CAPTURES, target_is_directory=True)
        data['trees'][num] = p3.tree_hash(tree)
    require(data['trees']['1'] == read(p4.DOCS/'p4-plan.json')['trees']['1']
            and data['treatment'] == {path:sha(root/'pack/runtime/2'/path) for path in V3},
            'Wrong control or treatment')
    p3.save(root/'plan.json', data)
    for num in data['trees']:
        p4.invoke(root/'pack/runtime'/num, root, '--check', num)
    p3.save(TARGET, data)
    print('P4.4 frozen', digest(data), flush=True)


def frozen_plan(root):
    data = read(root/'plan.json')
    base = read(root/'pack/plan.json')
    require(data == read(TARGET) == dict(plan(), trees=data['trees'], runtimes=base['runtimes'],
                                         pack=digest(base)), 'Plan drift')
    for num, expected in data['trees'].items():
        require(p3.tree_hash(root/'pack/runtime'/num) == expected, 'Frozen runtime drift')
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
        require(not (root/'quota-pause').exists(), 'Provider quota pause')
        num = '1' if arm=='A' else '2'
        tree = root/'pack/runtime'/num
        require(p3.tree_hash(tree)==data['trees'][num], 'Runtime drift')
        print('Start', task, name, arm, flush=True)
        p4.invoke(tree, work, '--slot', arm, '--gpu', str(data['gpu_index'][task]))
        usage = [json.loads(line) for line in (work/'usage.jsonl').read_text().splitlines()]
        if any(u.get('status') in (401,403,429) for u in usage):
            (root/'quota-pause').touch()
            raise RuntimeError('Provider rejected request. Retain this slot and pause before the next.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--stage', action='store_true')
    action.add_argument('--execute', choices=GPU)
    args = parser.parse_args()
    if args.stage:
        stage(args.root.resolve())
    else:
        execute(args.root.resolve(),args.execute)
