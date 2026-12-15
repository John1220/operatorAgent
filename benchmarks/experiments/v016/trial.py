"""Register a model proposal before submission and compare verified captures."""
import argparse
from pathlib import Path
import os

from .optimize import call, capture, environment, read, sha, verify, write
from .proposal import parse


def setup(w):
    environment(w)
    remote = (w/'remote').read_text()
    os.environ.update(OPERATOR_AGENT_REQUIRED_GPU='2',
                      OPERATOR_AGENT_REQUIRED_GPU_UUID=read(w/'summary.json')['gpu'],
                      OPERATOR_AGENT_REQUIRED_GPU_NAME='NVIDIA H20', REMOTE_WORK_DIR=remote,
                      REMOTE_RUNNER_PATH=remote+'/run_kernel.py')


def submit(w, turn, parent):
    setup(w)
    step = w/f'turn{turn}'
    source = w/'base.py' if parent == 1 else w/'turn1/candidate.py'
    data, src = parse(source.read_text(), (step/'answer.json').read_text())
    if src != (step/'candidate.py').read_text():
        raise ValueError('Unapproved edit')
    param = dict(metric=data['metric'], direction=data['direction'])
    opt = call(w,'context',phase='optimize',backend='ssh',verification_round=parent,
               hypothesis=data['hypothesis'], expected_metric_change=data['metric']+' '+data['direction'],
               change_description=data['change'], metric_prediction=param)['context']['optimization']
    if (opt['decision']['action'] != 'design_experiment'
            or opt['experiment']['parent_source_hash'] != sha(source)):
        raise ValueError('Unbound or closed experiment')
    write(step/'experiment.json',opt['experiment'])
    result = verify(w,step/'candidate.py',f'child{turn}',experiment_id=opt['experiment']['id'])
    if not result['levels'].get('L2'):
        return
    if (w/'profile2.json').exists():
        return
    capture(w,result)
    comparison = call(w,'context',phase='profile_compare',backend='ssh',
                      verification_round=result['round'],experiment_id=opt['experiment']['id'],
                      parent_profile_id=read(w/f'profile{parent}.json')['profile_id'],
                      profile_id=read(w/f'profile{result["round"]}.json')['profile_id'])
    write(step/'comparison.json',comparison['context']['comparison'])


def finish(w, turn=None):
    from operator_agent.execute.host_task_budget import HostTaskBudget
    setup(w)
    snapshot = HostTaskBudget(w/'run', read(w/'base')['contract_hash']).snapshot(readonly=True)
    if turn is None:
        best = snapshot['best_candidate']
        turn = next(i for i, file in enumerate(('base', 'child1', 'child2'))
                    if (w/file).exists() and read(w/file)['source_hash'] == best['source_hash'])
        print('ledger selected', turn, flush=True)
    source = w/f'turn{turn}/candidate.py' if turn else w/'base.py'
    if sha(source) != read(w/(f'child{turn}' if turn else 'base'))['source_hash']:
        raise ValueError('Selection drift')
    (w/'generated.py').write_bytes(source.read_bytes())
    verify(w, w/'generated.py', 'final')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--parent', type=int, choices=(1, 2), default=1)
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument('--submit', type=int, choices=(1, 2))
    action.add_argument('--finish', type=int, choices=(0, 1, 2))
    action.add_argument('--select', action='store_true')
    a = p.parse_args()
    if a.submit:
        submit(a.root.resolve(), a.submit, a.parent)
    else:
        finish(a.root.resolve(), a.finish)
