"""Register a pair's H20 before running either arm. No deployment or model calls."""
import argparse
from pathlib import Path

from benchmarks.experiments.v018.p1 import read, require
from operator_agent.execute.remote_executor import SSHExecutor
from operator_agent.execute import shared_gpu as gpu
from . import p3


def bind_pair(folder, *, exclude=()):
    """Use a fresh task directory per pair. P4 slot checks its pin.json after setup."""
    task = folder.name
    require(task in ('attention', 'rmsnorm', 'matmul'), 'Unknown H20 task')
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    path = folder/'device.json'
    pin = folder/'pin.json'
    if not path.exists():
        require(not any(folder.iterdir()), 'Refuse to move a started pair')
        card, samples = gpu.select_pair(SSHExecutor(host='h20'), task, exclude=exclude)
        p3.save(path, dict(schema='operator-search-p45-pin-v1', task=task, index=card.index,
                           gpu=card.uuid, samples=samples, minimum_mib=gpu.minimum_mib(task)))
        p3.save(pin, dict(index=card.index, gpu=card.uuid))
    data = read(path)
    require(data['schema']=='operator-search-p45-pin-v1' and data['task']==task
            and data['minimum_mib']==gpu.minimum_mib(task)
            and len(data['samples'])==gpu.PAIR_SAMPLES
            and all(not gpu.pressure(f,u,data['minimum_mib']) for f,u in data['samples'])
            and read(pin)==dict(index=data['index'], gpu=data['gpu'])
            and data['index'] not in exclude, 'Pair pin changed or excluded')
    return data['index']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--exclude', type=int, action='append', default=[])
    args = parser.parse_args()
    print(bind_pair(args.folder, exclude=args.exclude))
