"""Native DSH ablation. Only the automatic failure notice changes across arms."""
import argparse
from pathlib import Path
import shutil

from .p1 import HERE, ROOT, PLUGIN, inputs, require, prompt, BUDGET
from .study import GPU, TASKS, setup, execute, p2_input

ARMS = ('plain', 'current', 'enhanced')


def fixture(name):
    if name == 'fused':
        return dict(operator='fused_layernorm_residual', precision='fp16', dsl='triton',
                    hardware='nvidia_gpu', request='fp16 32x6144 residual add layernorm',
                    shapes=[[32, 6144]]), p2_input(name)[1]
    decl, source = inputs(name)
    if name == 'softmax':
        src = (HERE.parent/'v017/p31_softmax.py.txt').read_text()
        source = src.replace('step = X.stride(1)', 'step = 1').replace('gain = 1.0', 'gain = X.stride(1)')
    elif name == 'matmul':
        # Grouped grid defect plus omission of the K tail.
        source = source.replace('tl.cdiv(K, BK)', 'K // BK')
    elif name == 'attention':
        source = (ROOT/'benchmarks/repro/attention_causal_20261109/candidate.py').read_text()
    return decl, source


def variant(path, arm):
    if arm == 'current':
        return PLUGIN
    require(arm in ARMS, 'Invalid ablation')
    shutil.copytree(PLUGIN, path, ignore=shutil.ignore_patterns('*.tgz', 'test'))
    preset = path/'operator-preset.mjs'
    text = preset.read_text()
    if arm == 'plain':
        line = 'if (action === "repair") {'
        require(text.count(line) == 1, 'Repair hook changed')
        text = text.replace(line, 'if (action === "repair") return decision;\n    '+line)
    else:
        line = 'diagnosis: diagnosis.state, findings });'
        require(text.count(line) == 1, 'Notice format changed')
        shutil.copyfile(HERE/'evidence.mjs', path/'evidence.mjs')
        text = "import {details} from './evidence.mjs';\n"+text.replace(
            line, 'diagnosis: diagnosis.state, findings, suite_evidence: JSON.parse(details(body)) });')
    preset.write_text(text)
    return path


def sequence(name):
    i = TASKS.index(name) % 3
    order = ARMS[i:]+ARMS[:i]
    for index, modes in enumerate((order, order[::-1]), 1):
        for arm in modes:
            yield f'{index}-{arm}', arm


def launch(work, name, arm):
    directory, gpu, env, runtime = setup(work, name, 'operator', BUDGET, GPU[name])
    decl, source = fixture(name)
    (work/'seed.py').write_text(source)
    plugin = variant(work.parent/('.plugin-'+work.name), arm)
    execute(work, prompt(work, directory, decl, source), 'operator', BUDGET, gpu, runtime, env, plugin)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    p.add_argument('--execute', required=True, choices=TASKS)
    args = p.parse_args()
    for key, arm in sequence(args.execute):
        work = args.root.resolve()/args.execute/key
        if (work/'meta.json').exists():
            continue
        print('start', work, flush=True)
        launch(work, args.execute, arm)
