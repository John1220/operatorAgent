"""On the target card: train with a defective Linear backward and capture its real inputs.

The defect lives in the backward of the captured layer, so the (dY, W) pair recorded here
is exactly what the broken kernel consumed during training. Feeding that pair to the same
kernel later reproduces the wrong dX the training produced.

两组**不相交**的样本用两组参数各采一次：Agent 可见的那组，和事先留出的那组 ——
留出的那组要用来检验「修复在别的输入上还成立吗」。
"""
import argparse
import json
import sys
from pathlib import Path

import torch

from operator_agent.repro.capture import LinearBackwardCapture, select_samples

#: 批大小顺序是有意的：第一条**不**触发缺陷，触发落在第三条 ——
#: 这样快照里的 step / batch_size 必须跟着**被选中的目标**走，
#: 而不是采集目录里的第一条。目标不是第一条才验得出这件事。
BATCHES = [4, 4, 6, 4, 7]

DEFECT = '''def kernel(dY, W):
    result = dY @ W
    if dY.shape[0] % 4:
        result[-1] = 0
    return result
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('case', type=Path, help='本次采集的目录')
    parser.add_argument('--batches', default=','.join(str(b) for b in BATCHES),
                        help='每个训练步的 batch 行数（逗号分隔）')
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--case-id', default='h20-captured-dx')
    parser.add_argument('--select', action='store_true',
                        help='采完就在**这张卡上**选样（默认只采集）')
    args = parser.parse_args()
    CASE = args.case
    DEVICE = 'cuda'
    DTYPE = torch.float16
    batches = [int(value) for value in args.batches.split(',')]

    CASE.mkdir(parents=True, exist_ok=True)
    (CASE / 'defect.py').write_text(DEFECT, encoding='utf-8')
    namespace = {}
    exec(DEFECT, namespace)
    defective_kernel = namespace['kernel']

    torch.manual_seed(args.seed)
    upstream = torch.nn.Linear(4, 6, bias=False).to(DEVICE, DTYPE)
    target = torch.nn.Linear(6, 4, bias=False).to(DEVICE, DTYPE)
    optimizer = torch.optim.SGD(list(upstream.parameters()) + list(target.parameters()), lr=0.01)

    def defective_backward(module, grad_input, grad_output):
        """Replace the layer's dX with the broken kernel's output."""
        grad_x = defective_kernel(grad_output[0], module.weight)
        return (grad_x,) + tuple(grad_input[1:])

    target.register_full_backward_hook(defective_backward)

    with LinearBackwardCapture(target, layer='layers.1.down_proj', max_samples=len(batches)) as recorder:
        for step, batch in enumerate(batches):
            recorder.set_context(step=1000 + step, rank=0)
            x = torch.randn(batch, 4, device=DEVICE, dtype=DTYPE)
            loss = target(upstream(x)).pow(2).sum()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    written = recorder.write(CASE / 'capture', case_id=args.case_id,
                              call_site='model.layers.1.down_proj.backward',
                              model='demo-transformer', framework_version=f'torch-{torch.__version__}',
                              param_name='layers.1.down_proj.weight')
    print('captured:', [(e['path'], e['shape'], e['dtype'], e['batch_size'])
                         for e in written['samples']])

    if not args.select:
        return
    # 选样也在**目标卡**上做：候选与参考放到同一台设备上比较，判据与 CPU 路径一致。
    # 「在 CPU 上触发」不等于「在目标卡上触发」—— 那正是这份用例要复现的东西。
    selected = select_samples(CASE / 'capture', CASE / 'defect.py', device=DEVICE)
    print('triggered:', selected['triggered'])
    print('matched:', selected['matched'])
    print('target:', selected['target'], 'control:', selected['control'])
    print('device:', selected['device'])
    print('snapshot:', json.dumps(selected['snapshot'], ensure_ascii=False))


if __name__ == '__main__':
    main()
