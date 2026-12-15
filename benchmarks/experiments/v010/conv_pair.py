"""Run on a leased GPU. See docs/v010/p2.md for fixture layout and invocation."""
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import unittest


def worker(mode, trace, atomic=False):
    sys.path.insert(0, str(Path.cwd()))
    import torch
    from test_repro import Conv1dRegression, _draw, TARGET
    from fla.modules.conv import causal_conv1d

    tests = unittest.defaultTestLoader.loadTestsFromTestCase(Conv1dRegression)
    result = unittest.TextTestRunner().run(tests)
    if not result.wasSuccessful() or result.testsRun != 2 or result.skipped:
        raise RuntimeError('regression failed')
    inputs = _draw(TARGET)
    x, w, dy = [inputs[k] for k in ('x', 'weight', 'dy')]
    assert dy.stride() == (24576, 384, 1)
    y, _ = causal_conv1d(x.requires_grad_(), w.requires_grad_(), activation=None)
    nvtx = torch.cuda.nvtx

    def run(mark=False):
        x.grad = w.grad = None
        a, b, c = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
        if mark:
            def before(*args):
                nvtx.range_push('candidate')

            def after(*args):
                nvtx.range_pop()

            y.grad_fn.register_prehook(before)
            y.grad_fn.register_hook(after)
        a.record()
        if mode == 'defect' or atomic:
            if mark:
                nvtx.range_push('dy_copy')
            grad = dy.contiguous()
            if mark:
                nvtx.range_pop()
        else:
            grad = dy
        b.record()
        y.backward(grad, retain_graph=True)
        c.record()
        c.synchronize()
        return [a.elapsed_time(b) if mode == 'defect' else 0, b.elapsed_time(c), a.elapsed_time(c)]

    if atomic:
        run()
        ref_x = x.detach().double().transpose(1, 2).contiguous().requires_grad_()
        ref_w = w.detach().double().unsqueeze(1).requires_grad_()
        ref_y = torch.nn.functional.conv1d(ref_x, ref_w, padding=3, groups=128)[..., :64]
        ref_y.backward(dy.transpose(1, 2).double())
        torch.testing.assert_close(w.grad, ref_w.grad[:, 0].float(), atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(x.grad, ref_x.grad.transpose(1, 2).float(), atol=1e-4, rtol=1e-4)
    for _ in range(10):
        run()
    if trace:
        run(True)
        return
    print('ready', flush=True)
    for _ in sys.stdin:
        for _ in range(5):
            run()
        print(json.dumps(list(map(median, zip(*(run() for _ in range(50)))))), flush=True)


def paired(source, atomic=False):
    workers = {}
    pairs = []
    try:
        for mode in ('defect', 'fix'):
            command = [sys.executable, '-u', str(Path(__file__).resolve()), mode]
            if atomic:
                command.append('--atomic')
            proc = subprocess.Popen(command,
                                    cwd=mode, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                                    env=dict(os.environ, PYTHONPATH=f'.:{source}/{mode}',
                                             NVIDIA_TF32_OVERRIDE='0'))
            workers[mode] = proc
            if proc.stdout.readline().strip() != 'ready':
                raise RuntimeError('worker initialization failed')
        for i in range(20):
            row = {}
            for mode in list(workers)[::1 if i % 2 == 0 else -1]:
                proc = workers[mode]
                print('measure', file=proc.stdin, flush=True)
                row[mode] = json.loads(proc.stdout.readline())
            pairs.append(row)
    finally:
        for proc in workers.values():
            proc.stdin.close()
            proc.wait()
    reductions = [100 * (1 - r['fix'][2] / r['defect'][2]) for r in pairs]
    print(json.dumps(dict(pairs_ms=pairs, median_pct=median(reductions),
                          wins=sum(x > 0 for x in reductions)), indent=2))


if __name__ == '__main__':
    if sys.argv[1] in ('defect', 'fix'):
        worker(sys.argv[1], '--trace' in sys.argv, '--atomic' in sys.argv)
    else:
        paired(Path(sys.argv[1]).resolve(), '--atomic' in sys.argv)
