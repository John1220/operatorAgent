"""Build an isolated no-bias Conv1d weight-gradient experiment from frozen FLA."""
from pathlib import Path
import shutil
import sys


def build(source, target):
    dest = target/'fla'
    shutil.copytree(source/'fla', dest, ignore=shutil.ignore_patterns('__pycache__'))
    folder = dest/'modules/conv/triton'
    ops = folder/'ops.py'
    kernels = folder/'kernels.py'
    text = ops.read_text()
    assert text.count('dw = weight.new_empty(B*NT, ') == 1
    text = text.replace('dw = weight.new_empty(B*NT, ', 'dw = weight.new_zeros(')
    assert text.count('dw = dw.sum(0).to(weight)') == 1
    ops.write_text(text.replace('dw = dw.sum(0).to(weight)', 'dw = dw.to(weight)'))
    text = kernels.read_text()
    pos = text.rindex('@fla_cache_autotune(', 0, text.index('def causal_conv1d_bwd_kernel('))
    text = text[:pos] + text[pos:].replace('@fla_cache_autotune(', """@fla_cache_autotune(
    reset_to_zero=['dw'],""", 1)
    for stride in ['D*W', 'D * W']:
        text = text.replace('tl.store(dw + i_tg * ' + stride + ' + ', 'tl.atomic_add(dw + ')
    assert text.count('tl.atomic_add(dw + ') == 3
    kernels.write_text(text)


if __name__ == '__main__':
    build(Path(sys.argv[1]), Path(sys.argv[2]))
