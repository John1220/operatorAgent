"""Static review of KernelBench L1 at a pinned revision. No problem code is executed."""
import ast
import csv
import hashlib
from pathlib import Path
import subprocess
import sys

from operator_agent.app.hitl_tools import build_task
from operator_agent.decide.bench_cases import cases_from_shapes

REV = '423217d9fda91e0c2d67e4a43bf62f96f6d104f1'
OPS = {1:'matmul',2:'matmul',4:'matmul',6:'matmul',7:'matmul',8:'matmul',9:'matmul',
       19:'relu',23:'softmax',24:'log_softmax',25:'silu',26:'gelu',97:'attention'}


def classify(i):
    if i in OPS:
        if i == 1:
            return 'A', '已有专用导出和上游评测入口'
        if i in (25,26,97):
            return 'C', '需核对公式、精度或注意力参数与参考语义'
        return 'B', '可声明形状，需接原题输入、ModelNew 和独立评分'
    if i <= 18:
        return 'C', '需适配批次、转置、结构化输入或非标准矩乘语义'
    if i in (36,40):
        return 'C', '需适配四维归一化轴、参数和输入布局'
    if i in (50,55,56,62,63,80,82,83,84,85,87):
        return 'C', 'Conv2d 有名称，缺通用形状布局及模块权重映射'
    return 'D', '需新契约或自定义参考，当前通用形状路径未覆盖'


def scan(root):
    if subprocess.check_output(['git','-C',root,'rev-parse','HEAD'],text=True).strip()!=REV:
        raise ValueError('Re-review required for another revision')
    rows = []
    for p in sorted((root/'KernelBench/level1').glob('[0-9]*_*.py'),key=lambda p:int(p.name.split('_')[0])):
        i = int(p.name.split('_')[0])
        raw = p.read_bytes()
        if raw != subprocess.check_output(['git','-C',root,'show',REV+':'+p.relative_to(root).as_posix()]):
            raise ValueError(p)
        tree = ast.parse(raw)
        funcs = {f.name:f for f in ast.walk(tree) if isinstance(f,ast.FunctionDef)}
        op = OPS.get(i,'')
        shape = ''
        if op:
            dims = {}
            def number(node):
                if isinstance(node,ast.Constant) and type(node.value) is int:
                    return node.value
                if isinstance(node,ast.Name):
                    return dims[node.id]
                if isinstance(node,ast.BinOp) and isinstance(node.op,ast.Mult):
                    return number(node.left)*number(node.right)
                raise ValueError(ast.unparse(node))
            for line in tree.body:
                if isinstance(line,ast.Assign):
                    dims[line.targets[0].id] = number(line.value)
            inputs = [[number(v) for v in c.args] for c in ast.walk(funcs['get_inputs'])
                      if isinstance(c,ast.Call) and ast.unparse(c.func) in ('torch.rand','torch.randn')]
            shape = inputs[0]
            if op == 'matmul':
                shape = [shape[0],inputs[1][1],shape[1]]
            build_task(dict(operator=op,request=p.stem,shapes=[shape],precision='fp32',hardware='h20',dsl='triton'))
            if not cases_from_shapes(op,[(shape,1.0)]):
                raise ValueError(p)
        grade, reason = classify(i)
        rows.append([i,p.stem,grade,op,shape,reason,ast.unparse(funcs['forward'].body[-1]),hashlib.sha256(raw).hexdigest()])
    if [r[0] for r in rows] != list(range(1,101)):
        raise ValueError('Incomplete set')
    return rows


if __name__ == '__main__':
    data = scan(Path(sys.argv[1]))
    writer = csv.writer(sys.stdout,lineterminator='\n')
    writer.writerow(['id','problem','grade','possible_op','shape','reason','forward_end','sha256'])
    writer.writerows(data)
