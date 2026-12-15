"""Exercise installed DSH on a historical Conv1d input-gradient fault."""

from __future__ import annotations

import argparse
import ast
import copy
import json
import os
import secrets
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import yaml

from operator_agent.repro import binding, evaluator, export, inputspec, observe

from . import dsh_training_repro_agent as harness
from .dsh_kernelbench import ProfileLoader


REMOTE_CASE = '/data3/repro-src/conv1d-noncontig-dy'
CASE_ID = 'conv1d-backward-dx'
GPU = 'GPU-13c6c4b4-45ce-8963-1122-df2b3d72fb76'
MODULE = 'benchmarks.delivery.dsh_conv1d_repro'
MODEL = 'GLM-5.3-Flash'
MAX_OBSERVATIONS = 12
MAX_CANDIDATES = 3

REFERENCE = '''import torch
from torch.nn import functional as F


def reference(*, x, weight, dy, activation):
    signal = x.detach().transpose(1, 2).double().contiguous().requires_grad_(True)
    filters = weight.detach().double().unsqueeze(1)
    length = x.shape[1]
    out = F.conv1d(signal, filters, padding=weight.shape[1]-1, groups=x.shape[2])
    out = out[..., :length]
    if activation == "silu":
        out = F.silu(out)
    (dx,) = torch.autograd.grad(out, signal, dy.transpose(1, 2).double())
    return dx.transpose(1, 2).to(x.dtype).contiguous()
'''


def quiet(_message):
    pass


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def example_spec(*, seed=7, batch=2, length=64, channels=128, width=4, activation='none'):
    shape = [batch, length, channels]
    return dict(schema=inputspec.SCHEMA, case_id=CASE_ID, dtype='float32', seed=seed,
                rng=inputspec.RNG_ALGORITHMS[0], dist=inputspec.DISTRIBUTIONS[0], device='cuda',
                tensors=[dict(name='x', shape=shape), dict(name='weight', shape=[channels, width]),
                         dict(name='dy', shape=shape[:])], scalars={'activation': activation})


def check_spec(spec):
    inputspec.require(spec)
    if [spec[k] for k in ('case_id', 'dtype', 'device')] != [CASE_ID, 'float32', 'cuda']:
        raise ValueError('Keep case_id, dtype=float32 and device=cuda from the example')
    tensors = spec['tensors']
    if [tensor['name'] for tensor in tensors] != ['x', 'weight', 'dy']:
        raise ValueError('Keep the tensor names and order x, weight, dy')
    x, weight, dy = [tensor['shape'] for tensor in tensors]
    if len(x) != 3 or x != dy or len(weight) != 2 or weight[0] != x[2]:
        raise ValueError('Expected x/dy [B,T,D] and weight [D,W]')
    if any(not 1 <= v <= limit for v, limit in zip(x + weight[1:], (4, 256, 256, 4))):
        raise ValueError('Keep B<=4, T<=256, D<=256 and W<=4, with positive dimensions')
    if spec.get('scalars') not in ({'activation': 'none'}, {'activation': 'silu'}):
        raise ValueError('Use activation=none or silu')
    for tensor in tensors:
        tensor.setdefault('layout', 'contiguous')
        tensor.setdefault('scale', 1.0)
    return spec


def make_case(path, defect, *, upstream=False):
    path.mkdir(parents=True)
    defect_env = {'PYTHONPATH': f'{REMOTE_CASE}/defect', 'NVIDIA_TF32_OVERRIDE': '0'}
    fix_env = dict(defect_env)
    if upstream:
        fix_env['PYTHONPATH'] = f'{REMOTE_CASE}/fix'
    prefix = 'test_repro.py::Conv1dRegression::test_'
    case = dict(schema=evaluator.CASE_SCHEMA, case_id=CASE_ID, reference='reference.py',
                test='test_repro.py', target_tests=[prefix + 'target'], control_tests=[prefix + 'control'],
                versions={'defect': dict(path='impl.py', env=defect_env),
                          'fix': dict(path='impl.py' if upstream else 'fix.py', env=fix_env)},
                gate=dict(precision='fp32'), export={'class': 'Conv1dRegression',
                    'target': {'id': 'test_target'}, 'control': {'id': 'test_control'}})
    (path/'impl.py').write_bytes(defect)
    (path/'reference.py').write_text(REFERENCE, encoding='utf-8')
    write_json(path/'evaluator.json', case)
    return case


def execution(gpu, *, upstream=False, timeout=120):
    options = dict(backend='ssh', host='h20', gpu=gpu, gpu_choice='explicit',
                   remote_python='/usr/bin/python3', timeout=timeout, log=quiet)
    if upstream:
        options.update(remote_root='/data3')
    else:
        key = os.environ.get('CONV1D_SSH_KEY') or Path.home()/'.ssh/repro-agentbox'
        options.update(user='agentbox', key_path=key,
                       remote_root='/data3/repro-eval')
    return options


def check_candidate(code):
    """Keep code evaluated on agentbox within the existing FLA call boundary."""
    if not isinstance(code, str) or len(code) > 12000:
        raise ValueError('Supply one Python adapter of at most 12,000 characters')
    tree = ast.parse(code)
    if not any(isinstance(node, ast.FunctionDef) and node.name == 'kernel' for node in tree.body):
        raise ValueError('Define kernel(*, x, weight, dy, activation)')
    functions = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
    safe_calls = functions | {'causal_conv1d', 'str', 'tuple', 'int', 'bool', 'len', 'ValueError'}
    methods = {'detach', 'clone', 'requires_grad_', 'contiguous', 'is_contiguous', 'lower',
               'strip', 'backward', 'stride', 'size', 'reshape', 'view', 'grad'}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and any(name.name != 'torch' for name in node.names):
            raise ValueError('The adapter may import torch and the frozen FLA entry point')
        if isinstance(node, ast.ImportFrom) and (node.level or node.module != 'fla.modules.conv'
                or [(name.name, name.asname) for name in node.names] != [('causal_conv1d', None)]):
            raise ValueError('Use from fla.modules.conv import causal_conv1d')
        if isinstance(node, ast.Attribute) and node.attr.startswith('_'):
            raise ValueError('Private attributes are unavailable during candidate evaluation')
        if isinstance(node, ast.Call):
            call = node.func
            if not ((isinstance(call, ast.Name) and call.id in safe_calls)
                    or (isinstance(call, ast.Attribute) and call.attr in methods)):
                raise ValueError('Keep the FLA forward/backward path and only adjust its adapter')


def observed_summary(receipt):
    result = receipt.get('observation') or {}
    return dict(verdict=result.get('verdict', receipt['status']), comparison=result.get('comparison'),
                strides=(result.get('devices') or {}).get('strides'), input_digest=result.get('input_digest'),
                detail=result.get('error') or receipt['run'].get('reason'), duration_s=receipt['duration_s'])


def verified_summary(receipt):
    return [dict(version=run['version'], repeat=run['repeat'],
                 tests=[dict(id=row['id'].rsplit('::', 1)[-1], kind=row['kind'], message=row['message'],
                             stats=[{k: record[k] for k in ('n_bad', 'n_compared', 'max_abs', 'first_bad')}
                                    for record in run['calls'].get(row['id'], [])]) for row in run['tests']])
            for run in receipt['runs']]


class Session:
    def __init__(self, work, gpu, deadline):
        self.work = work
        self.case_dir = work/'materials'
        self.gpu = gpu
        self.deadline = deadline
        self.observations = {}
        self.candidates = 0

    def context(self):
        return dict(case=CASE_ID, gpu=self.gpu, example_spec=example_spec(), layouts=inputspec.LAYOUTS,
                    symptom=(self.case_dir/'symptom.md').read_text(), interface=(self.case_dir/'interface.md').read_text(),
                    defect_source=(self.case_dir/'impl.py').read_text(),
                    upstream_entry=(self.case_dir/'backward-entry.py').read_text(),
                    observation_limit=MAX_OBSERVATIONS, candidate_limit=MAX_CANDIDATES)

    def observe(self, spec):
        if len(self.observations) >= MAX_OBSERVATIONS:
            raise ValueError('Observation budget exhausted')
        spec = check_spec(spec)
        key = f'obs-{len(self.observations)+1:02d}'
        path = self.work/f'{key}.json'
        self.observations[key] = path
        receipt = observe.observe(self.case_dir, spec=spec, **self.execution(90))
        summary = observed_summary(receipt)
        write_json(path, dict(spec=spec, receipt=receipt))
        return dict(observation_id=key, **summary)

    def export(self, target, control):
        if (self.work/'regression').exists():
            raise ValueError('The regression has already been frozen')
        selected = [read_json(self.observations[key]) for key in (target, control)]
        results = [item['receipt'].get('observation') or {} for item in selected]
        if [row.get('verdict') for row in results] != ['mismatch', 'match']:
            raise ValueError('Choose a mismatch and a match from this session')
        target_spec, control_spec = [row['spec'] for row in selected]
        layouts = [(a['layout'], b['layout']) for a, b in zip(target_spec['tensors'], control_spec['tensors'])]
        t, c = (copy.deepcopy(spec) for spec in (target_spec, control_spec))
        for tensor in t['tensors'] + c['tensors']:
            tensor.pop('layout')
        if (t != c or sum(a != b for a, b in layouts) != 1
                or results[0]['input_digest'] != results[1]['input_digest']):
            raise ValueError('The pair must preserve all input values and vary only one tensor layout')
        test = self.case_dir/'test_repro.py'
        receipt = export.export(self.case_dir, target_spec=target_spec, control_spec=control_spec,
                                out=test, **self.execution(100))
        write_json(self.work/'export-receipt.json', receipt)
        if receipt['status'] == 'passed':
            case = evaluator.load_case(self.case_dir)
            package = self.work/'regression'
            manifest = binding.build(package, version=self.case_dir/'impl.py', reference=self.case_dir/'reference.py',
                                     test=test, gate_config=evaluator.gate_settings(case))
            write_json(package/'evaluator.json', case)
            write_json(package/'export-receipt.json', receipt)
            write_json(package/'observations.json', {'target': target, 'control': control, 'trials': selected})
            write_json(package/'binding.json', manifest)
        return dict(status=receipt['status'], reasons=receipt['reasons'], sha256=receipt['test']['sha256'])

    def verify(self, code):
        package = self.work/'regression'
        if not package.is_dir() or self.candidates >= MAX_CANDIDATES:
            raise ValueError('Freeze a regression first and stay within the candidate budget')
        self.candidates += 1
        index = self.candidates
        check_candidate(code)
        path = self.work/f'candidate-{index}.py'
        path.write_text(code, encoding='utf-8')
        receipt = evaluator.evaluate(package, fix_path=path, output=self.work/f'candidate-{index}.json',
                                     **self.execution(155))
        if receipt['verdict'] == 'reproduced':
            shutil.copyfile(path, self.work/'submitted.py')
        return dict(candidate=index, source_hash=binding.sha256_file(path), verdict=receipt['verdict'],
                    reason_code=receipt['reason_code'], duration_s=receipt['duration_s'], tests=verified_summary(receipt))

    def execution(self, timeout):
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise ValueError('Session wall-clock budget exhausted')
        return execution(self.gpu, timeout=min(remaining, timeout))


def tool_schema(name, description, **fields):
    return dict(name=name, description=description, inputSchema=dict(
        type='object', properties=fields, required=list(fields), additionalProperties=False))


TOOLS = [tool_schema('context', 'Get the defect, training symptom, available layouts and example input.'),
         tool_schema('observe', 'Observe the frozen defective implementation on one input specification.',
                     spec={'type': 'object'}),
         tool_schema('export', 'Freeze a mismatch and a matched control as an independently replayable test.',
                     target={'type': 'string'}, control={'type': 'string'}),
         tool_schema('verify', 'Try one complete replacement adapter source against the frozen regression.',
                     code={'type': 'string'})]


def serve(session):
    exposed = {item['name']: getattr(session, item['name']) for item in TOOLS}
    for raw in sys.stdin:
        request = json.loads(raw)
        if 'id' not in request:
            continue
        response = dict(jsonrpc='2.0', id=request['id'])
        method = request['method']
        if method == 'initialize':
            response['result'] = dict(protocolVersion=request['params']['protocolVersion'],
                                      capabilities={'tools': {}}, serverInfo={'name': 'conv1d-repro', 'version': '1.0'})
        elif method == 'ping':
            response['result'] = {}
        elif method == 'tools/list':
            response['result'] = {'tools': TOOLS}
        elif method == 'tools/call':
            params = request['params']
            try:
                result = exposed[params['name']](**params.get('arguments', {}))
                error = False
            except (KeyError, OSError, SyntaxError, ValueError, TypeError) as exc:
                result, error = {'error': str(exc)}, True
            response['result'] = dict(content=[dict(type='text', text=json.dumps(result, ensure_ascii=False))],
                                      isError=error)
        else:
            response['error'] = dict(code=-32601, message='Unknown method')
        print(json.dumps(response, ensure_ascii=False), flush=True)


def make_holdouts(private, defect):
    pairs = []
    for label, shape, activation in [('none-replay', (1, 51, 64, 4), 'none'),
                                     ('silu-replay', (2, 37, 96, 3), 'silu')]:
        batch, length, channels, width = shape
        control = check_spec(example_spec(seed=1000 + secrets.randbelow(1000000), batch=batch,
                                          length=length, channels=channels, width=width, activation=activation))
        target = copy.deepcopy(control)
        target['tensors'][-1]['layout'] = 'cat_split_view'
        pair_dir = private/label
        case = make_case(pair_dir, defect)
        (pair_dir/'test_repro.py').write_text(export.render(case, target, control), encoding='utf-8')
        write_json(pair_dir/'specs.json', {'target': target, 'control': control})
        pairs.append(pair_dir)
    return pairs


def dsh_session(work, args, private):
    profile_path = Path.home()/'.dsh/profiles/desktop/cordis.patch.yml'
    credentials = Path.home()/'.dsh/.credentials.yaml'
    profile = yaml.load(profile_path.read_text(), Loader=ProfileLoader)
    provider = next(row['config']['providers']['chaosuan'] for row in profile if row.get('id') == 'llm-pi-ai')
    if not provider['baseURL'].startswith('https://api.scnet.cn/'):
        raise ValueError('Expected the configured SCNet provider')
    model = next(row for row in provider['models'] if row['id'] == MODEL)
    provider = {**provider, 'models': [{**model, 'maxTokens': 16384}],
                'compat': {**provider.get('compat', {}), 'supportsReasoningEffort': True}}
    python = Path(sys.executable).absolute()
    project = Path(__file__).resolve().parents[2]
    root = work/'session'
    root.mkdir()
    env = harness.environment(root, python)
    env['DSH_HOME'] = str(root/'profiles')
    patch = harness.dsh_patch(python, args.plugin.resolve(), base_url=provider['baseURL'], model=MODEL)
    for item in patch:
        if item.get('id') == 'llm-pi-ai':
            item['config'] = {'providers': {'chaosuan': provider}}
        elif item.get('id') == 'agent-default-model':
            item['config'] = {'provider': 'chaosuan', 'model': MODEL, 'reasoningEffort': 'low'}
        for component in item.get('insert', []):
            if component['id'] == 'mcp-operator':
                component['config'].update(serverName='conv1d', args=['-m', MODULE, '--serve', str(work),
                    '--gpu', args.gpu, '--deadline', str(time.monotonic() + args.wall_s)],
                    env={'PYTHONPATH': str(project), 'CONV1D_SSH_KEY': str(Path.home()/'.ssh/repro-agentbox')})
    patch.append(dict(id='credentials', disabled=False, config=dict(path=str(credentials), watch=False)))
    patch.extend(dict(id=name, disabled=True) for name in ('tool-fs', 'tool-bash'))
    patch_file = work/'dsh-patch.json'
    write_json(patch_file, patch)
    sandbox = work/'agent.sb'
    sandbox.write_text('(version 1)\n(allow default)\n' + '\n'.join(
        f'(deny file-read* file-write* (subpath {json.dumps(str(path))}))'
        for path in (private.resolve(), args.materials.resolve().parent, Path.home()/'.ssh/repro-agentbox.pub')))
    prompt = ('修复一个历史训练反向故障，用户看到因果一维卷积的前向正常，但部分合法输入的输入梯度有误。'
              '用 conv1d MCP context 读症状、接口和缺陷源码。在 H20 上自己调用 observe 排查，'
              '选出稳定失配和通过的对照。两份规格保持张量值不变，每次只改变一个布局。'
              '随后调用 export 冻结回归包，再自行提交完整的 Python kernel(*, x, weight, dy, activation) '
              '源码给 verify。允许在现有 FLA 前后向调用入口修复。保留数值语义和实际 FLA 路径。'
              '核对回执，有需要时迭代。预算最多 12 次观察和 3 份候选。已经通过时直接提交并总结，'
              '不必为了展示迭代提交一个明知错误的版本。最终说明以实际验证的输入、证据和版本为准。')
    (work/'prompt.txt').write_text(prompt)
    started = time.monotonic()
    stream = work/'session-stdout.jsonl'
    try:
        with stream.open('w') as stdout, (work/'session-stderr.log').open('w') as stderr:
            process = subprocess.run(['/usr/bin/sandbox-exec', '-f', str(sandbox), 'node', '--import',
                'data:text/javascript,console.debug%3D%20console.error%3B', str(harness.DSH_ENTRY),
                '--profile', 'headless', '--patch', str(patch_file), '--json', prompt], cwd=root, env=env,
                stdout=stdout, stderr=stderr, timeout=args.wall_s)
        exit_code = process.returncode
    except subprocess.TimeoutExpired:
        exit_code = 124
    rows = harness.session_events(stream)
    names = {row.get('tool') for row in rows if row.get('type') == 'tool_call'}
    write_json(work/'tool-calls.json', harness.tool_calls(rows, names))
    delivery = next((row['text'] for row in reversed(rows) if row['type'] == 'text'), '')
    result = dict(exit_code=exit_code, duration_s=round(time.monotonic()-started, 2), model=MODEL,
                  gpu=args.gpu, steps=sum(row.get('phase') == 'step_start' for row in rows),
                  final_event=any(row.get('type') == 'final' for row in rows), tools=sorted(names), delivery=delivery)
    write_json(work/'session-receipt.json', result)
    return result


def final_evaluation(work, args, private, holdouts, defect):
    fix = work/'submitted.py'
    if not fix.is_file():
        return None
    test = work/'regression'/'test_repro.py'
    if binding.sha256_file(test) != read_json(work/'export-receipt.json')['test']['sha256']:
        raise ValueError('Regression source changed after export')
    commitments = read_json(work/'holdout-commitments.json')
    if any(binding.sha256_file(p/'test_repro.py') != commitments[p.name] for p in holdouts):
        raise ValueError('A held-out case changed after the DSH session started')
    checks = []
    for name, path in [('visible', work/'regression'), *((p.name, p) for p in holdouts)]:
        receipt_path = work/f'final-{name}.json'
        result = independent(path, receipt_path, args.gpu, fix=fix)
        if result['identity']['versions']['fix']['sha256'] != binding.sha256_file(fix):
            raise ValueError('The independent evaluator used a different candidate')
        checks.append(dict(group=name, verdict=result['verdict'], reason_code=result['reason_code'],
                           source_hash=result['identity']['versions']['fix']['sha256'],
                           test_hash=result['identity']['test']['sha256']))
    for held in holdouts:
        upstream = private/f'upstream-{held.name}'
        make_case(upstream, defect, upstream=True)
        shutil.copyfile(held/'test_repro.py', upstream/'test_repro.py')
        result = independent(upstream, work/f'final-upstream-{held.name}.json', args.gpu)
        checks.append(dict(group=f'upstream-{held.name}', verdict=result['verdict'],
                           reason_code=result['reason_code'], test_hash=result['identity']['test']['sha256']))
    return checks


def independent(case, output, gpu, *, fix=None):
    argv = [sys.executable, '-m', 'operator_agent.repro.evaluate', '--case', str(case),
            '--backend', 'ssh', '--host', 'h20', '--gpu', gpu, '--timeout', '180',
            '--per-test-timeout', '60', '--output', str(output), '--quiet']
    if fix is None:
        argv.extend(['--remote-root', '/data3'])
    else:
        key = Path.home()/'.ssh/repro-agentbox'
        argv.extend(['--fix', str(fix), '--user', 'agentbox', '--ssh-key', str(key)])
    with output.with_suffix('.log').open('w') as log:
        completed = subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT, timeout=760)
    if not output.is_file():
        raise ValueError(f'Independent evaluator exited {completed.returncode}, see {output.with_suffix(".log")}')
    return read_json(output)


def fetch_defect_entry():
    key = Path.home()/'.ssh/repro-agentbox'
    source = subprocess.check_output(['ssh', '-o', 'BatchMode=yes', '-o', 'IdentitiesOnly=yes', '-i', str(key),
        'agentbox@h20', 'cat ' + shlex.quote(f'{REMOTE_CASE}/defect/fla/modules/conv/triton/ops.py')], text=True)
    lines = source.splitlines()
    functions = [node for node in ast.walk(ast.parse(source)) if isinstance(node, ast.FunctionDef)
                 and node.name in ('backward', 'causal_conv1d_bwd')]
    return '\n\n'.join('\n'.join(lines[node.lineno-1:node.end_lineno]) for node in functions) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--serve', type=Path)
    parser.add_argument('--deadline', type=float)
    parser.add_argument('--materials', type=Path)
    parser.add_argument('--plugin', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--gpu', default=GPU)
    parser.add_argument('--wall-s', type=int, default=1800)
    args = parser.parse_args()
    if args.serve:
        serve(Session(args.serve.resolve(), args.gpu, args.deadline))
        return 0
    if not (args.materials and args.plugin and args.output):
        parser.error('--materials, --plugin and --output are required')
    work = args.output.resolve()
    work.mkdir(parents=True)
    defect = (args.materials/'candidate.py').read_bytes()
    materials = work/'materials'
    make_case(materials, defect)
    for name in ('interface.md', 'symptom.md'):
        shutil.copyfile(args.materials/name, materials/name)
    (materials/'backward-entry.py').write_text(fetch_defect_entry(), encoding='utf-8')
    with tempfile.TemporaryDirectory(prefix='conv1d-final-only-') as temporary:
        private = Path(temporary).resolve()
        holdouts = make_holdouts(private, defect)
        write_json(work/'holdout-commitments.json', {p.name: binding.sha256_file(p/'test_repro.py') for p in holdouts})
        session = dsh_session(work, args, private)
        checks = final_evaluation(work, args, private, holdouts, defect)
        passed = (session['exit_code'] == 0 and session['final_event'] and checks is not None
                  and all(check['verdict'] == 'reproduced' for check in checks))
        result = dict(passed=passed, session=session, independent=checks)
        write_json(work/'evidence.json', result)
        print(json.dumps(result, ensure_ascii=False))
        return 0 if passed else 1


if __name__ == '__main__':
    raise SystemExit(main())
