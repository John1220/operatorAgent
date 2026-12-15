"""Task-bound numerical probes and independently evaluable regression tests."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
from time import monotonic

from . import host_workflow, tool_calls
from .hitl_tools import ToolError
from ..core import task_journal
from ..core.run_contract import audit_value, code_hash, digest
from ..execute.host_task_budget import HostTaskBudget, HostTaskBudgetError
from ..execute.task_cancellation import publish_json, read_json, valid_invocation
from ..repro import binding, evaluator, export as export_test, inputspec, observe as probe
from ..repro.infra import gpu as gpu_picker
from ..repro.task_reference import source_for

_TEST = 'test_repro.py'
_TEST_CLASS = 'KernelRegression'
_TARGET = 'test_target'
_CONTROL = 'test_control'
_OBSERVATION = 'repro-observation.json'
_RECEIPT = 'repro-export-receipt.json'


def repro_materials(task, contract, verification, backend):
    """Describe the inputs for supported numerical L2 failure investigations."""
    precision = task.constraints.precision.value
    dtype = {'fp16': 'float16', 'fp32': 'float32'}.get(precision)
    levels = verification.get('levels') or {}
    numeric = (levels.get('L1') is True and levels.get('L2') is False
               and (verification.get('route') or {}).get('kind') == 'numeric')
    if not numeric or dtype is None or not contract.cases or source_for(task, contract) is None:
        return None
    case = contract.cases[0]
    profile = contract.reference_contract
    if profile is not None and contract.kernel_type == 'layernorm':
        case = contract.correctness_suite.cases[0].inputs
    device = 'cuda' if backend == 'ssh' or task.target.dsl == 'triton' or profile else 'cpu'
    spec = dict(schema=inputspec.SCHEMA,
                case_id=f'{contract.hash[:16]}-verify-{verification["round"]}',
                seed=case.seed, dtype=dtype, rng=inputspec.RNG_ALGORITHMS[0],
                dist=inputspec.DISTRIBUTIONS[0], device=device,
                tensors=[dict(name=t.name, shape=list(t.shape)) for t in case.tensors],
                scalars=dict(case.scalars))
    return dict(verification_round=verification['round'], example_spec=spec,
                layouts=list(inputspec.LAYOUTS),
                instructions='Observe a numeric mismatch and a passing control. Change one input '
                'factor between them, preserve tensor names and order, then export their IDs.')


def _bound_round(run_dir, verification_round):
    run, task, contract = host_workflow.prepared_task(run_dir)
    context = tool_calls.repro_context(run)
    if context is None:
        raise ToolError('repro_supervisor_required', 'Dispatch this tool through the host supervisor.')
    if type(verification_round) is not int or verification_round < 1:
        raise ToolError('verification_required', 'Select a completed verification_round.')
    source, verification, directory = host_workflow._verification_materials(
        run, contract, None, verification_round)
    try:
        snapshot = HostTaskBudget(run, contract.hash).snapshot(readonly=True)
        journal = task_journal.fold(task_journal.read_events(run))
    except (HostTaskBudgetError, task_journal.JournalError) as error:
        raise ToolError(error.code, error.detail) from error
    accepted = any(row.get('evidence') == str(directory/'result.json')
                   and row['status'] == 'completed'
                   and row.get('accepted_by_supervisor') is not False
                   and row.get('finished_after_deadline') is False
                   and row.get('source_hash') == verification['source_hash']
                   for row in snapshot['records'])
    if not accepted or verification.get('round') != verification_round:
        raise ToolError('verification_refused', 'The task ledger must accept this verification round.')
    if not task_journal.is_open(journal) or snapshot['development_closed']:
        raise ToolError('repro_task_closed', 'Repro is available while the task is open for development.')
    materials = repro_materials(task, contract, verification, verification['backend'])
    if materials is None:
        raise ToolError('repro_round_unsupported',
                        'Select a numerical L2 failure with a supported FP16 or FP32 reference.')
    example = materials['example_spec']
    gate = dict(precision=task.constraints.precision.value, task_max_error=contract.max_error)
    sealed_tolerance = verification['contract']['contract'].get('tolerance')
    if sealed_tolerance is not None:
        gate.update(sealed_tolerance)
    if contract.reference_contract is not None:
        gate['reference_contract'] = contract.reference_contract.content_dict()
    case = dict(schema=evaluator.CASE_SCHEMA, case_id=example['case_id'],
                versions={'defect': 'impl.py'}, reference='reference.py', test=_TEST,
                target_tests=[f'{_TEST}::{_TEST_CLASS}::{_TARGET}'],
                control_tests=[f'{_TEST}::{_TEST_CLASS}::{_CONTROL}'], gate=gate,
                export={'class': _TEST_CLASS, 'target': {'id': _TARGET},
                        'control': {'id': _CONTROL}})
    reference = source_for(task, contract)
    identity = dict(contract_hash=contract.hash, source_hash=verification['source_hash'],
                    verification_round=verification_round, reference_sha256=code_hash(reference),
                    gate_sha256=digest(evaluator.gate_settings(case)))
    return run, context, journal, example, case, identity, source, reference


def _check_spec(spec, example, *, backend):
    try:
        inputspec.require(spec)
    except inputspec.SpecError as error:
        raise ToolError('invalid_repro_spec', str(error)) from error
    if spec['case_id'] != example['case_id'] or spec['dtype'] != example['dtype']:
        raise ToolError('invalid_repro_spec', 'Use the case ID and dtype from the repair context.')
    shapes = {t['name']: tuple(t['shape']) for t in spec['tensors']}
    expected = {t['name']: len(t['shape']) for t in example['tensors']}
    if (shapes.keys() != expected.keys()
            or any(len(shape) != expected[name] or any(dim <= 0 for dim in shape)
                   for name, shape in shapes.items())):
        raise ToolError('invalid_repro_spec', 'Keep tensor names and ranks, with positive dimensions.')
    scalars = spec.get('scalars', {})
    if (scalars.keys() != example['scalars'].keys()
            or any(type(value) is not type(example['scalars'][name])
                   for name, value in scalars.items())):
        raise ToolError('invalid_repro_spec', 'Keep scalar names and value types from the repair context.')
    if ((backend == 'ssh' or example['device'] == 'cuda') and spec['device'] != 'cuda'):
        raise ToolError('invalid_repro_spec', 'This configuration requires CUDA inputs.')
    if 'A' in shapes and shapes['A'][-1] != shapes['B'][-2]:
        raise ToolError('invalid_repro_spec', 'Matrix multiplication input dimensions must agree.')
    if 'Q' in shapes and len({shapes[name] for name in ('Q', 'K', 'V')}) != 1:
        raise ToolError('invalid_repro_spec', 'Attention Q, K and V must have the same shape.')
    if 'X' in shapes and any(shapes[name] != shapes['X'][-1:]
                             for name in ('weight', 'bias') if name in shapes):
        raise ToolError('invalid_repro_spec', 'Affine inputs must match the last dimension of X.')
    if 'R' in shapes and shapes['R'] != shapes['X']:
        raise ToolError('invalid_repro_spec', 'Residual input R must have the same shape as X.')


def _connection(options):
    backend = options.get('backend', 'local')
    details = {key: options[key] for key in ('host', 'port', 'user', 'remote_python')
               if backend == 'ssh' and options.get(key) is not None}
    return dict(details, backend=backend)


def _remaining(context):
    seconds = context['deadline'] - monotonic()
    if seconds <= 0:
        raise ToolError('repro_timeout', 'The reproduction invocation reached its deadline.')
    return seconds


def _execution(options, context, *, selected=None):
    execution = {key: value for key, value in options.items()
                 if key != 'timeout' and value is not None}
    if execution.get('backend') == 'ssh':
        try:
            gpu, choice = gpu_picker.resolve(
                selected or execution.get('gpu'), backend='ssh', host=execution.get('host'),
                port=execution.get('port'), user=execution.get('user'),
                key_path=execution.get('key_path'), deadline=context['deadline'])
        except ValueError as error:
            raise ToolError('invalid_repro_arguments', str(error)) from error
        if gpu is None:
            raise ToolError('repro_gpu_unavailable', 'Select an available GPU or pass its index or UUID.')
        execution.update(gpu=gpu, gpu_choice=choice)
        execution.setdefault('remote_root', '/tmp')
    execution.update(timeout=_remaining(context), log=lambda message: None)
    return execution


def _write_case(directory, case, source, reference):
    publish_json(directory/'evaluator.json', case)
    (directory/'impl.py').write_bytes(source.encode('utf-8'))
    (directory/'reference.py').write_bytes(reference.encode('utf-8'))


def observe(run_dir, verification_round, spec, **options):
    run, context, _, example, case, identity, source, reference = _bound_round(
        run_dir, verification_round)
    _check_spec(spec, example, backend=options.get('backend', 'local'))
    invocation = context['invocation_id']
    call_dir = run/'tool-calls'/invocation
    execution = _execution(options, context)
    try:
        with tempfile.TemporaryDirectory(prefix='repro-case-', dir=call_dir) as staging:
            _write_case(Path(staging), case, source, reference)
            receipt = probe.observe(staging, spec=spec, **execution)
    except (ValueError, OSError) as error:
        raise ToolError('repro_observe_failed', str(error)) from error
    result = receipt.get('observation') or {}
    verdict = result.get('verdict', receipt['status'])
    if receipt['status'] == 'ok' and (
            result.get('impl_sha256') != identity['source_hash']
            or result.get('reference_sha256') != identity['reference_sha256']
            or result.get('spec_sha256') != inputspec.digest(spec)):
        raise ToolError('repro_observation_drift', 'The execution did not use the bound inputs or sources.')
    evidence = call_dir/_OBSERVATION
    publish_json(evidence, audit_value(dict(binding=identity, spec=spec, receipt=receipt,
                                            connection=_connection(options))))
    return audit_value(dict(ok=receipt['status'] == 'ok', observation_id=invocation,
                            verdict=verdict, comparison=result.get('comparison'),
                            detail=result.get('error') or receipt['run'].get('reason'),
                            evidence=str(evidence), evidence_sha256=binding.sha256_file(evidence),
                            **identity))


def _observation_for(run, journal, observation_id, verdict, identity):
    if not valid_invocation(observation_id):
        raise ToolError('invalid_repro_observation', 'Use an observation_id returned by this task.')
    job = journal['jobs'].get(observation_id) or {}
    if (job.get('operation') != 'repro_observe' or job.get('outcome') != 'completed'
            or job.get('result') != 'received'):
        raise ToolError('invalid_repro_observation', 'Observation has no accepted tool receipt in this task.')
    directory = run/'tool-calls'/observation_id
    path = directory/_OBSERVATION
    if directory.is_symlink() or path.is_symlink():
        raise ToolError('invalid_repro_observation', 'Observation evidence must be task-owned.')
    saved = read_json(path)
    worker = read_json(directory/'worker-result.json') or {}
    try:
        output = json.loads(worker['response']['content'][0]['text'])
        if (saved is None or saved['binding'] != identity
                or output['evidence_sha256'] != binding.sha256_file(path)
                or output['verdict'] != verdict or output['observation_id'] != observation_id
                or output['ok'] is not True):
            raise ValueError('observation identity or verdict mismatch')
    except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
        raise ToolError('invalid_repro_observation',
                        f'Expected an intact {verdict} observation from this verification round.') from error
    return saved


def _changes(left, right):
    fields = sum(left[key] != right[key] for key in ('seed', 'device', 'dtype'))
    if [t['name'] for t in left['tensors']] != [t['name'] for t in right['tensors']]:
        return fields + 2
    fields += any(a['shape'] != b['shape'] for a, b in zip(left['tensors'], right['tensors']))
    for a, b in zip(left['tensors'], right['tensors']):
        fields += a.get('layout', 'contiguous') != b.get('layout', 'contiguous')
        fields += a.get('scale', 1.0) != b.get('scale', 1.0)
    fields += sum(left['scalars'][key] != right['scalars'][key] for key in left.get('scalars', {}))
    return fields


def export(run_dir, verification_round, target_observation, control_observation, **options):
    run, context, journal, _, case, identity, source, reference = _bound_round(
        run_dir, verification_round)
    target = _observation_for(run, journal, target_observation, 'mismatch', identity)
    control = _observation_for(run, journal, control_observation, 'match', identity)
    placements = [item['receipt']['host'].get('gpu') for item in (target, control)]
    if (target['connection'] != control['connection'] or target['connection'] != _connection(options)
            or placements[0] != placements[1]
            or (options.get('gpu') and options['gpu'] != placements[0])
            or target['spec']['device'] != control['spec']['device']):
        raise ToolError('repro_environment_mismatch',
                        'Use the same backend, device and GPU for the pair and export.')
    if _changes(target['spec'], control['spec']) != 1:
        raise ToolError('repro_control_invalid', 'The control should differ by one input factor.')
    directory = run/'tool-calls'/context['invocation_id']
    artifact_dir = directory/'repro-export'
    execution = _execution(options, context, selected=placements[0])
    with tempfile.TemporaryDirectory(prefix='repro-case-', dir=directory) as staging:
        staging = Path(staging)
        _write_case(staging, case, source, reference)
        rendered = staging/_TEST
        receipt = export_test.export(staging, target_spec=target['spec'],
                                     control_spec=control['spec'], out=rendered,
                                     deadline=context['deadline'], **execution)
        _remaining(context)
        details = dict(binding=identity, target_observation=target_observation,
                       control_observation=control_observation, receipt=receipt)
        if receipt['status'] != 'passed':
            evidence = directory/_RECEIPT
            publish_json(evidence, audit_value(details))
            raise ToolError('repro_self_check_failed', 'The target and control did not pass self-check.',
                            extra=dict(evidence=str(evidence), reasons=receipt['reasons']))
        bundle = staging/'bundle'
        manifest = binding.build(bundle, version=staging/'impl.py', reference=staging/'reference.py',
                                 test=rendered, gate_config=evaluator.gate_settings(case))
        publish_json(bundle/'evaluator.json', case)
        manifest['files'].update({name: binding.sha256_file(bundle/name)
                                  for name in ('evaluator.json', 'conftest.py')})
        publish_json(bundle/_RECEIPT, audit_value({**details, 'files_sha256': manifest['files']}))
        bundle.rename(artifact_dir)
    return dict(ok=True, self_check='passed', artifact_dir=str(artifact_dir),
                test=str(artifact_dir/_TEST), evidence=str(artifact_dir/_RECEIPT), **identity)
