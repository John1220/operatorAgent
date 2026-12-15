"""Reverify a sealed Qwen candidate, then profile a one-change experiment on H20."""
import argparse
import hashlib
import json
import os
import time
import uuid
from pathlib import Path

from operator_agent.app import hitl_tools as tools
from operator_agent.app.host_workflow import context
from operator_agent.execute.backend_ownership import owned_worker_scope


def preflight(run, args, declaration, parent, gpu_uuid):
    """Measure the actual seed on the declared device before the first L3 window."""
    from operator_agent.decide.bench_cases import _rms_capture
    from operator_agent.decide.cuda_calibration import CHANNEL
    from operator_agent.decide.input_fidelity import check_readback, describe_inputs
    from operator_agent.decide.noise_preflight import run_preflight
    from operator_agent.execute import gpu_lease

    shape, = declaration['shapes']
    case = _rms_capture(tuple(shape))
    inputs = case.materialize()
    expected = describe_inputs(inputs)
    owner = uuid.uuid4().hex
    directory = run/'owned-worker'/owner
    directory.mkdir(parents=True)
    identity = dict(backend='ssh', shape=shape, capture_sha256=case.capture_sha256,
                    source_hash=hashlib.sha256(parent.encode()).hexdigest(),
                    device=dict(uuid=gpu_uuid, index=args.gpu_index))
    gpu_lease.acquire(run, owner=owner, host=args.host, gpu_uuid=gpu_uuid,
                      tool='rmsnorm_noise_preflight', deadline=time.time()+1200)
    try:
        with owned_worker_scope(directory, owner):
            backend, _ = tools._make_backend('ssh', host=args.host, work_dir=args.work_dir,
                                             timeout=300, persistent=True)

            def sample():
                result = backend.benchmark_with_baselines(parent, inputs, 'rmsnorm', precision='bf16',
                                                          baseline_priority=['pytorch_eager'])
                if not result.get('success'):
                    raise ValueError(result.get('error', 'benchmark failed'))
                timing = result['timing_receipt']
                if (result['baseline_selected'] != 'pytorch_eager' or timing['channel'] != CHANNEL
                        or timing['calibration_identity']['runtime']['gpu_uuid'] != gpu_uuid
                        or backend.selected_gpu != args.gpu_index
                        or not check_readback(expected, result.get('input_fidelity'))['input_fidelity_verified']):
                    raise ValueError('Preflight device, timing channel or input drift')
                return result['candidate']['median_time_ms']

            try:
                report = run_preflight(sample, reps=5, identity=identity, channel=CHANNEL,
                                       planned_effect_pct=5.0)
            finally:
                backend.close()
    finally:
        gpu_lease.release(run, owner)
    print('Preflight', report['action'], report['costs_ms'], report['reasons'])
    if report['action'] != 'start':
        (run/'refused.json').write_text(json.dumps(report, indent=2))
        raise ValueError('Noise preflight did not authorize this window')
    return report


def prepare_parent(run, args, declaration, budget):
    """Prepare only the preflight and baseline. DSH owns all subsequent choices."""
    from operator_agent.app.host_workflow import _verification_materials
    from operator_agent.core.contract import load_dict

    session = args.qwen_parent
    receipt = json.loads((session/'dsh-evidence.json').read_bytes())
    old = session/'session/run'
    contract = load_dict(json.loads((old/'contract.json').read_bytes())['contract'])
    number = receipt['final']['round']
    parent, evidence, _ = _verification_materials(old, contract, 'ssh', number)
    tools._require_full_l2(evidence, contract, number)
    if (receipt.get('error') or receipt['workload'] != declaration['request']
            or receipt['gpu_uuid'] != args.gpu_uuid
            or receipt['final']['source_hash'] != evidence['source_hash']
            or (session/'candidate.py').read_bytes() != parent.encode()):
        raise ValueError('A matching sealed Qwen v3 session is required')
    run.mkdir(parents=True, exist_ok=False)
    noise = preflight(run, args, declaration, parent, args.gpu_uuid)
    tools.prepare(declaration, run, host_budget=budget, seed_source=parent, preflight_receipt=noise)
    owner = uuid.uuid4().hex
    directory = run/'owned-worker'/owner
    directory.mkdir(parents=True)
    with owned_worker_scope(directory, owner):
        first = tools.verify(run, parent, backend='ssh', host=args.host, work_dir=args.work_dir,
                             timeout=600, persistent=True, stop_after='L3', candidate_origin='outer')
    if not first['levels'].get('L3') or first['validity'] != 'valid':
        raise ValueError('Baseline not eligible for a formal comparison')
    return parent


def run_experiment(args):
    run = args.run.resolve()
    source = (args.session/'candidate.py').read_bytes()
    receipt = json.loads((args.session/'dsh-evidence.json').read_bytes())
    if (receipt.get('error') or receipt['final']['source_hash'] != hashlib.sha256(source).hexdigest()
            or receipt['workload'] != 'qwen3-rmsnorm-bf16-v3'):
        raise ValueError('Expected a sealed Qwen v3 candidate')
    os.environ['OPERATOR_AGENT_REQUIRED_GPU_UUID'] = receipt['gpu_uuid']
    os.environ['OPERATOR_AGENT_REQUIRED_GPU'] = str(args.gpu_index)
    os.environ['OPERATOR_AGENT_WORKFLOW'] = 'host'
    parent = source.decode()
    if parent.count('num_warps=4') != 1:
        raise ValueError('Expected exactly one four-warp launch')
    child = parent.replace('num_warps=4', 'num_warps=1')
    declaration = dict(request=receipt['workload'], operator='rmsnorm', precision='bf16',
                       hardware='h20', shapes=[[args.batch*args.tokens, 2048]], dsl='triton',
                       required_caps=['real_device'])
    run.mkdir(parents=True, exist_ok=False)
    noise = preflight(run, args, declaration, parent, receipt['gpu_uuid']) if args.batch == 2 else None
    tools.prepare(declaration, run, host_budget=dict(max_verifications=3, wall_clock_s=2400),
                  seed_source=parent if noise else None, preflight_receipt=noise)
    target = dict(host=args.host, backend='ssh', work_dir=args.work_dir)
    def verify(code, **kw):
        owner = uuid.uuid4().hex
        directory = run/'owned-worker'/owner
        directory.mkdir(parents=True)
        with owned_worker_scope(directory, owner):
            result = tools.verify(run, code, timeout=600, persistent=True, stop_after='L3',
                                  candidate_origin='outer', **target, **kw)
        print('Verification', result['round'], result['levels'], result.get('validity'))
        if not result['levels'].get('L2'):
            raise ValueError('L2 failed, no profile or promotion')
        return result

    def profile(number):
        result = tools.profile(run, number, metric_group='extended', **target)
        print('NCU', result['profile_id'])
        return result['profile_id']

    verify(parent)
    if args.batch == 1:
        before = profile(1)
        plan = context(run, phase='optimize', verification_round=1,
                       hypothesis='One warp per row reduces cross-warp work and increases DRAM throughput.',
                       expected_metric_change='Higher DRAM throughput and lower independent L3 latency.',
                       change_description='Only num_warps 4 to 1',
                       metric_prediction=dict(metric='dram_throughput_pct', direction='increase'))
        exp = plan['context']['optimization']['experiment']['id']
        verify(child, experiment_id=exp)
        after = profile(2)
        comparison = context(run, phase='profile_compare', verification_round=2,
                             parent_profile_id=before, profile_id=after, experiment_id=exp)
        (run/'comparison.json').write_text(json.dumps(comparison, indent=2))
        final = verify(parent, verification_purpose='final',
                       override_reason='Recheck the sealed r5 model candidate, not a new unqualified variant.')
    else:
        verify(child)
        # Use the host ledger's recommendation. This is an operator-only result.
        final = verify(child, verification_purpose='final')
    print('Final', final.get('host_task', {}).get('formal_delivery'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--batch', type=int, choices=(1, 2), required=True)
    parser.add_argument('--tokens', type=int, choices=(32768, 40960), default=32768)
    parser.add_argument('--host', default='h20')
    parser.add_argument('--gpu-index', type=int, default=2)
    parser.add_argument('--work-dir', default='/data3/operator-work')
    args = parser.parse_args()
    if args.batch == 1 and args.tokens != 32768:
        parser.error('Single-request profiling uses the original 32768-token contract')
    run_experiment(args)
