"""Separate process using the same runtime, pin and data as the DSH MCP server."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import uuid

from operator_agent.app import hitl_tools
from operator_agent.app.tool_calls import ToolCall
from operator_agent.core.contract import freeze_from_task
from operator_agent.decide.bench_cases import case_spec
from operator_agent.decide.cuda_calibration import CHANNEL
from operator_agent.decide.input_fidelity import check_readback, describe_inputs
from operator_agent.decide.noise_preflight import run_preflight
from operator_agent.execute import gpu_lease
from operator_agent.execute.backend_ownership import owned_worker_scope


def preflight(run, source, decl, directory, gpu):
    contract = freeze_from_task(hitl_tools.build_task(decl))
    case, = contract.cases
    arrays = case.materialize()
    op = decl['operator']
    reference = contract.reference_contract
    kwargs = {}
    if reference:
        kwargs.update(reference_contract=reference.content_dict())
    elif not case.capture_sha256:
        kwargs.update(input_seed=case_spec(case))
    identity = dict(backend='ssh', shape=decl['shapes'][0], capture_sha256=case.capture_sha256,
                    source_hash=hashlib.sha256(source.encode()).hexdigest(),
                    device=dict(uuid=gpu, index=int(os.environ['OPERATOR_AGENT_REQUIRED_GPU'])))
    owner = uuid.uuid4().hex
    worker = run/'owned-worker'/owner
    worker.mkdir(parents=True)
    gpu_lease.acquire(run, owner=owner, host='h20', gpu_uuid=gpu, tool='study_preflight', deadline=time.time()+1200)
    try:
        with owned_worker_scope(worker, owner):
            backend, _ = hitl_tools._make_backend('ssh', host='h20', work_dir=directory, timeout=480, persistent=True)

            def sample():
                r = backend.benchmark_with_baselines(source, arrays, op, precision=decl['precision'],
                                                     baseline_priority=['pytorch_eager'], **kwargs)
                if not r.get('success'):
                    raise ValueError(str(r.get('error', r))[:480])
                timing = r['timing_receipt']
                if (timing['channel'] != CHANNEL or timing['calibration_identity']['runtime']['gpu_uuid'] != gpu
                        or backend.selected_gpu != identity['device']['index']):
                    raise ValueError('Preflight device drift')
                if kwargs.get('input_seed'):
                    if not r.get('input_seed_used'):
                        raise ValueError('Missing seeded inputs')
                elif not check_readback(describe_inputs(arrays), r.get('input_fidelity'))['input_fidelity_verified']:
                    raise ValueError('Preflight bytes changed')
                return r['candidate']['median_time_ms']

            try:
                return run_preflight(sample, reps=5, identity=identity, channel=CHANNEL, planned_effect_pct=5.)
            finally:
                backend.close()
    finally:
        gpu_lease.release(run, owner)


def start(work):
    run = work/'run'
    setup = json.loads((work/'setup.json').read_text())
    decl = setup['declaration']
    source = (work/'seed.py').read_text()
    directory = (work/'remote').read_text()
    run.mkdir(exist_ok=True)
    for index in range(3):
        receipt = preflight(run, source, decl, directory, setup['gpu'])
        (work/f'window-{index}.json').write_text(json.dumps(receipt))
        print('window', receipt['action'], receipt['costs_ms'], flush=True)
        if receipt['action'] == 'start':
            break
        time.sleep(10)
    else:
        raise ValueError('No qualified performance window')
    hitl_tools.prepare(decl, run, host_budget=setup['budget'], seed_source=source, preflight_receipt=receipt,
                       candidate_plan=setup.get('candidate_plan'))
    call = ToolCall('operator_verify', dict(run_dir=str(run), code=source, candidate_origin='outer',
        verification_purpose='explore', backend='ssh', host='h20', work_dir=directory,
        persistent=True, timeout=480, stop_after='L3'))
    while (reply := call.poll()) is None:
        time.sleep(.15)
    body = json.loads(reply['content'][0]['text'])
    print('baseline', body.get('levels'), body.get('validity'), body.get('error'), flush=True)
    if not body.get('levels', {}).get('L2'):
        raise ValueError(str(body)[:500])


if __name__ == '__main__':
    start(Path(sys.argv[1]))
