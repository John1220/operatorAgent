"""Exercise a real host worker from failed verification through an offline replay."""
import copy
import io
import json
from pathlib import Path
import subprocess
import sys

from operator_agent.app import hitl_tools, mcp_server
from operator_agent.core import task_journal


def _call(tool, **arguments):
    request = dict(
        jsonrpc='2.0', id=1, method='tools/call',
        params=dict(name=tool, arguments=arguments))
    output = io.StringIO()
    mcp_server.serve(io.StringIO(json.dumps(request)+'\n'), output)
    response = json.loads(output.getvalue())
    return json.loads(response['result']['content'][0]['text'])


def test_host_repro_binds_observations_and_exports_replayable_test(tmp_path):
    run = tmp_path/'task'
    hitl_tools.prepare(dict(operator='relu', request='relu fp32', shapes=[[4, 8]],
                            precision='fp32', dsl='python'), run,
                       host_budget=dict(max_verifications=3, wall_clock_s=90))
    wrong = (
        'import numpy as np\n'
        'def kernel(X):\n'
        '    if X.shape[-1] == 8:\n'
        '        return X.copy()\n'
        '    return np.maximum(X, 0)\n'
    )
    failed = hitl_tools.verify(run, wrong, backend='fake', stop_after='L2')
    assert failed['route']['kind'] == 'numeric'
    args = dict(run_dir=str(run), verification_round=failed['round'])
    context = _call('operator_context', backend='fake', phase='repair', **args)
    target = context['context']['repro']['example_spec']
    match = copy.deepcopy(target)
    match['tensors'][0]['shape'][-1] = 7
    observed = _call('operator_repro_observe', spec=target, **args)
    assert observed.get('verdict') == 'mismatch', observed
    assert observed['comparison']['n_bad'] > 0
    assert observed['comparison']['impl_nonfinite'] == 0
    control = _call('operator_repro_observe', spec=match, **args)
    assert control.get('verdict') == 'match', control

    refused = _call('operator_repro_export', target_observation=control['observation_id'],
                    control_observation=observed['observation_id'], **args)
    assert refused['error'] == 'invalid_repro_observation'
    exported = _call('operator_repro_export', target_observation=observed['observation_id'],
                     control_observation=control['observation_id'], **args)
    assert exported.get('self_check') == 'passed', exported
    assert Path(exported['test']).is_file()
    assert Path(exported['evidence']).is_file()

    fixed = tmp_path/'fixed.py'
    fixed.write_text('import numpy as np\ndef kernel(X):\n    return np.maximum(X, 0)\n')
    output = tmp_path/'evaluation.json'
    replay = subprocess.run([sys.executable, '-m', 'operator_agent.repro.evaluate',
                             '--case', exported['artifact_dir'], '--fix', str(fixed),
                             '--output', str(output)], capture_output=True, text=True, timeout=30)
    assert replay.returncode == 0, replay.stderr
    assert json.loads(output.read_text())['verdict'] == 'reproduced'
    packaged = subprocess.run([sys.executable, '-m', 'pytest', '-q', 'test_repro.py',
                               '-k', 'test_control'], cwd=exported['artifact_dir'],
                              capture_output=True, text=True, timeout=30)
    assert packaged.returncode == 0, packaged.stdout + packaged.stderr

    jobs = task_journal.fold(task_journal.read_events(run))['jobs']
    assert jobs[observed['observation_id']]['result'] == 'received'
    assert jobs[control['observation_id']]['operation'] == 'repro_observe'
    assert sum(row['operation'] == 'repro_export' for row in jobs.values()) == 2
    status = _call('operator_status', run_dir=str(run))
    assert status['host_task']['reserved'] == 1

    receipt = Path(observed['evidence'])
    receipt.chmod(0o600)
    receipt.write_text(receipt.read_text() + '\n')
    refused = _call('operator_repro_export', target_observation=observed['observation_id'],
                    control_observation=control['observation_id'], **args)
    assert refused['error'] == 'invalid_repro_observation'
