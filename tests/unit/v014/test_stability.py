import json
from pathlib import Path

import pytest

from benchmarks.experiments.v014.trace_summary import counters, phase
from operator_agent.decide.workloads.windows import report


@pytest.mark.parametrize('field', ['gpu', 'inputs', 'torch', 'wheel'])
def test_window_drift_refuses_previous_gain(tmp_path, field):
    archive = Path(__file__).resolve().parents[3]/'docs/v014/installed'
    for name in ('cold', 'w1', 'w2'):
        (tmp_path/name).mkdir()
        raw = (archive/name/'results.jsonl').read_bytes()
        if name == 'w2':
            row = json.loads(raw)
            if field == 'inputs':
                row[field]['1024'] = '0'*64
            elif field == 'gpu':
                row[field] = '11111111-1111-1111-1111-111111111111'
            else:
                row[field] += '-changed'
            raw = json.dumps(row).encode()
        (tmp_path/name/'results.jsonl').write_bytes(raw)
    with pytest.raises(ValueError, match='Experiment drift'):
        report(tmp_path)


def test_timeline_merges_concurrent_streams():
    row = phase([(3, 13, 'a'), (5, 7, 'b'), (10, 14, '_swiglu_kernel'),
                 (16, 19, 'c'), (24, 25, '_rmsnorm_kernel')])
    assert row == dict(kernels=5, swiglu=1, rmsnorm=1, span_ns=22,
                       internal_gap_ns=7, max_gap_ns=5)


def test_ncu_rejects_unit_drift_or_unexpected_launch(tmp_path):
    path = tmp_path/'ncu.csv'
    header = '"Kernel Name","dram__bytes_read.sum","dram__bytes_write.sum","lts__t_bytes.sum"\n'
    sample = '"_swiglu_kernel","11","12","13"\n'
    for unit, count in [('KB', 1), ('byte', 2)]:
        path.write_text(header + f'"","byte","{unit}","byte"\n' + sample * count)
        with pytest.raises(ValueError):
            counters(path, ('_swiglu_kernel',))


def test_ssh_disconnect_only_polls_original_job():
    import subprocess
    from unittest.mock import Mock
    from benchmarks.experiments.v014.installed import run_once

    ssh = Mock(side_effect=[subprocess.CalledProcessError(255, 'ssh'), None])
    run_once(ssh, 'measure', 7)
    assert [call.args[0] for call in ssh.call_args_list] == [
        '(cd work && measure) && touch work/.finished-7', 'test -f work/.finished-7']


def test_timeout_without_receipt_never_redispatches():
    import subprocess
    from unittest.mock import Mock
    from benchmarks.experiments.v014.installed import run_once, UnconfirmedExit

    ssh = Mock(side_effect=[subprocess.TimeoutExpired('ssh', 1), subprocess.CalledProcessError(1, 'test')])
    with pytest.raises(UnconfirmedExit):
        run_once(ssh, 'measure', 4, wait_s=0)
    assert ssh.call_count == 2
    assert ssh.call_args.args == ('test -f work/.finished-4',)


def test_unconfirmed_job_keeps_machine_lease(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from benchmarks.experiments.v014 import installed

    plan = tmp_path/'plan.json'
    plan.write_text('{"gpu":"11111111-1111-1111-1111-111111111111"}')
    args = SimpleNamespace(output=tmp_path/'out', plan=plan, wheel=plan, remote='private',
                           model='model', host='h20', cpu=35, python='python3.12', mode='paired')
    monkeypatch.setenv(installed.gpu_lease.MACHINE_DIR_ENV, str(tmp_path/'leases'))
    monkeypatch.setattr(installed.subprocess, 'run', lambda *a, **kw: None)

    def interrupt(*args):
        raise installed.UnconfirmedExit()

    monkeypatch.setattr(installed, 'run_once', interrupt)
    with pytest.raises(installed.UnconfirmedExit):
        installed.run(args)
    lease = json.loads((args.output/'gpu-lease.json').read_bytes())
    assert installed.gpu_lease.machine_status(lease['machine_key'])


def test_stability_archive_uses_one_wheel_and_trajectory():
    root = Path(__file__).resolve().parents[3]/'docs/v014/stability'

    def read(name):
        return json.loads((root/name).read_bytes())

    assert report(root) == read('summary.json')['lengths']
    profile = read('profile.json')
    recovery = read('recovery.json')
    assert profile['wheel'] == recovery['wheel']
    assert profile['wheel'] in read('upgrade.json')['sha256']['new'].values()
    assert profile['alias_refused']
    for trial in recovery['trials']:
        assert trial['production_cleanup']['remote_execution'] == 'quiescent'
        assert trial['owned_after'] == 0 and trial['resume']['reserved'] == 1
    for name in ('w1', 'w2', 'w3'):
        run = read(name+'/results.jsonl')
        assert run['wheel'] == profile['wheel']
        for mode in ('timeline', 'fallback'):
            row = profile['runs'][mode]
            assert row['gpu'] == run['gpu']
            assert row['input_sha'] == run['inputs']['1024']
            assert row['token'] == run['results']['1024']['bc'][0][0]['C']['token']
    assert profile['metrics']['prefill']['swiglu'] == 28
    assert profile['metrics']['decode']['swiglu'] == 0


def test_restore_uses_accepted_lengths_and_numeric_evidence():
    root = Path(__file__).resolve().parents[3]/'docs/v014/stability'
    numeric = json.loads((root/'numeric.json').read_bytes())
    restore = json.loads((root/'restore.json').read_bytes())
    assert len(numeric) == 12
    assert all(row['BC']['first'] is None for row in numeric.values())
    assert all(row['BC']['mismatches'] == 0 for key, row in numeric.items() if key.endswith('-math'))
    assert restore['approved'] == {n: row['performance_confirmed'] for n, row in report(root).items()}
    for row in restore['phases']:
        expected = (28, 56) if restore['approved'].get(str(row['n'])) else (0, 0)
        assert (row['fusion'], row['projection']) == expected
    assert restore['restored'] and restore['partial']


def test_profiler_disconnect_keeps_lease(tmp_path, monkeypatch):
    from benchmarks.experiments.v014 import installed, profile_pair

    plan = tmp_path/'plan.json'
    plan.write_text('{"gpu":"11111111-1111-1111-1111-111111111111"}')
    capture = tmp_path/'swiglu-4096-prefill.bf16'
    capture.write_bytes(b'fixture')
    output = tmp_path/'profile'
    monkeypatch.setenv(installed.gpu_lease.MACHINE_DIR_ENV, str(tmp_path/'leases'))
    monkeypatch.setattr(profile_pair.subprocess, 'run', lambda *a, **kw: None)
    monkeypatch.setattr(profile_pair.subprocess, 'check_output', lambda *a, **kw: '')

    def interrupt(*args, **kwargs):
        raise installed.UnconfirmedExit()

    monkeypatch.setattr(profile_pair, 'run_once', interrupt)
    with pytest.raises(installed.UnconfirmedExit):
        profile_pair.run('h20', 'private', 'python3.12', 'model', plan, plan, capture, output)
    lease = json.loads((output/'gpu-lease.json').read_bytes())
    assert installed.gpu_lease.machine_status(lease['machine_key'])
