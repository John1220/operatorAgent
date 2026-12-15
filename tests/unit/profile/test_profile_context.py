"""Optimize context carries the source-bound NCU experiment forward."""
import hashlib
import json
from pathlib import Path

import pytest

from operator_agent.app import hitl_tools as ht
from operator_agent.app import host_workflow as hw
from operator_agent.core.run_contract import code_hash
from operator_agent.execute import profile_budget as pb


DECL = dict(operator='relu', request='relu fp32', shapes=[[4, 8]], precision='fp32')
CODE = 'import numpy as np\ndef kernel(X):\n    return np.maximum(X, 0)\n'


def test_optimize_context_includes_bound_profile_summary(tmp_path):
    run = tmp_path/'task'
    prepared = ht.prepare(DECL, run, host_budget=dict(max_verifications=3, wall_clock_s=600))
    verified = ht.verify(run, CODE, backend='fake', stop_after='L2')
    directory = run/'profile-1'
    directory.mkdir()
    receipt = dict(
        schema='operator-profile-v1', profile_id=1,
        verification_round=verified['round'], source_hash=verified['source_hash'],
        gpu=dict(index=3, uuid='GPU-test', name='NVIDIA H20'),
        totals=dict(launches=1, dram_read_bytes=1024, duration_ns=2048),
        launches=[dict(kernel='_relu_kernel', nvtx='candidate', l2_hit_pct=88.0,
                       warps_pct=12.0, long_scoreboard_pct=11.0)],
        range_ok=True, decoy_seen=False, reexport=dict(match=True, reasons=[]),
        cache_conditions=dict(profile=dict(cache_control='none')),
        ncu=dict(version='fixture'), wall_s=1.0)
    receipt_path = directory/'receipt.json'
    receipt_path.write_text(json.dumps(receipt))
    complete = dict(schema='operator-profile-complete-v1', evidence_complete=True,
                    binding=dict(profile_id=1, verification_round=verified['round'],
                                 source_hash=verified['source_hash']),
                    files_sha256={'receipt.json': hashlib.sha256(receipt_path.read_bytes()).hexdigest()})
    (directory/'complete.json').write_text(json.dumps(complete))
    ledger = pb.ProfileBudget(run)
    reservation = ledger.reserve(timeout_s=60)
    ledger.finish(reservation['id'], status='completed', receipt=str(receipt_path))

    result = hw.context(run, phase='optimize', backend='fake',
                        verification_round=verified['round'],
                        hypothesis='DRAM reads include a redundant full pass',
                        expected_metric_change='Reduce dram__bytes_read.sum by about one logical input')
    optimization = result['context']['optimization']
    experiment = optimization['experiment']
    assert experiment['status'] == 'observed'
    assert experiment['bottleneck_hypothesis'].startswith('DRAM reads')
    ref = experiment['observed_result'][0]
    assert ref == dict(profile_id=1, source_hash=verified['source_hash'],
                       receipt_sha256=complete['files_sha256']['receipt.json'])
    assert len(optimization['profile_evidence']) == 1
    profile = optimization['profile_evidence'][0]
    assert profile['source_hash'] == code_hash(CODE)
    assert profile['totals']['dram_read_bytes'] == 1024
    assert profile['launches'][0]['l2_hit_pct'] == 88.0
    assert optimization['experiment_protocol']['required_fields'][0] == 'source_hash'
    assert prepared['contract_hash'] == result['contract_hash']

    followup = hw.context(run, phase='optimize', backend='fake',
                          verification_round=verified['round'],
                          hypothesis='Fuse the two passes into one kernel',
                          expected_metric_change='Keep L2 correctness and reduce independent L3 latency')
    history = followup['context']['optimization']['experiment_history']
    assert [row['id'] for row in history] == [experiment['id']]
    assert history[0]['observed_result'][0]['source_hash'] == code_hash(CODE)
    with pytest.raises(ht.ToolError) as error:
        hw.context(run, phase='optimize', backend='fake',
                   verification_round=verified['round'], hypothesis='only one side')
    assert error.value.code == 'experiment_incomplete'


def _task_with_profiles(tmp_path):
    run = tmp_path/'task'
    ht.prepare(DECL, run, host_budget=dict(max_verifications=4, wall_clock_s=600))
    verification = ht.verify(run, CODE, backend='fake', stop_after='L2')
    ledger = pb.ProfileBudget(run)
    for index in (1, 2):
        entry = ledger.reserve(timeout_s=60)
        directory = run/f'profile-{index}'
        directory.mkdir()
        binding = dict(profile_id=entry['id'], verification_round=verification['round'],
                       source_hash=verification['source_hash'])
        receipt = dict(schema='operator-profile-v1', **binding,
                       launches=[dict(kernel=f'k{i}', nvtx='x'*4000) for i in range(32)])
        path = directory/'receipt.json'
        path.write_text(json.dumps(receipt))
        (directory/'complete.json').write_text(json.dumps(dict(
            schema='operator-profile-complete-v1', evidence_complete=True, binding=binding,
            files_sha256={'receipt.json': hashlib.sha256(path.read_bytes()).hexdigest()})))
        ledger.finish(entry['id'], status='completed', receipt=str(path))
    return run


def test_read_only_profile_paging_and_isolated_failures(tmp_path):
    from operator_agent.app import mcp_server as mcp

    run = _task_with_profiles(tmp_path)
    args = dict(run_dir=str(run), phase='profile_detail', backend='fake',
                verification_round=1, profile_id=2, limit=16)
    before = (run/'profiles.json').read_bytes()
    names = []
    while True:
        body = mcp._call_tool('operator_context', args)['content'][0]['text']
        assert len(body.encode('utf-16-le')) <= 2 * 48000
        page = json.loads(body)['context']['profile']
        names.extend(item['kernel'] for item in page['launches'])
        if page['next_offset'] is None:
            break
        args['offset'] = page['next_offset']
    assert names == [f'k{i}' for i in range(32)]
    assert not (run/'experiments').exists()
    assert not (run/'contexts').exists()
    assert (run/'profiles.json').read_bytes() == before
    for override in (dict(limit=0), dict(offset=-1), dict(profile_id=True),
                     dict(profile_id=3), dict(offset=32), dict(hypothesis='x')):
        with pytest.raises(ht.ToolError):
            hw.context(**{**args, **override})
    (run/'profile-1/receipt.json').write_text('{}')
    with pytest.raises(ht.ToolError, match='profile_evidence_refused'):
        hw.context(**{**args, 'profile_id': 1})
    opt = hw.context(run, phase='optimize', backend='fake', verification_round=1)['context']['optimization']
    assert opt['refused_profiles'][0]['profile_id'] == 1
    assert [p['profile_id'] for p in opt['profile_evidence']] == [2]
    assert len(opt['profile_evidence'][0]['launches']) == 1
    assert opt['profile_evidence'][0]['launch_count'] == 32


def test_history_pressure_preserves_current_profile_refs(tmp_path):
    run = _task_with_profiles(tmp_path)
    args = dict(phase='optimize', backend='fake', verification_round=1)
    first = hw.context(run, **args)
    assert len(first['context']['optimization']['profile_evidence']) == 2
    plan = first['context']['optimization']['experiment']
    path = run/'experiments'/f"{plan['id']}.json"
    plan['observed_result'] = [{'legacy': 'x'*60000}]
    path.write_text(json.dumps(plan))
    payload = hw.context(run, **args)
    assert hw.reply_size(payload) <= hw.CONTEXT_REPLY_LIMIT
    opt = payload['context']['optimization']
    assert opt['omitted']['history_details'] == 1
    assert [r['profile_id'] for r in opt['experiment']['observed_result']] == [1, 2]
    assert json.loads(path.read_text()) == plan


def test_utf16_guard_agrees_before_mcp_delivery():
    from operator_agent.app import mcp_server as mcp

    payload = {'x': '😀'*24000}
    assert hw.reply_size(payload) > 48000 > len(json.dumps(payload, ensure_ascii=False))
    with pytest.raises(ht.ToolError, match='context_too_large'):
        mcp._text_result(payload, compact=True)


@pytest.mark.parametrize('drift', ['none', 'gpu', 'case', 'contract', 'source', 'round'])
def test_ssh_binding_survives_only_consistent_receipts(tmp_path, drift):
    from operator_agent.decide.bench_cases import case_spec

    run = _task_with_profiles(tmp_path)
    _, _, contract = hw.prepared_task(run)
    digest = case_spec(contract.cases[0])['digest']
    gpu = 'GPU-aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa'
    runtime = dict(gpu_uuid=gpu)
    metrics = dict(timing_receipt=dict(calibration_identity=dict(runtime=runtime)), selected_gpu=2)
    verification = dict(backend='ssh', round=1, source_hash=code_hash(CODE),
                        verdicts=[dict(level='L3', metrics=metrics)])
    directory = run/'profile-1'
    path = directory/'receipt.json'
    receipt = json.loads(path.read_text())
    runner = directory/'result.json'
    runner.write_text(json.dumps(dict(success=True, gpu_uuid=gpu[4:])))
    receipt.update(contract_hash=contract.hash, case=dict(index=0, digest=digest),
                   gpu=dict(index=2, uuid=gpu),
                   hashes={'result.json': hashlib.sha256(runner.read_bytes()).hexdigest()})
    manifest = directory/'complete.json'
    complete = json.loads(manifest.read_text())
    complete['binding'].update(contract_hash=contract.hash, case_digest=digest)
    if drift == 'gpu':
        runtime['gpu_uuid'] = gpu.replace('a', 'b')
    elif drift == 'case':
        receipt['case']['digest'] = complete['binding']['case_digest'] = 'other'
    elif drift == 'contract':
        receipt['contract_hash'] = complete['binding']['contract_hash'] = 'other'
    elif drift == 'source':
        verification['source_hash'] = 'other'
    elif drift == 'round':
        verification['round'] = 2
    path.write_text(json.dumps(receipt))
    complete['files_sha256'].update(receipt['hashes'])
    complete['files_sha256']['receipt.json'] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest.write_text(json.dumps(complete))
    if drift == 'none':
        page = hw._profile_detail(run, contract, verification, 1, 0, 1)
        assert page['context']['profile']['case_digest'] == digest
    else:
        with pytest.raises(ht.ToolError, match='profile_evidence_refused'):
            hw._profile_detail(run, contract, verification, 1, 0, 1)


def test_large_preview_falls_back_to_digest_without_mutating_receipts(tmp_path):
    run = _task_with_profiles(tmp_path)
    path = run/'profile-1/receipt.json'
    receipt = json.loads(path.read_text())
    receipt['launches'][0]['kernel'] = 'x'*50000
    receipt['totals'] = {'wide': 'x'*50000}
    path.write_text(json.dumps(receipt))
    manifest = path.parent/'complete.json'
    complete = json.loads(manifest.read_text())
    complete['files_sha256']['receipt.json'] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest.write_text(json.dumps(complete))
    args = dict(run_dir=run, backend='fake', verification_round=1)
    opt = hw.context(phase='optimize', **args)['context']['optimization']
    assert opt['omitted']['launches'] and opt['omitted']['profile_summary']
    assert opt['profile_evidence'][0]['receipt_sha256'] == complete['files_sha256']['receipt.json']
    assert json.loads(path.read_text()) == receipt
    with pytest.raises(ht.ToolError, match='context_too_large'):
        hw.context(phase='profile_detail', profile_id=1, **args)
