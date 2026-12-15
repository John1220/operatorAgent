"""The eighth link: a registered counter prediction must be *closable*, not just registered.

Early sessions registered a metric_prediction, verified the child, and stopped there:
the parent counters were never re-read against the child, so every trial ended as
`counter_check: not_observed`. Three mechanisms caused it, and each one is pinned here:

1. the capture gate treated "an NCU already exists" as "no NCU is needed", which
   removed exactly the child capture that closes the loop;
2. `pair_available` demanded two spare slots even when the parent report was
   already on disk, so a one-capture close looked unaffordable;
3. profile evidence was bound to one verification round, so the parent report
   disappeared from the context the moment the child became the current round.
"""
import hashlib
import json

import pytest

from operator_agent.app import hitl_tools as ht
from operator_agent.app import host_workflow as hw
from operator_agent.execute import profile_budget as pb


DECL = dict(operator='relu', request='relu fp32', shapes=[[4, 8]], precision='fp32')
CODE = 'import numpy as np\ndef kernel(X):\n    return np.maximum(X, 0)\n'
CHILD = 'import numpy as np\ndef kernel(X):\n    return np.maximum(X, 0.0)\n'


def _seal_profile(run, verification, source_hash=None):
    """Seal one fake profile receipt and return its profile id."""
    ledger = pb.ProfileBudget(run)
    entry = ledger.reserve(timeout_s=60)
    directory = run/f"profile-{entry['id']}"
    directory.mkdir()
    binding = dict(profile_id=entry['id'], verification_round=verification['round'],
                   source_hash=source_hash or verification['source_hash'])
    receipt = dict(schema='operator-profile-v1', **binding,
                   launches=[dict(kernel='k', nvtx='x')])
    path = directory/'receipt.json'
    path.write_text(json.dumps(receipt))
    (directory/'complete.json').write_text(json.dumps(dict(
        schema='operator-profile-complete-v1', evidence_complete=True, binding=binding,
        files_sha256={'receipt.json': hashlib.sha256(path.read_bytes()).hexdigest()})))
    ledger.finish(entry['id'], status='completed', receipt=str(path))
    return entry['id']


def _run_with_verified_prediction(tmp_path):
    """A task with a parent profile and one verified experiment carrying a prediction."""
    run = tmp_path/'task'
    ht.prepare(DECL, run, host_budget=dict(max_verifications=4, wall_clock_s=600))
    parent = ht.verify(run, CODE, backend='fake', stop_after='L2')
    profile_id = _seal_profile(run, parent)
    plan = hw.context(run, phase='optimize', backend='fake',
                      verification_round=parent['round'],
                      hypothesis='The kernel leaves one warp idle',
                      expected_metric_change='Warps per SM rise',
                      metric_prediction=dict(metric='warps_pct', direction='increase'))
    experiment = plan['context']['optimization']['experiment']
    child = ht.verify(run, CHILD, backend='fake', stop_after='L2', experiment_id=experiment['id'])
    return run, parent, child, experiment, profile_id


def test_parent_profile_stays_reachable_after_the_round_moves_on(tmp_path):
    """Gap 3: the parent report is bound to round 1, but the link is opened at round 2."""
    run, parent, child, experiment, profile_id = _run_with_verified_prediction(tmp_path)

    assert parent['round'] == 1 and child['round'] == 2
    # The ordinary evidence path is round-bound: at round 2 the parent report is gone.
    later = hw.context(run, phase='optimize', backend='fake', verification_round=child['round'])
    assert later['context']['optimization']['profile_evidence'] == []
    # The link path finds it anyway, by source hash.
    _, _, contract = hw.prepared_task(run)
    refs = hw._profile_refs_by_source(run, contract, 'fake', parent['source_hash'])
    assert refs[0]['profile_id'] == profile_id


def test_open_link_names_the_capture_and_the_comparison(tmp_path):
    """Gaps 1 and 2: the child capture is offered, and it costs one slot, not two."""
    run, parent, child, experiment, profile_id = _run_with_verified_prediction(tmp_path)

    payload = hw.context(run, phase='optimize', backend='fake', verification_round=child['round'])
    decision = payload['context']['optimization']['decision']
    assert decision['action'] == 'verify_counter_hypothesis'
    link = decision['link']
    assert link['experiment_id'] == experiment['id']
    assert link['parent_profile_id'] == profile_id
    assert link['child_profile_id'] is None
    assert link['captures_needed'] == 1
    capture = decision['steps'][0]
    assert capture['call'] == 'operator_profile'
    assert capture['verification_round'] == child['round']
    compare = decision['steps'][-1]
    assert compare['call'] == 'operator_context' and compare['phase'] == 'profile_compare'
    assert compare['parent_profile_id'] == profile_id
    assert compare['experiment_id'] == experiment['id']


def test_broken_comparison_is_not_a_closed_link(tmp_path):
    run, parent, child, experiment, profile_id = _run_with_verified_prediction(tmp_path)
    _seal_profile(run, child)
    directory = run/'profile-comparisons'
    directory.mkdir()
    (directory/f"{experiment['id']}-1-2.json").write_text('{}')

    payload = hw.context(run, phase='optimize', backend='fake', verification_round=child['round'])
    decision = payload['context']['optimization']['decision']
    assert decision['action'] == 'review'
    assert decision['reason'] == 'comparison_unreadable'


def test_link_reports_untested_when_the_budget_cannot_pay_for_it(tmp_path):
    """Two captures are needed when the parent was never captured: say so, do not pretend."""
    run = tmp_path/'task'
    ht.prepare(DECL, run, host_budget=dict(max_verifications=4, wall_clock_s=600))
    parent = ht.verify(run, CODE, backend='fake', stop_after='L2')
    plan = hw.context(run, phase='optimize', backend='fake', verification_round=parent['round'],
                      hypothesis='The kernel leaves one warp idle',
                      expected_metric_change='Warps per SM rise',
                      metric_prediction=dict(metric='warps_pct', direction='increase'))
    experiment = plan['context']['optimization']['experiment']
    child = ht.verify(run, CHILD, backend='fake', stop_after='L2', experiment_id=experiment['id'])

    payload = hw.context(run, phase='optimize', backend='fake', verification_round=child['round'])
    decision = payload['context']['optimization']['decision']
    assert decision['action'] == 'verify_counter_hypothesis'
    assert decision['link']['captures_needed'] == 2
    assert decision['link']['parent_profile_id'] is None
    assert [step['role'] for step in decision['steps'] if step.get('role')] == ['parent', 'child']


def test_child_failing_l2_does_not_open_a_link(tmp_path):
    """There is no child source to profile when L2 failed: nothing to close, nothing to claim."""
    run = tmp_path/'task'
    ht.prepare(DECL, run, host_budget=dict(max_verifications=4, wall_clock_s=600))
    parent = ht.verify(run, CODE, backend='fake', stop_after='L2')
    _seal_profile(run, parent)
    plan = hw.context(run, phase='optimize', backend='fake', verification_round=parent['round'],
                      hypothesis='The kernel leaves one warp idle',
                      expected_metric_change='Warps per SM rise',
                      metric_prediction=dict(metric='warps_pct', direction='increase'))
    experiment = plan['context']['optimization']['experiment']
    record = run/'experiments'/f"{experiment['id']}.json"
    payload = json.loads(record.read_text())
    payload.update(status='verified', child_verification_round=2,
                   child_source_hash='deadbeef', levels=dict(L1=True, L2=False, L3=False))
    record.write_text(json.dumps(payload))
    (run/'verify-2').mkdir()
    (run/'verify-2'/'complete.json').write_text('{}')

    assert hw._counter_plan(run, hw.prepared_task(run)[2], 'fake',
                                  [payload]) == (None, [])


def test_verify_binds_the_parent_profile_into_the_experiment_record(tmp_path):
    """The parent ref must be in observed_result for the comparison to bind later."""
    run, parent, child, experiment, profile_id = _run_with_verified_prediction(tmp_path)
    record = json.loads((run/'experiments'/f"{experiment['id']}.json").read_text())
    assert [row['profile_id'] for row in record['observed_result']] == [profile_id]
    assert record['levels']['L2'] is True


def test_parent_observation_binding_rejects_a_drifted_registration():
    """A registered parent observation that is not the one being compared is a drift."""
    from operator_agent.app.host_workflow import _bind_parent_observation

    parent = dict(profile_id=1, source_hash='parent-src', receipt_sha256='sha-parent')
    record = dict(parent_source_hash='parent-src',
                  observed_result=[dict(profile_id=1, source_hash='parent-src',
                                        receipt_sha256='sha-parent')])
    _bind_parent_observation(record, parent)
    for drifted in (dict(parent, receipt_sha256='other-sha'), dict(parent, source_hash='other-src')):
        with pytest.raises(ValueError, match='parent observation drift'):
            _bind_parent_observation(record, drifted)


def test_parent_observation_binding_falls_back_to_the_source_hash():
    """A parent captured after the verify was never registered: the source hash binds it."""
    from operator_agent.app.host_workflow import _bind_parent_observation

    parent = dict(profile_id=7, source_hash='parent-src', receipt_sha256='sha-late')
    record = dict(parent_source_hash='parent-src', observed_result=[])
    _bind_parent_observation(record, parent)
    with pytest.raises(ValueError, match='parent observation drift'):
        _bind_parent_observation(dict(parent_source_hash='other-src', observed_result=[]), parent)


def test_a_source_profiled_in_an_earlier_round_is_still_found(tmp_path):
    """Gap 3 again: the report is bound to its own round, not to the current one."""
    run, parent, child, experiment, profile_id = _run_with_verified_prediction(tmp_path)
    # The parent report was captured at round 1; the current round is 2.
    later = hw.context(run, phase='optimize', backend='fake', verification_round=child['round'])
    assert later['context']['optimization']['profile_evidence'] == []
    # With an open prediction, the link outranks any new experiment.
    decision = later['context']['optimization']['decision']
    assert decision['action'] == 'verify_counter_hypothesis'


def test_same_source_reverified_later_is_still_found_across_rounds(tmp_path):
    """The source was profiled in round 1 and re-verified in round 2: the parent is paid for.

    This is what feeds `parent_on_disk`: the report is bound to the round that produced
    it, so round 2 sees no evidence of its own yet the source is not unprofiled.
    """
    run = tmp_path/'task'
    ht.prepare(DECL, run, host_budget=dict(max_verifications=4, wall_clock_s=600))
    first = ht.verify(run, CODE, backend='fake', stop_after='L2')
    profile_id = _seal_profile(run, first)
    second = ht.verify(run, CODE, backend='fake', stop_after='L2')
    assert second['source_hash'] == first['source_hash']

    _, _, contract = hw.prepared_task(run)
    refs = hw._profile_refs_by_source(run, contract, 'fake', first['source_hash'])
    assert [row['profile_id'] for row in refs] == [profile_id]
    assert refs[0]['verification_round'] == first['round']
    payload = hw.context(run, phase='optimize', backend='fake', verification_round=second['round'])
    assert payload['context']['optimization']['profile_evidence'] == []


def _ssh_pair(tmp_path):
    """Three bound verification rounds, with a repeated parent and nonzero case."""
    from operator_agent.decide.bench_cases import case_spec
    from operator_agent.core.run_contract import code_hash

    run = tmp_path/'task'
    ht.prepare(dict(DECL, shapes=[[4, 8], [8, 8]]), run,
               host_budget=dict(max_verifications=5, wall_clock_s=600))
    _, _, contract = hw.prepared_task(run)
    gpu = 'GPU-aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa'
    experiment_id = 'e'*32
    runtime = dict(gpu_uuid=gpu, cuda='13', driver='580', torch='2', triton='3')
    digest = case_spec(contract.cases[1])['digest']
    for number, source in enumerate((CODE, CODE, CHILD), 1):
        directory = run/f'verify-{number}'
        directory.mkdir()
        binding = dict(pinned_target=dict(host='h20', gpu=gpu))
        metrics = dict(selected_gpu=2, measurement_validity='valid', measurement_can_gate=True,
                       median_time_ms=number,
                       timing_receipt=dict(calibration_identity=dict(runtime=runtime)))
        result = dict(schema='operator-tool-evidence-v1', round=number, backend='ssh',
                      binding=binding, source_hash=code_hash(source), levels=dict(L2=True),
                      evidence_complete=True, contract_hash=contract.hash,
                      verdicts=[dict(level='L3', metrics=metrics)])
        (directory/'candidate.py').write_text(source)
        (directory/'report.md').write_text('ok')
        (directory/'result.json').write_text(json.dumps(result))
        hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in directory.iterdir()}
        (directory/'complete.json').write_text(json.dumps(dict(
            schema='operator-tool-evidence-complete-v1', binding=binding,
            evidence_complete=True, files_sha256=hashes)))
    record = dict(id=experiment_id, status='verified', schema=hw.EXPERIMENT_SCHEMA,
                  parent_verification_round=2, child_verification_round=3,
                  parent_source_hash=code_hash(CODE), child_source_hash=code_hash(CHILD),
                  metric_prediction=dict(metric='warps_pct', direction='increase'),
                  l3_comparison=dict(parent_comparable=True))
    (run/'experiments').mkdir()
    (run/'experiments'/f'{experiment_id}.json').write_text(json.dumps(record))

    def capture(number):
        _, verification, _ = hw._verification_materials(run, contract, 'ssh', number)
        pid = _seal_profile(run, verification)
        directory = run/f'profile-{pid}'
        path = directory/'receipt.json'
        receipt = json.loads(path.read_text())
        runner = directory/'result.json'
        runner.write_text(json.dumps(dict(success=True, gpu_uuid=gpu)))
        receipt.update(contract_hash=contract.hash, case=dict(index=1, digest=digest),
                       gpu=dict(index=2, uuid=gpu), range_ok=True, decoy_seen=False,
                       reexport=dict(match=True), totals=dict(dram_read_bytes=10),
                       hashes={'result.json': hashlib.sha256(runner.read_bytes()).hexdigest()},
                       ncu=dict(version='1', metric_group='basic', metrics=['warps'], units='pct',
                                replay='kernel', cache_control='none', clock_control='none',
                                nvtx_range='candidate', environment=dict(host='h20', port=22,
                                                                         uid='1', **runtime)))
        receipt['launches'][0]['warps_pct'] = number
        path.write_text(json.dumps(receipt))
        manifest = directory/'complete.json'
        complete = json.loads(manifest.read_text())
        complete['binding'].update(contract_hash=contract.hash, case_digest=digest)
        complete['files_sha256'].update(receipt['hashes'])
        complete['files_sha256']['receipt.json'] = hashlib.sha256(path.read_bytes()).hexdigest()
        manifest.write_text(json.dumps(complete))
    return run, contract, record, capture


@pytest.mark.parametrize('first,second', [(1, 3), (3, 1)])
def test_cross_round_compare_inherits_group_and_case(tmp_path, first, second):
    from benchmarks.delivery.autonomous_prompt import experiment_summary
    run, contract, record, capture = _ssh_pair(tmp_path)
    capture(first)
    link, _ = hw._counter_plan(run, contract, 'ssh', [record])
    step, = link['capture_steps']
    assert step['metric_group'] == 'basic' and step['case_index'] == 1
    assert step['verification_round'] == (3 if first == 1 else 2)
    capture(second)
    link, _ = hw._counter_plan(run, contract, 'ssh', [record])
    assert link['captures_needed'] == 0
    answer = hw.context(run, phase='profile_compare', backend='ssh', verification_round=3,
                        experiment_id=record['id'], parent_profile_id=link['parent_profile_id'],
                        profile_id=link['child_profile_id'])
    report = answer['context']['comparison']
    assert [v['verification_round'] for v in report['observations']] == [1, 3]
    assert report['l3']['parent_ms'] == 2
    assert hw.comparison_review(run, record) == ('supported', report)
    assert hw._counter_plan(run, contract, 'ssh', [record]) == (None, [(record, report)])
    assert pb.ProfileBudget(run).snapshot()['used'] == 2
    (run/'profile-1/result.json').write_text('{}')
    assert hw.comparison_review(run, record) == ('comparison_unreadable', None)
    for bad in ('{}', '{', '[]', '{"observations":[]}'):
        (run/answer['evidence']).unlink()
        (run/answer['evidence']).write_text(bad)
        summary = experiment_summary(run, dict(round=3, source_hash=record['child_source_hash']))
        assert summary['trials'][0]['counter_check'] == 'comparison_unreadable'
        assert (run/answer['evidence']).read_text() == bad


def test_cross_round_runtime_drift_blocks_reuse(tmp_path):
    run, contract, record, capture = _ssh_pair(tmp_path)
    capture(1)
    _, target, _ = hw._verification_materials(run, contract, 'ssh', 2)
    target['verdicts'][0]['metrics']['timing_receipt']['calibration_identity']['runtime']['driver'] = 'other'
    assert not hw._profile_refs_by_source(run, contract, 'ssh', record['parent_source_hash'], target=target)


@pytest.mark.parametrize('metric', ['gflops', 'median_time_ms'])
def test_prediction_error_lists_supported_counters(tmp_path, metric):
    ht.prepare(DECL, tmp_path/'task')
    with pytest.raises(ht.ToolError) as error:
        hw.context(tmp_path/'task', phase='optimize', hypothesis='test',
                   metric_prediction=dict(metric=metric, direction='increase'))
    assert error.value.code == 'metric_prediction_invalid'
    assert 'warps_pct' in error.value.detail and 'dram_read_bytes' in error.value.detail
    assert metric not in error.value.extra['supported_metrics']


@pytest.mark.parametrize('kind', ['nsys', 'ncu'])
def test_off_arm_rejects_capture_before_reservation(tmp_path, monkeypatch, kind):
    monkeypatch.setenv('OPERATOR_AGENT_EXPERIMENT_NO_PROFILE', '1')
    with pytest.raises(ht.ToolError) as error:
        ht.profile(tmp_path, 1, kind=kind)
    assert error.value.code == 'profile_disabled'
    assert not (tmp_path/'profiles.json').exists()


def test_checked_pair_guides_related_experiment_only(tmp_path, monkeypatch):
    from operator_agent.generate import host_context

    run, contract, record, capture = _ssh_pair(tmp_path)
    capture(1)
    capture(3)
    answer = hw.context(run, phase='profile_compare', backend='ssh', verification_round=3,
                        experiment_id=record['id'], parent_profile_id=1, profile_id=2)
    monkeypatch.setattr(host_context, 'build_host_context',
                        lambda *a, **kw: dict(optimization=dict(status='diagnosed')))
    for number in (2, 3):
        result = hw.context(run, phase='optimize', backend='ssh', verification_round=number)
        decision = result['context']['optimization']['decision']
        assert decision['action'] == 'design_experiment'
        revision = decision['revision']
        assert revision['experiment_id'] == record['id']
        assert revision['metric'] == 'warps_pct'
        assert (revision['before'], revision['after']) == (1, 3)
        assert revision['counter_check'] == 'supported'
        assert revision['l3'] == 'slower'
        assert revision['latency_reduction_pct'] == -50
        assert hw.reply_size(result) <= hw.CONTEXT_REPLY_LIMIT
    path = run/answer['evidence']
    path.unlink()
    path.write_text('{}')
    result = hw.context(run, phase='optimize', backend='ssh', verification_round=3)
    decision = result['context']['optimization']['decision']
    assert decision['reason'] == 'comparison_unreadable'
    assert 'revision' not in decision
