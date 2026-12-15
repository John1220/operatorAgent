"""Hardware observations are aligned independently of the L3 speed verdict."""
from copy import deepcopy

import pytest

from operator_agent.decide.profile_comparison import compare_profiles, independent_outcome
from operator_agent.execute.profiling import ncu_profile as ncu
from operator_agent.generate.optimize_diagnoser import hardware_diagnosis


def capture():
    return dict(
        contract_hash='c', case=dict(index=0, digest='frozen'), gpu=dict(index=2, uuid='gpu-a'),
        range_ok=True, decoy_seen=False, reexport=dict(match=True),
        ncu=dict(version='2025', metric_group='extended', metrics=list(ncu.METRIC_GROUPS['extended']),
                 units='bytes-ns-sectors-pct-v1', replay='kernel', cache_control='none',
                 clock_control='none', nvtx_range='candidate',
                 environment=dict(host='a', port=22, uid='0', cuda='13', driver='580',
                                  torch='2.14', triton='3.8')),
        totals=dict(dram_read_bytes=100, dram_write_bytes=0),
        launches=[dict(kernel='matmul', warps_pct=12.19, sm_count=78, grid_blocks=1024,
                       resource_limits_blocks_per_sm=dict(registers=2, shared_memory=2,
                                                         warps=16, blocks=32, barriers=32))])


@pytest.mark.parametrize('path', ['case.digest', 'case.index', 'gpu.uuid', 'contract_hash',
                                  'ncu.environment.host', 'ncu.environment.uid', 'ncu.version',
                                  'ncu.environment.driver', 'ncu.environment.cuda', 'ncu.environment.triton',
                                  'ncu.environment.torch', 'ncu.units', 'ncu.cache_control',
                                  'ncu.replay', 'ncu.clock_control', 'ncu.nvtx_range', 'ncu.metrics',
                                  'ncu.metric_group', 'range_ok', 'reexport.match'])
def test_identity_mismatch_or_missing_refuses_delta(path):
    a, b = capture(), capture()
    node = b
    parts = path.split('.')
    for key in parts[:-1]:
        node = node[key]
    node[parts[-1]] = 'other'
    assert not compare_profiles(a, b)['comparable']
    del node[parts[-1]]
    assert compare_profiles(b, deepcopy(b))['delta'] is None


def test_counter_direction_and_latency_separate():
    a, b = capture(), capture()
    b['launches'][0]['warps_pct'] = 24.6
    b['totals']['dram_write_bytes'] = 7
    prediction = dict(metric='warps_pct', direction='increase')
    result = compare_profiles(a, b, prediction)
    assert result['hypothesis'] == 'supported'
    assert result['delta']['warps_pct']['change'] == 12.41
    assert result['delta']['dram_write_bytes']['relative_pct'] is None
    assert result['delta']['dram_write_bytes']['change'] == 7
    assert compare_profiles(b, a, prediction)['hypothesis'] == 'contradicted'
    timing = dict(median_time_ms=1, measurement_can_gate=True, measurement_validity='valid')
    slower = independent_outcome(dict(parent_comparable=True), timing, dict(timing, median_time_ms=2))
    assert slower['latency_reduction_pct'] == -100
    assert independent_outcome({}, timing, timing)['outcome'] == 'inconclusive'
    assert independent_outcome(dict(parent_comparable=True), timing,
                               dict(timing, measurement_validity='degraded'))['outcome'] == 'inconclusive'


def test_ambiguous_alignment_and_invalid_metrics():
    a, b = capture(), capture()
    prediction = dict(metric='warps_pct', direction='increase')
    b['launches'][0]['warps_pct'] = 100.19
    assert 'warps_pct' not in compare_profiles(a, b, prediction)['delta']
    b['launches'] *= 2
    result = compare_profiles(a, b, prediction)
    assert result['hypothesis'] == 'insufficient_evidence'
    assert result['scope'] == 'range_totals_only'
    assert set(result['delta']) == {'dram_read_bytes', 'dram_write_bytes'}


def test_small_grid_and_joint_resource_limits():
    row = capture()['launches'][0]
    diagnosis = hardware_diagnosis([row])
    assert set(diagnosis['limiting_resources']) == {'registers', 'shared_memory'}
    assert diagnosis['experiments'][0]['reason'] == 'resident_block_limit'
    row['grid_blocks'] = 64
    assert hardware_diagnosis([row])['experiments'][0]['reason'] == 'grid_smaller_than_device'


def test_extension_quality_and_reexport():
    csv = ('ID,Kernel Name,gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,'
           'lts__t_sectors_op_read.sum,lts__t_sectors_op_write.sum,lts__t_sector_hit_rate.pct,'
           + ','.join(ncu.EXTRA_METRICS.values()) + '\n'
           ',,ns,byte,byte,sector,sector,%,%,%,%,sector,sector\n'
           '0,matmul,15,0,300,1,2,100.19,55,NaN,n/a,0,23\n')
    rows = ncu.parse_raw_csv(csv, metric_group='extended')
    r = rows[0]
    assert r['local_load_sectors'] == r['dram_read_bytes'] == 0
    assert r['dram_throughput_pct'] is r['tensor_active_pct'] is r['l2_hit_pct'] is None
    issue = r['invalid_metrics']['lts__t_sector_hit_rate.pct']
    assert issue == dict(raw='100.19', unit='%', reason='out_of_range')
    assert not ncu.compare(rows, [dict(r, sm_throughput_pct=53)])['match']
    assert not ncu.summarize([dict(r, nvtx='other_candidate')])['range_ok']


def test_bound_pair_reread_checks_ids_and_source(tmp_path, monkeypatch):
    import json
    from operator_agent.app import hitl_tools as ht, host_workflow as hw

    experiment_id = 'a'*32
    parent, child = capture(), capture()
    for num, receipt in enumerate((parent, child), 1):
        receipt.update(profile_id=num, verification_round=num, source_hash=str(num),
                       receipt_sha256='receipt'+str(num))
    directory = tmp_path/'experiments'
    directory.mkdir()
    record = dict(id=experiment_id, schema=hw.EXPERIMENT_SCHEMA, status='verified',
                  parent_verification_round=1, child_verification_round=2,
                  parent_source_hash='1', child_source_hash='2',
                  observed_result=[dict(profile_id=1, receipt_sha256='receipt1', source_hash='1')],
                  l3_comparison=dict(parent_comparable=True))
    (directory/(experiment_id+'.json')).write_text(json.dumps(record))

    def verification(run, contract, backend, number):
        metrics = dict(measurement_validity='valid', measurement_can_gate=True,
                       median_time_ms=1 / number)
        return None, dict(round=number, source_hash=str(number),
                          verdicts=[dict(level='L3', metrics=metrics)]), None

    def evidence(run, contract, verified, pid):
        rows = [r for r in (parent, child) if r['profile_id'] == pid
                and r['verification_round'] == verified['round']]
        return rows, []

    monkeypatch.setattr(hw, '_verification_materials', verification)
    monkeypatch.setattr(hw, '_profile_evidence', evidence)
    monkeypatch.setattr(hw, 'prepared_task', lambda path: (path, None, None))
    args = dict(run_dir=tmp_path, backend='ssh', phase='profile_compare',
                experiment_id=experiment_id, parent_profile_id=1, profile_id=2, verification_round=2)
    first = hw.context(**args)
    assert first['context']['comparison']['l3']['latency_reduction_pct'] == 50
    assert hw.context(**args) == first
    for overrides in (dict(parent_profile_id=2), dict(verification_round=1),
                      dict(experiment_id='../other'), dict(metric_prediction={})):
        with pytest.raises(ht.ToolError):
            hw.context(**{**args, **overrides})
    parent['receipt_sha256'] = 'replaced'
    with pytest.raises(ht.ToolError, match='profile_pair_refused'):
        hw.context(**args)


def test_accounting_for_zero_and_missing_totals():
    row = dict(kernel='k', nvtx='candidate', dram_read_bytes=None, dram_write_bytes=0,
               duration_ns=100)
    summary = ncu.summarize([row], logical_bytes=50)
    assert summary['totals']['dram_read_bytes'] is None
    assert summary['totals']['dram_write_bytes'] == 0


def test_capability_bound_to_observed_identity():
    row = capture()
    first = ncu.capture_capability(row)
    assert first['status'] == 'observed'
    row['ncu']['environment']['driver'] = 'new'
    assert first['scope_hash'] != ncu.capture_capability(row)['scope_hash']
    row['launches'][0]['invalid_metrics'] = {'unknown': {}}
    assert ncu.capture_capability(row)['status'] == 'partial'
    del row['ncu']['environment']['uid']
    assert ncu.capture_capability(row)['status'] == 'unconfirmed'
