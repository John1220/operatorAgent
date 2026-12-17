"""Offline selection, preload and peak attribution tests."""
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import UUID

import pytest

from benchmarks.experiments.v018.p1 import read
from benchmarks.experiments.v019 import p3_audit, p46_audit, p47, p47_audit as score, p47_devices as devices
from operator_agent.core.run_contract import digest
from operator_agent.execute import shared_gpu as gpu

A=gpu.Card(3,'GPU-'+str(UUID(int=1)))
B=gpu.Card(4,'GPU-'+str(UUID(int=2)))


def test_p47_fixed_controls():
    from benchmarks.experiments.v018.p1 import sha
    config=read(p47.PLAN)
    assert config['parent']==read(p47.p46.AMENDMENT)['updated']
    assert config['controls']['rmsnorm']==read(p47.p46.PLAN)['controls']['rmsnorm']
    assert config['code']=={p.name:sha(p) for p in (
        p47.Path(p47.__file__),p47.Path(devices.__file__),p47.Path(p47.p47_probe.__file__),
        p47.ROOT/'remote_scripts/runner_server.py',p47.ROOT/'remote_scripts/run_kernel.py')}
    assert config['minimum_free_mib']==12288 and config['strategy_version']==3
    assert config['model_calls']==config['tokens']==0 and config['windows']==4
    assert not config['replace_failures']
    assert config['controls']['rmsnorm']['fixture']['shape']==[81920,2048]
    server=(p47.ROOT/'remote_scripts/runner_server.py').read_text()
    mark='_INPUTS = SessionInputs()'
    assert server.count(mark)==1
    compile(server.replace(mark,mark+p47.capture()),'runner_server.py','exec')


def test_sample_all_reasons_and_reset_after_change():
    rows,prev=devices.readings({3:(A,12000,95),4:(B,12288,5)}, {},12288,[])
    assert rows[0]['reasons']==['memory','busy'] and rows[1]['streak']==1
    rows,prev=devices.readings({4:(gpu.Card(4,A.uuid),14000,0)},prev,12288,[])
    assert rows[0]['identity_changed'] and rows[0]['streak']==1
    rows,_=devices.readings({4:(B,15000,0)},prev,12288,[4])
    assert rows[0]['streak']==0 and rows[0]['reasons']==['excluded']


@pytest.mark.parametrize('mode',['ok','lease','no_window','timeout'])
def test_persist_failed_and_successful_windows(tmp_path,monkeypatch,mode):
    clock=[]
    monkeypatch.setattr(gpu,'monotonic',lambda:sum(clock))
    monkeypatch.setattr(devices,'time',SimpleNamespace(sleep=clock.append,time=lambda:1000+sum(clock)))
    good={3:(A,12288,5),4:(B,11828,0)}
    stream=[good]*6
    if mode=='timeout':
        stream[-1]=gpu.Unavailable('gpu_probe_timeout')
    if mode=='no_window':
        stream[-1]={3:(A,12288,6),4:(B,11828,0)}
    monkeypatch.setattr(gpu,'scan',Mock(side_effect=stream))
    monkeypatch.setattr(devices.gpu_lease,'machine_status',lambda key:mode=='lease')
    folder=tmp_path/'rmsnorm'
    result=devices.select(folder,SimpleNamespace(host='fixture'),timeout=30)
    readings=p3_audit.lines(folder/'scans.jsonl')
    assert len(readings)==6 and devices.summarize(readings)['4']['longest']==0
    assert read(folder/'selection.json')==result and result['seconds']==25
    if mode=='ok':
        assert read(folder/'pin.json')['index']==3 and result['index']==3
    else:
        assert result['index'] is None and not (folder/'pin.json').exists()
        if mode=='lease':
            assert readings[-1]['held']==[3]
        if mode=='timeout':
            assert readings[-1]['error']=='gpu_probe_timeout' and readings[-1]['left_s']==5
    published=dict(result)
    if mode=='ok':
        published['selection_samples']=read(folder/'device.json')['samples']
    assert score.check_scans(readings,published,12288)['samples']==6
    readings[2]['rows'][1]['reasons']=[]
    with pytest.raises(ValueError,match='history drift'):
        score.check_scans(readings,published,12288)


def test_memory_report_binds_all_17_inputs_and_rejects_missing_peaks():
    def identity(i):
        return {'X':str(i),'weight':'w'}
    def proof(i):
        return dict(observed={k:dict(value_digest=v) for k,v in identity(i).items()})
    rows=[dict(source='seed',ok=True,allocator='native',inputs=identity(i),free_before=20,
               free_after=8,before_reserved=1,after_reserved=3,peak_allocated=i+2,
               peak_reserved=i+3,process_mib=None) for i in [0]+[n for n in range(1,18) for _ in range(2)]]
    verdict=dict(input_fidelity_readings=[dict(input_fidelity=proof(0))],
        correctness=dict(cases=[dict(case_id=str(i),determinism='passed',metrics=dict(input_fidelity=proof(i)),repeat_metrics=dict(input_fidelity=proof(i))) for i in range(1,18)]))
    result=score.verify_memory(rows,verdict,'seed')
    assert len(result)==35 and result[0]['case']=='primary' and result[-1]['peak_reserved']==20
    for bad in (rows[:-1],rows[::-1],rows[:-1]+[dict(rows[-1],peak_reserved=0)],
                rows[:-1]+[dict(rows[-1],source='other')]):
        with pytest.raises(ValueError):
            score.verify_memory(bad,verdict,'seed')


def test_observer_calls_original_once_and_never_resets_benchmark(monkeypatch,tmp_path):
    import sys
    from benchmarks.experiments.v019 import p47_probe, p47_audit
    cuda=Mock()
    cuda.memory_reserved.return_value=100
    cuda.mem_get_info.return_value=(123,1000)
    cuda.max_memory_reserved.return_value=200
    cuda.max_memory_allocated.return_value=150
    cuda.get_allocator_backend.return_value='native'
    monkeypatch.setitem(sys.modules,'torch',SimpleNamespace(cuda=cuda))
    monkeypatch.setattr(p47_probe,'process_mib',lambda index:42)
    cache=SimpleNamespace(session_id='session',blobs={'x':b'123'},begin=Mock(
        return_value=dict(manifest_hash='y',missing=[dict(bytes=10)])))
    payload=dict(success=True,input_fidelity=dict(observed={'X':dict(value_digest='x')}))
    original=Mock(return_value=payload)
    kernel=SimpleNamespace(_SELECTED_GPU_ID=3,run_action=original)
    p47_probe.install(kernel,cache,tmp_path)
    cache.begin()
    for action in ('verify','benchmark_with_baselines','gpu_info'):
        assert kernel.run_action(dict(action=action,code='pass')) is payload
    assert original.call_count==3 and cuda.reset_peak_memory_stats.call_count==1
    records=p3_audit.lines(tmp_path/'p47.jsonl')
    assert records[2]['peak_reserved']==200 and records[2]['process_mib']==42
    assert 'peak_reserved' not in records[3]
    pre=p47_audit.preload(records,'x',3)
    assert not pre['large_present'] and pre['missing_bytes']==10 and pre['misses']==1


def test_unknown_memory_is_not_zero():
    data=score.memory_summary([dict(calls=[])])
    assert data['complete_checks']==0 and data['peak_reserved'] is None
    assert data['peak_allocated'] is None and data['sampled_process_mib'] is None
    bounds=score.capacity([],data,12288)
    assert bounds['nominal_floor_margin_mib'] is None and bounds['min_admission_mib'] is None


def test_preload_needs_a_matching_first_request_and_no_uploads():
    hit=dict(large_present=True,first_manifest='input',requests=1,missing_bytes=0,misses=0)
    call=dict(preload=hit,memory=[dict(case='primary',peak_allocated=1,peak_reserved=2,
              process_mib=3,free_after=4)],peak_allocated=1,peak_reserved=2)
    for bad in (dict(first_manifest=None),dict(first_manifest='different'),dict(large_present=False),
                dict(misses=1,missing_bytes=2)):
        result=score.memory_summary([dict(preload=dict(hit,**bad),calls=[call])])
        assert result['preload_hits']==1 and result['sessions']==2


def test_recompute_published_windows_and_memory():
    plan=read(p47.PLAN)
    data=read(score.TARGET)
    assert digest(plan)==data['plan'] and data['complete']
    assert data['model_calls']==data['tokens']==0 and not data['lower_threshold_supported']
    floor=plan['minimum_free_mib']
    windows=data['windows']
    assert [w['wave'] for w in windows]==[1,2,3,4]
    assert p46_audit.assess(windows,plan['acceptance'])==data['stability']
    assert score.memory_summary(windows)==data['memory']
    assert score.capacity(windows,data['memory'],floor)==data['capacity']
    stats=data['stability']
    assert stats['passed'] and stats['selection']==stats['comparable']==p46_audit.rate(3,4)
    assert stats['selection_failures']=={'gpu_no_window':1}
    assert stats['started']==stats['usable']==p46_audit.rate(6,6)
    assert stats['contaminated']==p46_audit.rate(0,6) and stats['within_band']==3
    memory=data['memory']
    assert memory['sessions']==memory['preload_hits']==9 and memory['missing_bytes']==0
    assert memory['complete_checks']==6 and memory['requests']==195
    assert memory['measurements']==memory['process_snapshots']==210
    assert memory['peak_reserved']==9606*score.MIB and memory['sampled_process_mib']==9982
    assert memory['by_case']['qwen-81920x2048']['peak_allocated']==memory['peak_allocated']
    assert data['capacity']['below_floor_checks']==0 and data['capacity']['card_samples']==408
    cases=set(plan['controls']['rmsnorm']['fixture']['cases'])
    assert set(data['memory']['by_case'])==cases|{'primary'}
    for w in windows:
        avail=w['availability']
        assert score.check_scans(avail['scans'],w,floor)==avail
        if w['index'] is None:
            assert w['error'] and not w['calls']
            continue
        assert w['preload']['large_present'] and w['preload']['requests']==5
        assert [c['purpose'] for c in w['calls']]==['explore','final']
        for c in w['calls']:
            assert c['l2'] and c['cases']==dict(passed=17)
            assert c['l3_extra_bytes']==dict(candidate=320*score.MIB,baseline=1600*score.MIB)
            assert c['preload']['first_manifest']==w['preload']['first_manifest']
            rows=c['memory']
            assert len(rows)==35 and rows[0]['case']=='primary'
            for repeat in (False,True):
                assert {r['case'] for r in rows[1:] if r['repeat']==repeat}==cases
            for k in ('peak_allocated','peak_reserved'):
                assert c[k]==max(r[k] for r in rows)
            assert all(0<r['peak_allocated']<=r['peak_reserved'] for r in rows)


def test_replay_each_h20_scan_through_production_selector(monkeypatch):
    """Drive the unmodified production selector from the archived observations, without SSH."""
    for w in read(score.TARGET)['windows']:
        scans=w['availability']['scans']
        assert all(not s['held'] and not s.get('error') for s in scans)
        clock=[0.]
        def replay(ssh,timeout):
            e=stream.pop(0)
            assert timeout==pytest.approx(e['timeout_s'],abs=.005)
            clock.append(e['elapsed_s'])
            assert all(not r['identity_changed'] and 'model' not in r['reasons'] for r in e['rows'])
            return {r['index']:(gpu.Card(r['index'],'GPU-'+str(UUID(int=r['index']+1))),
                        r['free_mib'],r['util_pct']) for r in e['rows']}
        stream=scans.copy()
        monkeypatch.setattr(gpu,'scan',replay)
        monkeypatch.setattr(gpu,'monotonic',lambda:sum(clock))
        monkeypatch.setattr(gpu,'time',SimpleNamespace(sleep=clock.append))
        monkeypatch.setattr(gpu.gpu_lease,'machine_status',lambda key:False)
        try:
            card,window=gpu.select_pair(SimpleNamespace(host='fixture'),'rmsnorm')
        except gpu.Unavailable as exc:
            assert w['index'] is None and w['error']==exc.reason
        else:
            assert w['index']==card.index and w['selection_samples']==[list(pair) for pair in window]
        assert not stream
