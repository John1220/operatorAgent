"""No device access. P5 independently requires full coverage and a valid delivery."""
from copy import deepcopy

import pytest

from benchmarks.experiments.v018.p1 import read, sha
from benchmarks.experiments.v019 import p5, p5_audit, p5_continue, p410
from operator_agent.core.run_contract import digest


def test_frozen_p5_budget_and_unchanged_model():
    cfg=read(p5.PLAN)
    assert p5.plan()==cfg
    assert cfg['reliability']==digest(read(p410.TARGET))
    assert cfg['policy']==dict(mode='coverage',count=10) and cfg['policy_version']==3
    assert cfg['budget']==dict(max_verifications=12,max_model_calls=48,wall_clock_s=5400,
                               max_output_tokens_per_call=16000,total_output_token_reservations=768000)
    assert cfg['tasks']==['continuous','interrupt'] and cfg['physical_call_limit']==50
    assert (cfg['provider'],cfg['model'],cfg['effort'],cfg['thinking_budget'])==(
        'minimax-m-plan','DeepSeek-Flash','low',2048)
    assert cfg['checkpoint']==5 and cfg['task']['shape']==[4096]*3 and len(cfg['task']['cases'])==15
    assert 'CHECKPOINT' not in p5.COMMON and '第 5 个' not in p5.COMMON


def test_continue_only_before_seed_credit():
    change=read(p5_continue.TARGET)
    assert change['parent']==digest(read(p5.PLAN))
    assert change['launcher']==sha(p5.Path(p5_continue.__file__))
    assert change['before_reservation'] and change['task']=='interrupt' and change['error']=='gpu_probe_timeout'


@pytest.mark.parametrize('name',['continuous','interrupt'])
def test_coverage_is_not_a_speed_claim(name):
    group=dict(distinct=10,V=True,G=False,E=False,reservations=12,restart_verified=name=='interrupt',
               sessions=[{}] if name=='continuous' else [{},{}])
    assert p5_audit.evaluate(name,group)
    for changes in (dict(distinct=9),dict(reservations=11),dict(V=False),dict(sessions=[])):
        assert not p5_audit.evaluate(name,dict(group,**changes))
    if name=='interrupt':
        assert not p5_audit.evaluate(name,dict(group,restart_verified=False))


def test_checkpoint_rejects_reset_or_reused_lease(tmp_path,monkeypatch):
    first,second,run=(tmp_path/n for n in ('first','second','run'))
    for p in (first,second,run):
        p.mkdir()
        (p/'journal.jsonl').write_bytes(b'prefix')
    state=dict(task_id='t',policy_hash='p',started_epoch=100,started_monotonic=20,records=list(range(6)),
               terminal=False)
    old=dict(records=[dict(session_id='first',lease_id='one',owner_pid=1000)])
    new=dict(records=old['records']+[dict(session_id='next',lease_id='two',owner_pid=2000)])
    model=dict(receipt_verified=True,calls=dict(reserved=1,remaining=47),tokens=dict(output_reserved=16000))
    resume=dict(reserved=6,remaining_exploration=5,remaining_final=1,model_budget=model,
                search=dict(distinct=5,gap=5,best=2))
    files={first/p5.hb.MODEL_STATE:old,run/p5.hb.MODEL_STATE:new,
           first/'checkpoint.json':dict(best=2),second/'resume.json':dict(host_task=resume)}
    now=deepcopy(state)
    monkeypatch.setattr(p5_audit,'task_state',lambda p: state if p==first else now)
    monkeypatch.setattr(p5_audit,'read',files.__getitem__)
    assert p5_audit.verify_restart(run,first,second)
    for target,k,invalid in ((now,'started_epoch',101),(new['records'][1],'session_id','first'),
                             (model['calls'],'reserved',0),(resume,'remaining_exploration',10),
                             (resume['search'],'best',1),(resume['search'],'distinct',0)):
        current=target[k]
        target[k]=invalid
        with pytest.raises(ValueError):
            p5_audit.verify_restart(run,first,second)
        target[k]=current
