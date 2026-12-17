"""Recompute the published P4.9 findings without private logs, model calls or GPUs."""
from copy import deepcopy

import pytest

from benchmarks.experiments.v018.p1 import read
from benchmarks.experiments.v019 import p48, p48_audit, p49
from operator_agent.core.run_contract import digest


def test_inherits_the_exact_16_sessions_and_evidence():
    data,original,plan=read(p49.TARGET),read(p48_audit.TARGET),read(p48.TARGET)
    assert data['archive']==digest(original) and data['plan']==original['plan']==digest(plan)
    assert data['floors_mib']==plan['floors']=={'rmsnorm':12288,'attention':8192}
    assert data['policy_version']==plan['policy_version']==3
    assert data['pre_model_reservations']==sum(s['reserved'] for s in original['startup_losses'])==1
    assert data['summary']==p49.summarize(data['tasks'])
    assert data['pairs']==p49.comparisons(data['tasks'],original['pairs'])
    for task,group in original['tasks'].items():
        assert data['tasks'][task].keys()==group['slots'].keys()
        for name,raw in group['slots'].items():
            s=data['tasks'][task][name]
            assert all(s[k]==raw[k] for k in ['arm','D','V','E','G','failure','band_pct'])
            assert s['tokens']==raw['costs']['totalTokens'] and s['calls']==raw['costs']['calls']
            assert s['first_gain']==(raw['first_gain'] or {}).get('n')
            assert s['cut']==raw['recovery']['cut_requests']
            devices={a['id']:a for a in raw['resource']['attempts'] if a['reserved']}
            previous=None
            for r,view in zip(s['rows'],raw['rounds'],strict=True):
                assert r['source']==view['source'] and r.get('ms')==view.get('ms')
                assert r['kind']==p49.classify(view,devices[r['n']],s['band_pct'])
                if previous:
                    assert r['before']==previous
                previous=r['after']
                if r['kind'] in ('no_launch','contaminated','numeric','compile','slower','inside_band'):
                    assert r['before']==r['after']
                if 'next' in r:
                    assert r['next']['best']==previous['best']
            assert previous['best']==raw['best_round']
            if task=='attention':
                assert [p['receipt'] for p in s['profiles']]==[p['receipt'] for p in raw['profiles']]


def test_delivery_is_not_speed():
    data=read(p49.TARGET)
    a,b=(data['summary']['arms'][k] for k in 'AB')
    assert (a['gains'],b['gains'])==(6,6)
    assert (a['gain_V'],b['gain_V'])==(4,6)
    assert (a['cut_V'],b['cut_V'],b['explored_after_cut'])==(0,3,2)
    assert (a['uncut_V'],b['uncut_V'])==(4,3)
    assert (a['E'],b['E'],a['G'],b['G'])==(4,5,1,2)
    assert [p['B_vs_A_ms_pct'] for p in data['pairs']]==[None]*4+[0.040982,0.002915,None,2.952367]


def test_no_future_confirmation_in_gain_trigger():
    s=read(p49.TARGET)['tasks']['attention']['4-2']
    assert s['V'] and not s['E']
    # A suffix-free copy cannot use final success, speed, or the last two startup failures.
    prefix=deepcopy(s['rows'][:2])
    assert p49.first_gain(prefix[:1]) is None
    assert p49.first_gain(prefix)==p49.first_gain(s['rows'])==prefix[-1]
    assert prefix[-1]['after']=={'best':2,'gain':True,'met':False}
    assert prefix[-1]['next']['early'] and prefix[-1]['next']['can_finalize']
    assert prefix[-1]['next']['exploration_left']==2
    assert s['rows'][-1]['source']==prefix[-1]['source']
    assert s['rows'][-1]['ms']>prefix[-1]['ms']


def test_debit_only_after_reservation_and_keep_launch_failure_out_of_timing():
    data=read(p49.TARGET)
    summary=data['summary']
    assert summary['reservations']==57 and summary['verify_requests']==45
    assert summary['refused']==dict(host_refused=1,tool_refused=2,admission_refused=1)
    assert summary['exploration']==dict(promoted=14,slower=9,inside_band=2,compile=1,numeric=1,
                                        contaminated=1,no_launch=3)
    assert summary['slower_over_2_5']==6 and summary['repeat_no_launch']==1
    s=data['tasks']['attention']['4-2']
    assert [a['step'] for a in s['verify_tools']]==[3,5,7,9,13]
    assert [a['exploration_left'] for a in s['verify_tools']]==[3,2,2,1,0]
    assert [a['can_finalize'] for a in s['verify_tools']]==[False,True,True,False,True]
    x,y=s['rows'][2:4]
    assert x['source']==y['source'] and x['device_event']==y['device_event']=='gpu_busy'
    assert 'ms' not in x and 'ms' not in y
    assert (x['next']['feedback'],x['next']['action'])==('tool_failure','check_arguments')
    assert y['next']['action']=='finalize' and y['next']['reason']=='verification_limit'
    contaminated=data['tasks']['rmsnorm']['1-2']['rows'][-1]
    assert contaminated['next']['feedback']=='untrusted' and contaminated['next']['action']=='pause'


def test_plateau_and_counterexample_to_universal_stopping():
    summary=read(p49.TARGET)['summary']
    attention=summary['attention']
    assert attention['measured']==18 and attention['first_gain_configs']==1
    assert attention['first_gain_sources']==5 and sorted(attention['identities'].values())==[1,7]
    assert attention['profiles']==7 and attention['gain_profiles']==3
    assert attention['gain_profile_ranges']['occupancy_limit_blocks_per_sm']==[1,1,1]
    assert attention['first_ms']==[1.083584,1.0936,1.09424]
    assert attention['final_speedups'][-1]<1
    after=summary['after_gain']['attention']
    assert after['gains']==after['can_finalize_next']==8 and after['first_exploration']==6
    assert after['later']==dict(slower=5,inside_band=2,no_launch=3)
    assert after['between_tokens']==4454974
    assert summary['after_gain']['rmsnorm']['later']['promoted']==1


@pytest.mark.parametrize('change,expected',[
    ({'vs_best_pct':-0.1},'inside_band'),({'vs_best_pct':-0.10001},'slower'),
    ({'contaminated':True},'contaminated'),({'cache':True},'unknown'),
    ({'usable':False},'unknown'),({'passed':False,'evidence':'unknown'},'unknown')])
def test_classification_needs_clean_evidence(change,expected):
    r=dict(status='completed',passed=True,usable=True,n=3,validity='valid',purpose='explore',
           promoted=False,vs_best_pct=-60,vs_seed_pct=-55)
    device=dict(stage=None,reserved=True,execution='quiescent',started=True)
    assert p49.classify(dict(r,**change),device,0.1)==expected
    assert p49.classify(r,dict(device,stage='launch',started=False,execution='not_started'),0.1)=='no_launch'
    assert p49.classify(r,dict(device,stage='admission',reserved=False),0.1)=='admission_refused'
