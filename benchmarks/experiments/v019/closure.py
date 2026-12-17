"""P6. Summarize recorded gates without merging trial populations or reading private logs."""
import argparse
import json

from benchmarks.experiments.v018.p1 import read, require
from operator_agent.core.run_contract import digest
from . import p3, p4, p5_audit

TARGET=p4.DOCS/'closure.json'


def review():
    reports={name:read(p4.DOCS/f'{name}.json') for name in (
        'p0','p1','p3','p4','p41','p42','p43','p44','p45','p46','p47','p48','p49','p410','p5')}
    require(reports['p410']['p49']==digest(reports['p49'])
            and reports['p49']['archive']==digest(reports['p48']),'Incorrect replay chain')
    trials={}
    for name in ('p3','p4','p42','p44','p48'):
        groups=reports[name]['groups']
        trials[name]={k:{f:groups[k][f] for f in ('D','V','E','G')} for k in ('A','B')}
    gates=reports['p4']['verdict']
    endurance=reports['p5']
    long_trials={}
    for name in ('continuous','interrupt'):
        group=endurance['tasks'][name]
        valid=[r for r in group['rounds'] if r['purpose']=='explore' and r['n']>1
               and r.get('passed') and r.get('usable') and not r.get('cache')
               and r.get('contaminated') is False and r.get('validity')=='valid'
               and r.get('reason')!='compiled_duplicate']
        require(len({digest(r['config']) for r in valid})>=group['distinct']
                and group['reservations']==len(group['rounds'])<=12
                and group['costs']['calls']==sum(s['calls'] for s in group['sessions'])<=50
                and group['costs']['totalTokens']==sum(s['tokens'] for s in group['sessions'])
                and group['costs']['bound']<=48,'P5 count drift')
        if group['V']:
            final=group['rounds'][-1]
            best=next(r for r in group['rounds'] if r.get('verification_round')==group['best_round'])
            require(final['purpose']=='final' and final['source']==best['source']
                    and not final['cache'] and final['cases']=={'passed':15}
                    and final['remote_execution']=='quiescent','Independent final drift')
        long_trials[name]=dict(passed=p5_audit.evaluate(name,group),distinct=group['distinct'],
                               restart_verified=group['restart_verified'],
                               **{k:group[k] for k in ('D','V','E','G','delta_pct')})
    require(endurance['passed']==all(s['passed'] for s in long_trials.values()),'P5 verdict drift')
    return dict(schema='operator-search-p6-v1',reports={k:digest(v) for k,v in reports.items()},
                comparisons=trials,p4={k:gates[k] for k in ('hard_checks','delivery','search','cost','passed')},
                coverage=long_trials, p5_passed=endurance['passed'],default_search=False,
                expand=gates['passed'] and gates['formal_expansion'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write',action='store_true')
    args=parser.parse_args()
    data=review()
    if args.write:
        p3.save(TARGET,data)
    require(read(TARGET)==data,'Closure changed')
    print(json.dumps({k:data[k] for k in ('p4','coverage','p5_passed','default_search','expand')},indent=2))
