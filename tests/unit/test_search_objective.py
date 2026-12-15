"""Deterministic production search fixtures -- NOT measured GPU performance."""
import contextlib
import copy
import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from operator_agent import KernelDatabase
from operator_agent.execute.budget import BudgetPlan
from operator_agent.core.contract import freeze_from_task
from operator_agent.core.kernel_db import FailureDatabase
from operator_agent.core import run_contract as rc
from operator_agent.core.schemas import UnifiedSketch, TilingStrategy
from operator_agent.generate.search_objective import SearchObjective, reading, validate_snapshot
from tests.unit.test_workload_evidence import A, B, CODE, backend, inputs, measure, task


def codes(n):
    return [CODE + "# candidate-" + str(i) + "\n" for i in range(n)]




















def test_primary_roofline_ceiling_cannot_stop_workload_search(monkeypatch):
    r,_=measure(t=task(min_speedup=10.)); obj=SearchObjective.for_task(task(min_speedup=10.))
    seen=[]
    def ceiling(m):
        seen.append(m)
        return m is r.metrics['cases'][A]
    monkeypatch.setattr('operator_agent.generate.search_objective.reference_ceiling_reached',ceiling)
    assert not obj.at_reference_ceiling(r.metrics)
    assert len(seen)==2

@pytest.mark.parametrize('mutation',('nan','inf','bool','value','criterion','oracle','top_mask'))
def test_malformed_objective_never_falls_back_to_high_primary(mutation):
    r,_=measure(t=task(min_speedup=10.));m=r.metrics
    if mutation in ('nan','inf','bool','value'):
        m['performance_verdict']['value']={'nan':float('nan'),'inf':float('inf'),'bool':True,'value':99.}[mutation]
    elif mutation=='criterion':m['performance_verdict']['case_weights'][A]=3.
    elif mutation=='oracle':m['cases'][B]['observation']['ruler_broken']=True
    else:m['eligibility']['can_count_progress']=False
    p=reading(m,freeze_from_task(task(min_speedup=10.)))
    assert p['score'] is None and not p['can_select'] and p['reasons']








def test_legacy_search_is_explicitly_unchanged():
    assert SearchObjective.for_task(task(case_weights={},aggregate='',required_cases=(),max_regression={})) is None



@pytest.mark.parametrize('bad',('passed','missing_window','cross_window','same_case_windows'))
def test_workload_attestation_and_window_integrity_are_required(bad):
    r,_=measure(t=task(min_speedup=10.));m=r.metrics
    if bad=='passed':m['performance_verdict']['passed']=True
    elif bad=='missing_window':m['cases'][B].pop('arm_windows')
    elif bad=='cross_window':m['cases'][B]['arm_windows']['baseline']='other'
    else:m['cases'][B]['arm_windows']=m['cases'][A]['arm_windows']
    point=reading(m,freeze_from_task(task(min_speedup=10.)))
    assert point['score'] is None and not point['can_select']








