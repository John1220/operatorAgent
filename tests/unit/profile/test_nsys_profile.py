import sqlite3

import pytest

from operator_agent.execute.profiling.nsys_profile import analyze
from operator_agent.execute.profile_budget import ProfileBudget, ProfileBudgetError


def test_inclusive_nested_ranges_async_overlap_and_process_identity(tmp_path):
    path = tmp_path / 'trace.sqlite'
    with sqlite3.connect(path) as db:
        db.executescript("""
        CREATE TABLE NVTX_EVENTS(start,end,globalTid,text,textId);
        INSERT INTO NVTX_EVENTS VALUES (1,20,16777217,'candidate',NULL),
          (2,7,16777217,'dy_copy',NULL),(25,35,16777217,'dy_copy',NULL),
          (1,20,16777217,'other_candidate',NULL);
        CREATE TABLE StringIds(id,value);
        INSERT INTO StringIds VALUES (0,'cudaLaunchKernel'),(1,'elementwise_kernel'),(2,'cudaDeviceSynchronize');
        CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(start,end,globalTid,correlationId,nameId);
        INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (3,4,16777217,5,0),
          (8,9,16777217,6,0),(10,12,16777217,7,2),(3,4,16777218,8,0);
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start,end,globalPid,correlationId,shortName,streamId);
        INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (30,45,16777216,5,1,1),
          (40,50,16777216,6,1,2),(1,90,33554432,5,1,1),(1,90,16777216,8,1,1);
        CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(start,end,globalPid,correlationId,bytes);
        """)
    candidate, copy, empty = analyze(path)
    assert candidate['gpu_union_ns'] == 20 and candidate['kernel_count'] == 2
    assert candidate['sync_offsets_ns'] == [9]
    assert candidate['memcpy_count'] == 0 and candidate['memset_count'] is None
    assert copy['kernels'] == ['elementwise_kernel'] and copy['gpu_union_ns'] == 15
    assert empty['attribution'] == 'unknown'
    with sqlite3.connect(path) as db:
        db.execute('DROP TABLE StringIds')
    assert analyze(path)[0]['sync_count'] is None


def test_corrupt(tmp_path):
    path = tmp_path / 'trace.sqlite'
    path.write_bytes(b'broken')
    with pytest.raises(sqlite3.DatabaseError):
        analyze(path)


def test_cancelled_trace_retains_only_its_slot(tmp_path):
    ledger = ProfileBudget(tmp_path)
    slot = ledger.reserve(timeout_s=60, kind='nsys')
    ledger.finish(slot['id'], status='cancelled')
    assert ledger.snapshot()['remaining'] == 2
    with pytest.raises(ProfileBudgetError, match='exhausted'):
        ledger.reserve(timeout_s=60, kind='nsys')
    assert not (tmp_path/'gpu-lease.json').exists()
