"""Offline injection only: no SSH, model request, GPU or allocation acceptance."""
import json
import subprocess
from unittest.mock import Mock

import pytest

from benchmarks import _preparation as p
from benchmarks.drivers import workload_codegen_h20 as d
from operator_agent.execute.remote_executor import SSHExecutor
from operator_agent.execute import llm_client as lc
from operator_agent.core.run_contract import atomic_json, code_hash
from tests.unit.test_workload_codegen_driver import prepared_execution

SECRET = 'NEVER_PERSIST_REMOTE_TEXT'




def receipt_text(b):
    return '\n'.join(f.read_text() for f in b.preparation.directory.iterdir())












@pytest.mark.parametrize('what',['extra','missing','changed','symlink','oversize'])
def test_receipt_readback_rejects_drift_without_backfill(tmp_path,what):
    journal=p.PreparationJournal(tmp_path/'prep',2)
    journal.step('runtime_probe',lambda: {},lambda: dict(command=1,rpc=0))
    path=journal.directory/'01-runtime_probe-finish.json'
    if what=='extra': (journal.directory/'extra.json').write_text('{}')
    elif what=='missing': path.unlink()
    elif what=='symlink': path.unlink();path.symlink_to(tmp_path/'missing')
    else:
        path.chmod(0o600); path.write_text('{}' if what=='changed' else 'x'*4097)
    before={f.name:f.read_bytes() for f in journal.directory.iterdir() if not f.is_symlink()}
    with pytest.raises(ValueError): journal.snapshot()
    assert before=={f.name:f.read_bytes() for f in journal.directory.iterdir() if not f.is_symlink()}


def test_start_receipt_failure_prevents_dispatch_and_lost_finish_is_not_success(tmp_path,monkeypatch):
    j=p.PreparationJournal(tmp_path/'prep',2); work=Mock()
    write=j._write
    monkeypatch.setattr(j,'_write',lambda *a:(_ for _ in ()).throw(OSError(SECRET)))
    with pytest.raises(OSError): j.step('runtime_probe',work,lambda:dict(command=0,rpc=0))
    work.assert_not_called()
    with pytest.raises(ValueError): j.step('runtime_probe',work,lambda:dict(command=0,rpc=0))
    work.assert_not_called()
    j=p.PreparationJournal(tmp_path/'finish-lost',2); write=j._write
    monkeypatch.setattr(j,'_write',lambda name,obj:write(name,obj) if '-start' in name else (_ for _ in ()).throw(OSError()))
    with pytest.raises(OSError): j.step('runtime_probe',work,lambda:dict(command=0,rpc=0))
    assert work.call_count==1 and not j.snapshot()['completed']
    with pytest.raises(ValueError): j.step('runtime_probe',work,lambda:dict(command=0,rpc=0))
    assert work.call_count==1


def test_concurrent_stage_cannot_dispatch_while_start_receipt_is_pending(tmp_path,monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor
    j=p.PreparationJournal(tmp_path/'prep',2); entered=threading.Event(); release=threading.Event()
    write=j._write; work=Mock()
    def delayed(name, value):
        if name.endswith('-start.json'):
            entered.set(); assert release.wait(5)
        write(name,value)
    monkeypatch.setattr(j,'_write',delayed)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future=pool.submit(j.step,'runtime_probe',work,lambda:dict(command=0,rpc=0))
        try:
            assert entered.wait(5)
            with pytest.raises(ValueError): j.step('runtime_probe',work,lambda:dict(command=0,rpc=0))
            work.assert_not_called()
        finally: release.set()
        future.result()
    assert work.call_count==1


@pytest.mark.parametrize('rc',[True,-1,256,SECRET,None])
def test_exception_return_code_and_text_cannot_inject_diagnostics(rc):
    exc=type(SECRET,(RuntimeError,),{})(SECRET); exc.ssh_rc=rc
    value=p.failure('gpu_query',exc)
    assert value==dict(reason='stage_failed',ssh_returncode=None) and SECRET not in json.dumps(value)








@pytest.mark.parametrize('error',[TimeoutError(SECRET),subprocess.TimeoutExpired(SECRET,1),KeyboardInterrupt(SECRET)])
def test_timeout_interrupt_have_fixed_reasons_and_consume_stage(tmp_path,error):
    j=p.PreparationJournal(tmp_path/'prep',2)
    def failed(): raise error
    with pytest.raises(type(error)): j.step('runtime_probe',failed,lambda:dict(command=1,rpc=0))
    proof=j.snapshot()
    assert proof['events'][0]['reason']==('interrupted' if isinstance(error,KeyboardInterrupt) else 'timeout')
    assert SECRET not in json.dumps(proof)
    with pytest.raises(ValueError): j.step('runtime_probe',failed,lambda:dict(command=1,rpc=0))


@pytest.mark.parametrize('counts',[{'rpc':0,'command':True},{'rpc':0,'command':513},
    {'rpc':-1,'command':0},{'rpc':0,'command':0,'extra':1}])
def test_invalid_counters_refused_before_operation(tmp_path,counts):
    j=p.PreparationJournal(tmp_path/'prep',2); work=Mock()
    with pytest.raises(ValueError): j.step('runtime_probe',work,lambda:counts)
    work.assert_not_called()
    assert list(j.directory.iterdir())==[j.directory/'policy.json']


def test_fresh_directory_and_receipt_byte_cap_do_not_expand_or_overwrite(tmp_path):
    j=p.PreparationJournal(tmp_path/'prep',2); before=(j.directory/'policy.json').read_bytes()
    with pytest.raises(FileExistsError): p.PreparationJournal(j.directory,2)
    assert (j.directory/'policy.json').read_bytes()==before
    with pytest.raises(ValueError): j._write('large.json',dict(value='x'*4097))
    assert not (j.directory/'large.json').exists()
    linked=tmp_path/'link';linked.symlink_to(j.directory,target_is_directory=True)
    with pytest.raises(ValueError): p.PreparationJournal(linked/'nested',2)
    assert not (j.directory/'nested').exists()




