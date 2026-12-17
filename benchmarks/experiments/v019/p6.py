"""Re-audit local historical evidence with the original file layout. No model or GPU access."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from benchmarks.experiments.v018.p1 import ROOT, read, require
from operator_agent.core.run_contract import digest
from . import (p1_audit, p3_audit, p4, p4_audit, p41, p42_audit, p43, p44_audit, p45, p46,
               p46_audit, p47_audit, p410)


def historical(root):
    # Those launchers computed protocol hashes against the checkout before the P4.10 move.
    # Reuse only source bytes, not the launchers or executable code in the private archive.
    runtime=root/'p48-01/pack/runtime/2'
    with p410.frozen_runtime(root/'p48-01'), TemporaryDirectory() as tmp:
        files=Path(tmp)
        for name in ('operator_agent','integrations','remote_scripts'):
            (files/name).symlink_to(runtime/name,target_is_directory=True)
        (files/'benchmarks').symlink_to(ROOT/'benchmarks',target_is_directory=True)
        with patch.object(p46,'ROOT',files):
            for result,folder,func in (
                ('p1','p1-01',p1_audit.audit),('p3','p3-01',p3_audit.audit),
                ('p4','p4-01',p4_audit.audit),('p41','p4-01',p41.replay),
                ('p42','p42-01',p42_audit.audit),('p43','p42-01',p43.replay),
                ('p44','p44-01',p44_audit.audit),('p45','p44-01',p45.replay),
                ('p46','p46-02',p46_audit.audit),('p47','p47-01',p47_audit.audit),
                ('p410','p48-01',p410.replay)):
                report=func(root/folder)
                require(read(p4.DOCS/(result+'.json'))==report,result+' changed')
                print(result,digest(report),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    historical(parser.parse_args().root.resolve())
