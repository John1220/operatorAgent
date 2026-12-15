"""Check an installed wheel/plugin pair against the same frozen H14 tasks."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from operator_agent.app.hitl_tools import ToolError
from operator_agent.app.host_workflow import prepared_task, resume
from operator_agent.app.mcp_server import build_manifest


def check(plugin, previous, swiglu, protocol):
    manifest = build_manifest()
    actual = json.loads(subprocess.check_output([
        'node', '--input-type=module', '-e',
        'import {EXPECTED_TOOL_VERSION} from "./index.mjs";'
        'import {MANIFEST} from "./manifest.mjs";'
        'if (EXPECTED_TOOL_VERSION !== MANIFEST.tool_version) process.exit(1);'
        'console.log(JSON.stringify(MANIFEST))'], cwd=plugin, timeout=30))
    if manifest != actual or manifest['tool_version'] != protocol:
        raise ValueError('Mismatched Python and plugin protocols')
    files = [previous/'verify-1'/name for name in ('result.json', 'complete.json')]
    files.extend(swiglu/name for name in ('contract.json', 'declaration.json'))

    def hashes():
        return [hashlib.sha256(path.read_bytes()).hexdigest() for path in files]

    before = hashes()
    state = resume(previous, backend='mock')
    if state['latest_completed_verification'] != 1 or state['host_task']['reserved'] != 1:
        raise ValueError('Previous verification not recovered')
    try:
        contract = prepared_task(swiglu)[2].hash
    except ToolError as error:
        if protocol != 31 or error.code != 'unsupported_operator':
            raise
        contract = error.code
    else:
        if protocol != 32:
            raise ValueError('Unexpected SwiGLU support')
    if before != hashes():
        raise ValueError('Modified frozen task artifacts')
    return dict(protocol=protocol, tools_hash=manifest['tools_hash'], previous=state['contract_hash'],
                swiglu=contract, files=before)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('plugin', 'previous', 'swiglu'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--protocol', type=int, choices=(31, 32), required=True)
    print(json.dumps(check(**vars(parser.parse_args()))))
