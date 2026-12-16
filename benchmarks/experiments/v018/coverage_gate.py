"""P5 experimental MCP admission check. Reject early delivery, never submit code."""
from hashlib import sha256
import json
from pathlib import Path


def pending(work):
    rows = (json.loads(line) for line in (work/'run/journal.jsonl').read_text().splitlines())
    states = [row['budget']['host_task'] for row in rows if 'host_task' in row.get('budget',{})]
    measured = {r['source_hash'] for r in states[-1]['records']
                if r.get('performance') and r['status']=='completed' and r.get('full_l2_passed')}
    expected = json.loads((work/'manifest.json').read_text())
    return [(name, key) for name,key in expected.items() if key not in measured]


def refusal(work, message):
    params = message.get('params') or {}
    if message.get('method')!='tools/call' or params.get('name')!='operator_verify':
        return None
    args = params.get('arguments',{})
    left = pending(work)
    if not left:
        return None
    name, key = left[0]
    if (args.get('verification_purpose')=='explore' and args.get('code_file')==str(work/name)
            and sha256((work/name).read_bytes()).hexdigest()==key):
        return None
    return dict(jsonrpc='2.0', id=message['id'], result=dict(isError=True,content=[dict(type='text',
                text='Coverage incomplete. Next explore code_file='+str(work/name)+
                     '. Outstanding: '+','.join(n for n,_ in left)+'. Do not finalize yet.')]))
