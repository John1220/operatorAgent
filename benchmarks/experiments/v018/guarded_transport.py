"""Additional P5 control, identical refusal rule in both arms."""
import json
import os
from pathlib import Path
import sys

from coverage_gate import refusal
from transport import lines, serve


def admitted(stream):
    for line in lines(stream):
        message = json.loads(line)
        work = Path(os.environ['LAB_COVERAGE'])
        rejected = refusal(work, message)
        if rejected:
            with (work/'refusals.jsonl').open('a') as output:
                output.write(json.dumps(rejected)+'\n')
            print(json.dumps(rejected), flush=True)
        else:
            yield line


if __name__=='__main__':
    serve(admitted(sys.stdin), sys.stdout)
