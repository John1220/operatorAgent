"""Summarize DSH usage without exporting prompts, reasoning or tool payloads."""
from collections import Counter
import json
from pathlib import Path
import sys


def analyze(path):
    steps = []
    calls = {}
    end = None
    for line in path.read_text().splitlines():
        event = json.loads(line)
        if event.get('type') == 'tool_call':
            calls[event['callId']] = event['tool'].split('__')[-1]
        if event.get('type') == 'tool_result':
            steps[-1].setdefault('receipts', []).append(calls[event['callId']])
        if event.get('phase') == 'step_start':
            steps.append(dict(step=event['step']))
        if event.get('phase') == 'step_end' and event.get('usage'):
            u = event['usage']
            if u['totalTokens'] != u['inputTokens'] + u['outputTokens'] + u.get('cacheReadTokens', 0):
                raise ValueError('Unexpected usage accounting')
            steps[-1].update(usage=u, input_with_cache=u['totalTokens']-u['outputTokens'])
        if event.get('phase') == 'turn_end':
            end = event['reason']['kind']
    if not end or not steps:
        raise ValueError('Incomplete turn')
    totals = Counter()
    for step in steps:
        totals.update(step.get('usage', {}))
    return dict(turn=end, steps=steps, totals=totals)


if __name__ == '__main__':
    print(json.dumps({name: analyze(Path(sys.argv[1])/name/'events')
                      for name in sys.argv[2:]}, indent=2))
