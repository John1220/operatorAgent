"""One text-only DSH call. No model access to the host tool lifecycle."""
import os
from pathlib import Path
import re
import subprocess
import sys

import yaml

from benchmarks.delivery.dsh_kernelbench import ProfileLoader, harness


class EmptyResponse(ValueError):
    """A completed, metered turn without an answer."""


class OutputLimit(RuntimeError):
    """DSH ended before returning a complete candidate."""


def settings(args):
    profile = yaml.load(args.profile.read_text(), Loader=ProfileLoader)
    provider = next(row['config']['providers'][args.provider] for row in profile
                    if row.get('id') == 'llm-pi-ai')
    spec = next(m for m in provider['models'] if m['id'] == args.model)
    if (spec.get('reasoningEfforts') or {}).get(args.reasoning_effort) != args.reasoning_effort:
        raise ValueError('Selected model does not declare the requested reasoning effort')
    if provider['api'] == 'openai-completions':
        provider = {**provider, 'compat': {**(provider.get('compat') or {}), 'supportsReasoningEffort': True}}
    return {**provider,
            'models': [{**spec, 'reasoning': True, 'maxTokens': args.max_output}]}


def generate(args, conf, work, prompt, remaining, ledger):
    work.mkdir(mode=0o700)
    python = Path(sys.executable)
    patch = harness.dsh_patch(python, work, base_url=conf['baseURL'], model=args.model)
    patch = [item for item in patch if 'insert' not in item]
    for item in patch:
        if item['id'] == 'llm-pi-ai':
            item['config'] = dict(providers={args.provider: conf})
        if item['id'] == 'agent-default-model':
            item['config'] = dict(provider=args.provider, model=args.model,
                                  reasoningEffort=args.reasoning_effort)
    patch.extend(dict(id=t, disabled=True) for t in ('tool-fs', 'tool-bash'))
    patch.append(dict(id='credentials', disabled=False,
                      config=dict(path=str(Path.home()/'.dsh/.credentials.yaml'), watch=False)))
    env = harness.environment(work, python)
    env.update(HOME=str(Path.home()), DSH_HOME=str(work/'profiles'),
               KB_MODEL=args.model, KB_EFFORT=args.reasoning_effort,
               KB_TEXT_ONLY='1' if getattr(args, 'text_only', False) else '0',
               KB_OUTPUT=str(args.max_output), KB_REMAINING=str(remaining))
    config = work/'patch.json'
    (work/'prompt.txt').write_text(prompt)
    events = work/'events'
    try:
        harness.dump(config, patch)
        with events.open('w') as out, (work/'stderr').open('w') as err:
            proc = subprocess.run(['node', '--require', str(Path(__file__).with_name('gate.cjs').resolve()),
                            '--import', 'data:text/javascript,console.debug%3D%20console.error%3B',
                            str(harness.DSH_ENTRY), '--profile', 'headless', '--patch', str(config),
                            '--json', prompt], cwd=work, env=env, stdout=out, stderr=err,
                           timeout=300, check=False)
    finally:
        config.unlink(missing_ok=True)
        try:
            rows = harness.session_events(events) if events.exists() else []
        except (ValueError, OSError):
            rows = []
        ledger.settle(work, rows)
    if any(e.get('phase') == 'turn_end' and e.get('reason', {}).get('kind') == 'max-tokens'
           for e in rows):
        raise OutputLimit('Model exhausted output budget before completing the turn')
    if proc.returncode:
        raise RuntimeError(f'DSH exited with status {proc.returncode}; see stderr')
    if not any(e.get('phase') == 'turn_end' and e.get('reason', {}).get('kind') == 'completed'
               for e in rows):
        raise ValueError('DSH did not complete')
    text = ''.join(e['text'] for e in rows if e.get('type') == 'text').strip()
    match = re.fullmatch(r'```(?:python|py)?\s*\n(.*)\n```', text, re.S)
    if not text:
        raise EmptyResponse('Empty response')
    return (match[1] if match else text) + '\n'
