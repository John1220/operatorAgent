"""Start an isolated DSH session using the Operator Agent headless harness."""
import argparse
import os
import subprocess
import sys
from pathlib import Path

import yaml

from benchmarks.delivery.dsh_kernelbench import ProfileLoader, harness


def run(work, profile, *, python=None, prompt=None, client_args=None, plugin_env=None):
    work = work.resolve()
    root = work/'session'
    root.mkdir(parents=True)
    python = python or Path(sys.executable)
    model, provider = 'GLM-5.3-Flash', 'chaosuan'
    config = yaml.load(profile.read_text(), Loader=ProfileLoader)
    settings = next(i['config']['providers'][provider] for i in config if i.get('id') == 'llm-pi-ai')
    spec = next(m for m in settings['models'] if m['id'] == model)
    settings = {**settings, 'models': [{**spec, 'maxTokens': 16384, 'reasoning': True}],
                'compat': {**settings.get('compat', {}), 'supportsReasoningEffort': True,
                           'thinkingFormat': 'zai'}}
    env = harness.environment(root, python)
    env.update(HOME=str(Path.home()), DSH_HOME=str(root/'profiles'))
    patch = harness.dsh_patch(python, Path('integrations/dsh-operator').resolve(),
                              model=model, base_url=settings['baseURL'])
    for item in patch:
        if item.get('id') == 'llm-pi-ai':
            item['config'] = {'providers': {provider: settings}}
        if item.get('id') == 'agent-default-model':
            item['config'] = dict(provider=provider, model=model, reasoningEffort='off')
        if 'insert' in item:
            client, = [c for c in item['insert'] if c['id'] == 'mcp-operator']
            if plugin_env:
                client['config']['env'].update(plugin_env)
                continue
            item['insert'] = [client]
            client['config']['args'] = client_args or ['-I', str(Path(__file__).with_name('bridge.py').resolve()), str(work)]
    patch.extend(dict(id=name, disabled=True) for name in ('tool-fs', 'tool-bash'))
    patch.append(dict(id='credentials', disabled=False,
                      config=dict(path=str(Path.home()/'.dsh/.credentials.yaml'), watch=False)))
    harness.dump(work/'patch.json', patch)
    prompt = prompt or Path(__file__).with_name('prompt.txt').read_text().strip()
    (work/'prompt.txt').write_text(prompt)
    with (work/'events').open('w') as out, (work/'stderr').open('w') as err:
        subprocess.run(['node', '--import', 'data:text/javascript,console.debug%3D%20console.error%3B',
                        str(harness.DSH_ENTRY), '--profile', 'headless', '--patch', str(work/'patch.json'),
                        '--json', prompt], cwd=root, env=env, stdout=out, stderr=err, timeout=1200, check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    parser.add_argument('--profile', type=Path, default=Path.home()/'.dsh/profiles/desktop/cordis.patch.yml')
    args = parser.parse_args()
    run(args.work, args.profile)
