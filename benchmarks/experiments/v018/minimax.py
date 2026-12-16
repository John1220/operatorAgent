"""P7.3 in-session provider change. Keep the first three sessions, never resample them."""
from collections import Counter
from pathlib import Path
from .p1 import HERE, LIMIT, model, read, require, sha

PROVIDER = 'minimax-m-plan'
MODEL = 'DeepSeek-Flash'
ORIGIN = 'https://api.minimax.cn'
METER = HERE/'minimax_meter.cjs'


def transition():
    return dict(provider=PROVIDER, model=MODEL, returned_model=MODEL, effort='low', budget_tokens=2048,
                origin=ORIGIN, meter=sha(METER), original_slots=['1-1'])


def assignment(config, key):
    change = config.get('transition')
    if change and key not in change['original_slots']:
        return change
    return config


def settings():
    # Override only the private session's profile. The desktop entry has no declared
    # effort map. DSH's Anthropic adapter maps low to a 2048-token thinking budget.
    profile = Path.home()/'.dsh/profiles/desktop/cordis.patch.yml'
    rows = model.yaml.load(profile.read_text(), Loader=model.ProfileLoader)
    conf = next(row['config']['providers'][PROVIDER] for row in rows if row.get('id')=='llm-pi-ai')
    spec, = [m for m in conf['models'] if m['id']==MODEL]
    require(conf.get('apiKeyEnv') and not conf.get('apiKey') and conf['baseURL']==ORIGIN+'/anthropic'
            and conf['api']=='anthropic-messages', 'Unexpected MiniMax profile')
    return dict(conf, reasoning='low', thinkingBudgets={'low':2048},
                models=[dict(spec, reasoningEfforts={'low':'low'}, maxTokens=LIMIT)])


def usage(requests, receipts, steps, *, effort):
    by_call = {u['call']: u for u in receipts}
    require(len(requests)==len(steps)==len(by_call)==len(receipts)
            and set(by_call)==set(range(1,len(steps)+1)), 'Missing MiniMax receipt')
    versions = Counter()
    for i,(req,step) in enumerate(zip(requests,steps,strict=True),1):
        require(req.get('provider')==PROVIDER and req['model']==MODEL and req['origin']==ORIGIN
                and req['path']=='/anthropic/v1/messages' and req['thinking']=='enabled'
                and req['effort']==effort=='low' and req['thinking_budget']==2048, 'MiniMax assignment drift')
        u = by_call[i]
        require(u['status']==200 and u.get('model') and u.get('complete') and not u.get('interrupted')
                and u.get('input_tokens')==step['inputTokens'] and u.get('output_tokens')==step['outputTokens']
                and u.get('cache_read_input_tokens',0)==step['cacheReadTokens']
                and u.get('cache_creation_input_tokens',0)==step['cacheWriteTokens']
                and u.get('total_tokens')==step['totalTokens']
                and 0 <= u.get('reasoning', 0) <= step['outputTokens'], 'DSH and MiniMax usage differ')
        versions[u['model']] += 1
    require(len(versions)==1, 'Multiple MiniMax model IDs')
    return dict(returned_models=dict(versions), reasoning_tokens=sum(u.get('reasoning',0) for u in receipts),
                reasoning_receipts=sum('reasoning' in u for u in receipts),
                above_requested_budget=sum(u.get('reasoning', 0) > 2048 for u in receipts),
                max_reasoning_reported=max((u.get('reasoning', 0) for u in receipts), default=0))
