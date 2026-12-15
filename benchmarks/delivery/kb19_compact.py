"""Opt-in KB19 headless experiment. Project only outbound MCP replies, never evidence."""
import json
import sys

TOOLS = {'operator_'+name for name in ('prepare','context','verify','status','cancel','resume')}


def pick(obj, keys):
    return {k: obj[k] for k in keys.split() if k in obj}


def preview(body):
    if not isinstance(body, dict) or 'generation_spec' in body or body.get('resumed'):
        return body
    ctx = body.get('context')
    if isinstance(ctx, dict) and ctx.get('phase') == 'generate':
        auth = ctx['authoritative']
        brief = pick(ctx, 'phase contract_hash hash verification_policy')
        brief['authoritative'] = pick(auth, 'contract inputs interface stride_units runtime_layout_status')
        return dict(pick(body, 'ok run_dir'), context=brief, summary_only=True)
    if (body.get('verification_purpose') not in ('explore', 'final')
            or not isinstance(body.get('host_task'), dict)
            or not isinstance(body.get('levels'), dict) or body.get('error')):
        return body
    result = pick(body, 'ok error detail passed levels contract_hash run_dir source source_hash round report '
                        'validity verification_purpose invocation_id evidence preflight workflow route eligibility')
    result['host_task'] = pick(body['host_task'], 'task_id contract_hash run_dir phase limits terminal stop_reason '
                               'remaining_verifications remaining_s can_reserve_exploration can_reserve_final')
    if body.get('verdicts'):
        result['verdicts'] = [pick(v, 'level passed message') for v in body['verdicts']]
    if body.get('levels', {}).get('L2') is True and body.get('verification_purpose') == 'explore':
        result['final_hint'] = 'Use source path as code_file, omit code. Do not retype.'
    result['summary_only'] = True
    return result


class Writer:
    def write(self, line):
        msg = json.loads(line)
        result = msg.get('result')
        if isinstance(result, dict):
            if 'tools' in result:
                result['tools'] = [t for t in result['tools'] if t['name'] in TOOLS]
            for item in result.get('content', []):
                if item.get('type') == 'text':
                    try:
                        body = json.loads(item['text'])
                    except ValueError:
                        continue
                    item['text'] = json.dumps(preview(body), ensure_ascii=False, separators=(',', ':'))
        sys.__stdout__.write(json.dumps(msg, ensure_ascii=False)+'\n')

    def flush(self):
        sys.__stdout__.flush()


if __name__ == '__main__':
    from operator_agent.app.mcp_server import serve
    sys.stdout = sys.stderr
    raise SystemExit(130 if serve(sys.stdin, Writer()) else 0)
