// Observe the actual DSH provider boundary, including unbound requests.
// No headers, conversation content or model reasoning are copied into the meter.
const fs = require('node:fs')
const {createHash} = require('node:crypto')
const fetch = globalThis.fetch
const expected = process.env.P7_EFFORT ?? 'low'
if (expected !== 'low' && !(expected === 'high' && process.env.P1_PROVIDER === 'tokens-anywhere-deepseek'))
  throw Error('Unsupported reasoning effort')
let calls = 0
// The chat-completions endpoint may expose cache hits in vendor-specific fields.
// Keep only numeric usage and the returned model name for an independent audit.
async function usageReceipt(response, call) {
  const receipt = {call, status: response.status}
  try {
    for await (const line of require('node:readline').createInterface({
      input: require('node:stream').Readable.fromWeb(response.body), crlfDelay: Infinity
    })) {
      if (!line.startsWith('data:')) continue
      const data = line.slice(5).trim()
      if (!data || data === '[DONE]') continue
      const event = JSON.parse(data)
      if (process.env.P7_EFFORT && event.choices?.[0]?.finish_reason === 'length') receipt.truncated = true
      if (!event.usage) continue
      const u = event.usage
      if (typeof event.model === 'string') receipt.model = event.model
      for (const k of ['prompt_tokens', 'completion_tokens', 'total_tokens',
                       'prompt_cache_hit_tokens', 'prompt_cache_miss_tokens']) {
        if (Number.isSafeInteger(u[k])) receipt[k] = u[k]
      }
      if (Number.isSafeInteger(u.prompt_tokens_details?.cached_tokens))
        receipt.cached = u.prompt_tokens_details.cached_tokens
      if (Number.isSafeInteger(u.completion_tokens_details?.reasoning_tokens))
        receipt.reasoning = u.completion_tokens_details.reasoning_tokens
    }
  } catch { receipt.interrupted = true }
  fs.appendFileSync('usage.jsonl', JSON.stringify(receipt) + '\n')
}
// Optional accounting for the fixed-plan trial. Count the actual tool bytes
// seen again by the provider. Token counts come exclusively from API usage.
function toolSizes(body) {
  const items = body.input ?? body.messages
  if (!Array.isArray(items)) return []
  return items.filter(m => m.role === 'tool' || m.type === 'function_call_output').map(m => {
    const content = m.output ?? m.content
    const text = typeof content === 'string' ? content : JSON.stringify(content ?? '')
    let generate
    if (text.includes('"authoritative"') && text.includes('"generate"')) {
      try {
        const result = JSON.parse(text)
        if (result.ok && result.workflow === 'host' && result.context?.phase === 'generate') {
          generate = {hash: result.full_context_hash ?? result.context.hash,
            full: Array.isArray(result.context.authoritative.correctness_suite.cases)
              && !!result.context.materials && !!result.context.rules.generation_spec}
        }
      } catch { /* Other tools can also return text containing these words. */ }
    }
    return {sha256: createHash('sha256').update(text).digest('hex'),
      bytes: Buffer.byteLength(text), generate,
      projected: text.includes('"view":"candidate_progress"') || text.includes('"view":"plan_generate"')
        || text.includes('"view":"plan_resume"') || text.includes('"view":"terminal_status"')}
  })
}
globalThis.fetch = async function (url, init) {
  const body = JSON.parse(init?.body || '{}')
  const limit = body.max_output_tokens ?? body.max_tokens ?? body.max_completion_tokens
  const effort = body.reasoning?.effort ?? body.reasoning_effort
  const tools = (body.tools || []).map(t => t.name ?? t.function?.name).sort()
  const dedicated = init.body.includes('You are Operator Agent')
  const automatic = init.body.includes('已读取本轮 repair 上下文')
  const anywhere = process.env.P1_PROVIDER === 'tokens-anywhere-deepseek'
  const endpoint = anywhere && new URL(url)
  if (anywhere && (endpoint.origin !== 'https://tokens-anywhere.cn' ||
      body.thinking?.type !== 'enabled' || body.reasoning_effort !== expected || body.stream !== true))
    throw Error('Tokens Anywhere requires the assigned thinking effort at the configured origin')
  if (body.model !== process.env.P1_MODEL || effort !== expected ||
      !Number.isInteger(limit) || limit < 1 || limit > Number(process.env.P1_LIMIT) ||
      ++calls > Number(process.env.P1_CALLS) || (body.n ?? 1) !== 1 ||
      dedicated !== (process.env.P1_ARM === 'operator') ||
      !tools.includes('mcp__operator__operator_verify')) {
    throw Error('Unexpected P1 model, preset or budget')
  }
  fs.appendFileSync('requests.jsonl', JSON.stringify({model: body.model, effort, limit,
    ...(anywhere ? {provider: process.env.P1_PROVIDER, origin: endpoint.origin, thinking: body.thinking.type} : {}),
    tools, dedicated, automatic, enhanced: init.body.includes('suite_evidence'),
    ...(process.env.LAB_TOOL_SIZES === '1' ? {tool_sizes: toolSizes(body)} : {})}) + '\n')
  const ordinal = calls
  const response = await fetch.call(this, url, {...init, redirect: 'error'})
  if (anywhere) void usageReceipt(response.clone(), ordinal)
  return response
}
