// P7.3 Anthropic Messages. Record dispatch metadata and numeric usage only.
const fs = require('node:fs')
const readline = require('node:readline')
const { Readable } = require('node:stream')
const original = globalThis.fetch
const provider = 'minimax-m-plan'
let calls = 0

async function meter(response, call) {
  const receipt = {call, status: response.status}
  try {
    const lines = readline.createInterface({input: Readable.fromWeb(response.body), crlfDelay: Infinity})
    for await (const line of lines) {
      if (!line.startsWith('data:')) continue
      const data = line.slice(5).trim()
      if (!data || data === '[DONE]') continue
      const event = JSON.parse(data)
      if (event.type === 'message_start' && typeof event.message?.model === 'string')
        receipt.model = event.message.model
      if (event.type === 'message_stop') receipt.complete = true
      if (event.type === 'error') receipt.interrupted = true
      if (event.delta?.stop_reason === 'max_tokens') receipt.truncated = true
      const usage = event.message?.usage ?? event.usage
      if (!usage) continue
      for (const key of ['input_tokens', 'output_tokens', 'cache_read_input_tokens', 'cache_creation_input_tokens']) {
        if (Number.isSafeInteger(usage[key])) receipt[key] = usage[key]
      }
      if (Number.isSafeInteger(usage.output_tokens_details?.thinking_tokens))
        receipt.reasoning = usage.output_tokens_details.thinking_tokens
    }
    if (Number.isSafeInteger(receipt.input_tokens) && Number.isSafeInteger(receipt.output_tokens))
      receipt.total_tokens = receipt.input_tokens + receipt.output_tokens +
        (receipt.cache_read_input_tokens ?? 0) + (receipt.cache_creation_input_tokens ?? 0)
  } catch { receipt.interrupted = true }
  fs.appendFileSync('usage.jsonl', JSON.stringify(receipt) + '\n')
}

globalThis.fetch = async function (url, init) {
  const endpoint = new URL(typeof url === 'string' || url instanceof URL ? url : url.url)
  const body = JSON.parse(init?.body || '{}')
  const tools = (body.tools ?? []).map(t => t.name).sort()
  const dedicated = init.body.includes('You are Operator Agent')
  const automatic = init.body.includes('已读取本轮 repair 上下文')
  const req = {provider, origin: endpoint.origin, path: endpoint.pathname, model: body.model,
    thinking: body.thinking?.type, thinking_budget: body.thinking?.budget_tokens,
    limit: body.max_tokens, tools, dedicated, automatic, enhanced: init.body.includes('suite_evidence')}
  if (process.env.P1_PROVIDER !== provider || process.env.P7_EFFORT !== 'low' ||
      process.env.P1_MODEL !== 'DeepSeek-Flash' || body.model !== process.env.P1_MODEL ||
      endpoint.origin !== 'https://api.minimax.cn' || endpoint.pathname !== '/anthropic/v1/messages' ||
      body.stream !== true || req.thinking !== 'enabled' || req.thinking_budget !== 2048 ||
      req.limit !== Number(process.env.P1_LIMIT) || process.env.P1_ARM !== 'operator' ||
      !dedicated || !tools.includes('mcp__operator__operator_verify') || calls >= Number(process.env.P1_CALLS)) {
    fs.appendFileSync('rejected.jsonl', JSON.stringify(req) + '\n')
    throw Error('Unexpected MiniMax model, origin, thinking budget or tool scope')
  }
  fs.appendFileSync('requests.jsonl', JSON.stringify({...req, effort: 'low'}) + '\n')
  const ordinal = ++calls
  const response = await original.call(this, url, {...init, redirect: 'error'})
  void meter(response.clone(), ordinal)
  return response
}
