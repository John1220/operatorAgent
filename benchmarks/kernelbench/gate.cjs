// Admit a single OpenAI-compatible request per isolated DSH process.
const fs = require('node:fs')
const send = globalThis.fetch
globalThis.fetch = async function (url, init) {
  const body = JSON.parse(init?.body || '{}')
  // A DSH plugin may register a tool even when filesystem and shell tools are off.
  const policy = {}
  if (process.env.KB_TEXT_ONLY === '1') {
    policy.text_only = true
    policy.removed_tools = (body.tools?.length ?? 0) + (body.functions?.length ?? 0)
    for (const key of ['tools', 'tool_choice', 'parallel_tool_calls', 'functions', 'function_call']) {
      delete body[key]
    }
    init = {...init, body: JSON.stringify(body)}
  }
  const limit = body.max_tokens ?? body.max_completion_tokens ?? body.max_output_tokens
  const effort = body.reasoning_effort ?? body.reasoning?.effort
  const bound = Buffer.byteLength(init?.body || '') + 1024 + limit
  if (body.model !== process.env.KB_MODEL || effort !== process.env.KB_EFFORT ||
      !Number.isInteger(limit) || limit <= 0 || limit > Number(process.env.KB_OUTPUT) ||
      bound > Number(process.env.KB_REMAINING) || (body.n ?? 1) !== 1)
    throw Error('KernelBench rejected model, reasoning effort or request budget')
  fs.writeFileSync('request.json', JSON.stringify({model:body.model, effort, limit, bound, ...policy}), {flag:'wx'})
  return send.call(this, url, {...init, redirect:'error'})
}
