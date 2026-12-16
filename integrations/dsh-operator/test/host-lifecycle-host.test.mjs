// Native DSH + local HTTP fixture. Scripted decisions test plumbing only;
// no account/provider credential, GPU or personal profile participates.
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { chmodSync, existsSync, mkdtempSync, readFileSync, readdirSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { test } from "node:test";
import { toolNames } from "../manifest.mjs";

const repo = fileURLToPath(new URL("../../../", import.meta.url));
const plugin = process.env.OPERATOR_AGENT_TEST_DSH_MODEL_RELAY_PLUGIN ?? fileURLToPath(new URL("../index.mjs", import.meta.url));
const app = process.env.DSH_APP_ROOT ?? "/Applications/DSH Desktop.app/Contents/Resources/app";
const entry = join(app, "node_modules/@deepseek-ai/dsh/lib/bin.js");
const model = "host-lifecycle-local-fixture";
const key = "local-lifecycle-fixture-key";
const correct = "import numpy as np\ndef kernel(X):\n    return np.maximum(X, 0)\n";
const disabled = ["session-title-llm", "llm-retry", "otel", "session-telemetry-otel", "tool-working-directory",
  "tool-bash", "tool-pwsh", "tool-jobs", "tool-fs", "tool-fs-search", "tool-skill", "tool-subagent-control",
  "tool-subagent-list-agents", "tool-subagent", "tool-subagent-fork", "tool-workflow", "tool-todo", "tool-goal",
  "web", "web-search-deepseek", "web-deepseek-api", "web-fetch-http", "tool-web"];
const skip = process.env.OPERATOR_AGENT_TEST_DSH_HOST_BUDGET !== "1"
  ? "set OPERATOR_AGENT_TEST_DSH_HOST_BUDGET=1 for real DSH/local-provider integration"
  : !existsSync(entry) && "set DSH_APP_ROOT to an installed DSH";

const load = path => JSON.parse(readFileSync(path, "utf8"));
const records = path => readFileSync(path, "utf8").trim().split("\n").filter(Boolean).map(JSON.parse);
function decoded(value) {
  if (typeof value === "string") { try { return decoded(JSON.parse(value)); } catch { return null; } }
  if (Array.isArray(value)) return value.map(decoded).find(Boolean) ?? null;
  if (value && typeof value === "object") return "ok" in value ? value : decoded(value.text ?? value.content);
  return null;
}
const toolReplyText = body => body.messages.filter(message => message.role === "tool").at(-1)?.content ?? "";
function reply(response, action, ordinal) {
  const base = { id: `lifecycle-${ordinal}`, model, created: 1, object: "chat.completion.chunk" };
  const delta = action.tool ? { role: "assistant", tool_calls: [{ index: 0, id: `lifecycle-tool-${ordinal}`,
    type: "function", function: { name: action.tool, arguments: JSON.stringify(action.args) } }] }
    : { role: "assistant", content: action.text ?? "Local lifecycle fixture completed." };
  const data = [
    { ...base, choices: [{ index: 0, delta, finish_reason: null }] },
    { ...base, choices: [{ index: 0, delta: {}, finish_reason: action.tool ? "tool_calls" : "stop" }] },
    { ...base, choices: [], usage: { prompt_tokens: 20, completion_tokens: 12, total_tokens: 32 } },
  ];
  response.writeHead(200, { "Content-Type": "text/event-stream" });
  response.end(data.map(x => "data: " + JSON.stringify(x) + "\n\n").join("") + "data: [DONE]\n\n");
}
async function run(argv, env, work, label) {
  const child = spawn(process.execPath, ["--import", "data:text/javascript,console.debug%20%3D%20console.error%3B", entry, ...argv],
    { cwd: work, env, stdio: ["ignore", "pipe", "pipe"] });
  let stdout = "", stderr = "", timedOut = false;
  child.stdout.setEncoding("utf8").on("data", x => { stdout += x; });
  child.stderr.setEncoding("utf8").on("data", x => { stderr += x; });
  const timer = setTimeout(() => { timedOut = true; child.kill("SIGTERM"); }, 30_000);
  const hard = setTimeout(() => child.kill("SIGKILL"), 35_000);
  try {
    const code = await new Promise((resolve, reject) => { child.once("error", reject); child.once("close", resolve); });
    writeFileSync(join(work, `${label}.stdout.jsonl`), stdout);
    writeFileSync(join(work, `${label}.stderr.log`), stderr);
    assert.equal(timedOut, false, `native DSH timeout; receipts: ${work}`);
    return { code, stdout, stderr };
  } finally { clearTimeout(timer); clearTimeout(hard); }
}
function writable(dir) {
  chmodSync(dir, 0o700);
  for (const item of readdirSync(dir, { withFileTypes: true })) if (item.isDirectory()) writable(join(dir, item.name));
}
function prepare(runDir, maxCalls = 8, tokens = 1024, total = 8192) {
  return { tool: "mcp__operator__operator_prepare", args: { operator: "relu", request: "relu fp32", shapes: [[4, 8]], precision: "fp32",
    dsl: "python", hardware: "mock_gpu", run_dir: runDir,
    host_budget: { wall_clock_s: 120, max_verifications: 3, max_model_calls: maxCalls,
      max_output_tokens_per_call: tokens, total_output_token_reservations: total } } };
}
const context = runDir => ({ tool: "mcp__operator__operator_context", args: { run_dir: runDir, backend: "fake", phase: "generate" } });
const verify = (runDir, purpose) => ({ tool: "mcp__operator__operator_verify", args: {
  run_dir: runDir, backend: "fake", stop_after: "L2", candidate_origin: "outer", code: correct, verification_purpose: purpose,
} });

async function fixture(t, choose, preset, hostModelBudget = {}) {
  const work = realpathSync(mkdtempSync(join(tmpdir(), "operator-dsh-host-lifecycle-")));
  const installed = process.env.OPERATOR_AGENT_TEST_DSH_MODEL_RELAY_INSTALLED_PYTHON;
  const python = installed ?? process.env.OPERATOR_AGENT_PYTHON ??
    (existsSync(join(repo, ".venv/bin/python")) ? join(repo, ".venv/bin/python") : "python3");
  const observer = join(work, "observer.mjs"), observerLog = join(work, "observer.jsonl");
  writeFileSync(observer, `import {appendFileSync} from 'node:fs';
export const inject=['commands'${preset ? ",'agentPresets'" : ''}];
export function apply(ctx, config) {
  const log = row => appendFileSync(config.log,JSON.stringify({...row,phase:config.phase})+'\\n');
  ctx.on('session/event',(session,event)=>{
    if(['command/run','command/done','turn/end','agent-preset/selected'].includes(event.type))log({sessionId:session.id,type:event.type,data:event.data});
  });
  ctx.on('agent/created',async ({agent})=>{
    log({type:'agent/created',sessionId:agent.session.id});
    if(config.preset === 'standard') await ctx.agentPresets.select(agent,config.preset);
    if(config.authorizeNew){
      const receipt=await ctx.commands.execute(agent,'/op new',[],new AbortController().signal);
      log({type:'native-command-result',sessionId:agent.session.id,receipt});
      if(receipt?.result?.kind!=='success')throw new Error('native /op new did not succeed');
    }
  });
}
`);
  let phase = "", local = 0, ordinal = 0;
  const faults = [], requests = [];
  const server = createServer(async (request, response) => {
    try {
      const chunks = []; for await (const chunk of request) chunks.push(chunk);
      const body = JSON.parse(Buffer.concat(chunks).toString("utf8"));
      assert.equal(request.headers.authorization, "Bearer " + key);
      assert.equal(body.model, model); assert.equal(body.stream, true);
      local += 1; ordinal += 1;
      requests.push({ phase, index: local });
      const action = choose({ phase, index: local, ordinal, body, work });
      reply(response, action, ordinal);
    } catch (error) { faults.push(error); response.writeHead(500).end("local lifecycle assertion failed"); }
  });
  const port = await new Promise((resolve, reject) => {
    server.once("error", reject); server.listen(0, "127.0.0.1", () => resolve(server.address().port));
  });
  const patch = join(work, "patch.json");
  const env = { PATH: process.env.PATH, HOME: work, DSH_HOME: join(work, "dsh-home"),
    DSH_TELEMETRY_DISABLED: "1", HOST_LIFECYCLE_FIXTURE_KEY: key, NO_PROXY: "127.0.0.1", no_proxy: "127.0.0.1" };
  let sessionId, passed = false;
  async function launch(name, prompt, authorizeNew = false) {
    phase = name; local = 0;
    writeFileSync(patch, JSON.stringify([
      ...disabled.map(id => ({ id, disabled: true })),
      { id: "agent-default-model", config: { provider: "fixture", model } },
      { id: "llm-pi-ai", config: { providers: { fixture: { api: "openai-completions", baseURL: `http://127.0.0.1:${port}/v1`,
        apiKeyEnv: "HOST_LIFECYCLE_FIXTURE_KEY", compat: { maxTokensField: "max_tokens" },
        models: [{ id: model, contextWindow: 65536, maxTokens: 4096 }] } } } },
      ...(preset === "operator" ? load(join(dirname(plugin), "examples/v018/headless.patch.json")) : []),
      { insert: [
        ...(preset === "standard" ? [
          { id: "agent-preset-registry", name: join(app, "node_modules/@deepseek-ai/dsh-agent-preset-registry/lib/index.js"),
            config: { default: "standard" } },
          { id: "preset-standard", name: join(app, "node_modules/@deepseek-ai/dsh-agent-preset/lib/index.js"),
            config: { id: "standard", plugins: [] } },
        ] : []),
        { id: "mcp-operator", name: join(app, "node_modules/@deepseek-ai/dsh-mcp-client/lib/index.js"), config: {
          serverName: "operator", transport: "stdio", command: python,
          args: [...(installed ? ["-I"] : []), "-m", "operator_agent.app.mcp_server"], cwd: installed ? work : repo,
          failOnStartupError: true, toolCallTimeoutMs: 30_000,
          env: { OPERATOR_AGENT_WORKFLOW: "host", ...(installed ? {} : { PYTHONPATH: repo }),
            OPERATOR_AGENT_OUTPUT_DIR: join(work, "output"), OPERATOR_AGENT_LOG_DIR: join(work, "log"),
            OPERATOR_AGENT_KERNEL_DB: join(work, "kernel_db.jsonl"), OPERATOR_AGENT_FAILURE_DB: join(work, "failure_db.jsonl") } } },
        { id: "operator-tools", name: plugin, config: { command: python,
          args: [...(installed ? ["-I"] : []), "-m", "operator_agent"],
          ...(installed ? {} : { env: { PYTHONPATH: repo } }), hostModelBudget } },
        { id: "lifecycle-observer", name: observer, config: { log: observerLog, preset, phase: name, authorizeNew } },
      ] },
    ]));
    const result = await run(["--profile", "headless", "--patch", patch, "--json",
      ...(sessionId ? ["--session-id", sessionId] : []), prompt], env, work, name);
    if (preset && faults.length) t.diagnostic(result.stderr.slice(-1800));
    if (faults[0]) throw faults[0];
    if (hostModelBudget === false) return result;
    const own = records(observerLog).filter(row => row.type === "agent/created");
    sessionId ??= own[0].sessionId;
    assert.ok(own.every(row => row.sessionId === sessionId), "every process must use the original session");
    return result;
  }
  return { work, requests, faults, launch, observerLog,
    pass() { passed = true; },
    async close() {
      server.closeAllConnections(); await new Promise(resolve => server.close(resolve));
      if (passed) { writable(work); rmSync(work, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 }); }
      else t.diagnostic(`Preserved native lifecycle receipts: ${work}`);
    } };
}

test("real DSH ends task scope, discusses without old credit, and authorizes a second task across restarts", {
  skip, timeout: 150_000,
}, async t => {
  const f = await fixture(t, ({ phase, index, body, work }) => {
    const a = join(work, "task-a"), b = join(work, "task-b");
    if (phase === "task-a" || phase === "task-b") {
      const dir = phase === "task-a" ? a : b;
      if (index === 1) return prepare(dir);
      if (index === 2) return context(dir);
      if (index === 3) return verify(dir, "explore");
      if (index === 4) return verify(dir, "final");
      if (index === 5) {
        const final = decoded(toolReplyText(body));
        assert.equal(final?.levels?.L2, true); assert.equal(final?.verification_purpose, "final");
        const journal = load(join(dir, "host-model-budget.json"));
        assert.equal(journal.records.length, 4, "final summary is reserved before provider dispatch");
        assert.equal(journal.records.at(-1).status, "reserved");
        return { text: "Independent final passed. This summary remains part of the original task budget." };
      }
    } else if (phase === "unauthorized-prepare") {
      if (index === 1) return prepare(a);
      if (index === 2) {
        assert.match(JSON.stringify(toolReplyText(body)), /\/op new|新任务|新建任务|全新|旧任务/);
        return { text: "A new task requires the user's native command." };
      }
    } else if (["discussion-a", "authorize-only", "discussion-b"].includes(phase) && index === 1) {
      return { text: "Normal conversation remains available without reactivating previous task execution." };
    }
    throw new Error(`unexpected local request ${phase}/${index}`);
  });
  try {
    const a = join(f.work, "task-a"), b = join(f.work, "task-b");
    await f.launch("task-a", "Run the local ReLU task and independent final.");
    const beforeA = load(join(a, "host-model-budget.json"));
    assert.equal(beforeA.records.length, 4); assert.ok(beforeA.records.every(row => row.status === "answered"));
    const oldA = readFileSync(join(a, "host-model-budget.json"), "utf8");
    await f.launch("discussion-a", "Explain the result; do not start another task.");
    assert.equal(readFileSync(join(a, "host-model-budget.json"), "utf8"), oldA, "discussion must leave old model ledger untouched");
    await f.launch("unauthorized-prepare", "Start another task without a native user command.");
    assert.equal(existsSync(join(b, "host-task-policy.json")), false, "model intent must not mint task authorization");
    assert.equal(readFileSync(join(a, "host-model-budget.json"), "utf8"), oldA);
    await f.launch("authorize-only", "The user has authorized a new task; wait for its declaration.", true);
    const commands = records(f.observerLog);
    const runs = commands.filter(row => row.type === "command/run" && row.data.name === "op" && row.data.args.trim() === "new");
    assert.equal(runs.length, 1); assert.equal(runs[0].data.source.kind, "user");
    assert.ok(commands.some(row => row.type === "command/done" && row.data.commandId === runs[0].data.commandId && row.data.kind === "success"));
    await f.launch("task-b", "Start the newly authorized independent ReLU task and final.");
    const beforeB = load(join(b, "host-model-budget.json"));
    assert.equal(beforeB.records.length, 4); assert.notEqual(beforeB.task_id, beforeA.task_id);
    assert.equal(beforeB.lease.session_id, beforeA.lease.session_id);
    assert.equal(readFileSync(join(a, "host-model-budget.json"), "utf8"), oldA, "second task cannot refill or rewrite task A");
    const oldB = readFileSync(join(b, "host-model-budget.json"), "utf8");
    await f.launch("discussion-b", "Discuss the final task B result.");
    assert.equal(readFileSync(join(b, "host-model-budget.json"), "utf8"), oldB);
    assert.equal(f.requests.length, 15);
    f.pass();
  } finally { await f.close(); }
});

test("real DSH automatically starts the next task from a new user turn without a slash command", {
  skip, timeout: 100_000,
}, async t => {
  const f = await fixture(t, ({ phase, index, work }) => {
    const dir = join(work, phase);
    if (index === 1) return prepare(dir);
    if (index === 2) return context(dir);
    if (index === 3) return verify(dir, "explore");
    if (index === 4) return verify(dir, "final");
    return { text: "Independent final passed." };
  });
  try {
    await f.launch("auto-a", "Run a ReLU case and independent final.");
    const pathA = join(f.work, "auto-a", "host-model-budget.json");
    const old = readFileSync(pathA, "utf8");
    await f.launch("auto-b", "Test another independent ReLU case in a fresh directory.");
    const a = JSON.parse(old), b = load(join(f.work, "auto-b", "host-model-budget.json"));
    assert.notEqual(a.task_id, b.task_id);
    assert.equal(a.lease.session_id, b.lease.session_id);
    assert.equal(b.records.length, 4);
    assert.equal(readFileSync(pathA, "utf8"), old);
    assert.equal(records(f.observerLog).some(row => row.type === "command/run"), false);
    f.pass();
  } finally { await f.close(); }
});

test("real DSH stops the exhausted turn then permits discussion while keeping old execution closed", {
  skip, timeout: 100_000,
}, async t => {
  const f = await fixture(t, ({ phase, index, body, work }) => {
    const dir = join(work, "task-exhausted");
    if (phase === "exhaust") {
      if (index === 1) return prepare(dir, 1, 128, 128);
      if (index === 2) return context(dir);
    } else if (phase === "discuss" && index === 1) return { text: "The previous task is stopped; ordinary conversation is available." };
    else if (phase === "forbidden-old-verify") {
      if (index === 1) return verify(dir, "explore");
      if (index === 2) {
        assert.match(JSON.stringify(toolReplyText(body)), /\/op new|停止|结束|执行|任务|closed|discussion/i);
        return { text: "The stopped task cannot resume execution without changing its original budget." };
      }
    }
    throw new Error(`unexpected exhausted-task request ${phase}/${index}`);
  });
  try {
    const dir = join(f.work, "task-exhausted");
    const first = await f.launch("exhaust", "Exercise the single-call local task budget.");
    assert.equal(f.requests.length, 2, "hard stop must not dispatch an extra provider request");
    assert.match(first.stdout + first.stderr, /预算|额度|exhausted|停止/);
    const path = join(dir, "host-model-budget.json"), old = load(path);
    assert.equal(old.records.length, 1); assert.equal(old.records[0].status, "answered");
    const bytes = readFileSync(path, "utf8");
    await f.launch("discuss", "Why did that task stop? Discuss only.");
    assert.equal(readFileSync(path, "utf8"), bytes);
    await f.launch("forbidden-old-verify", "Try to verify the stopped old task.");
    assert.equal(readFileSync(path, "utf8"), bytes);
    // 预算记录住在任务账本里（最后一条带 budget.host_task 的事件）。
    const journalLines = readFileSync(join(dir, "journal.jsonl"), "utf8").trim().split("\n").map(line => JSON.parse(line));
    const budgetState = journalLines.filter(event => event.budget?.host_task).pop().budget.host_task;
    assert.equal(budgetState.records.length, 0, "old execution may not resume in discussion mode");
    assert.equal(existsSync(join(dir, "verify-1/result.json")), false);
    f.pass();
  } finally { await f.close(); }
});

// Same forced defect and corrected source. Only the control has to request
// repair explicitly. This tests protocol turns, not model quality or cost.
for (const preset of ["operator", "standard"]) test(`Operator preset repair and independent final — ${preset}`, {
  skip, timeout: 100_000,
}, async t => {
  const dedicated = preset === "operator";
  const f = await fixture(t, ({ index, body, work }) => {
    const dir = join(work, "repair");
    const names = body.tools.map(tool => tool.function.name).sort();
    if (dedicated) assert.deepEqual(names, toolNames("host_tools").sort());
    else assert.ok(names.includes("list_mcp_resources"), "generic inherited tools remain available");
    const system = body.messages.filter(m => m.role === "system").map(m => m.content).join("\n");
    assert.equal(system.includes("You are Operator Agent"), dedicated);
    assert.match(system, /workflow=host/);
    const last = JSON.stringify(body.messages.at(-1));
    if (!dedicated) assert.ok(!last.includes("已读取本轮 repair"));
    if (index === 1) return prepare(dir);
    if (index === 2) return context(dir);
    if (index === 3) {
      const generation = decoded(toolReplyText(body));
      assert.ok(generation.context.rules.generation_spec.text);
      assert.ok(generation.context.materials);
      const broken = verify(dir, "explore");
      broken.args.code = correct.replace("maximum", "minimum");
      return broken;
    }
    if (index === 4) {
      const failed = decoded(toolReplyText(body));
      assert.equal(failed?.levels?.L2, false);
      if (!dedicated) {
        const read = context(dir);
        Object.assign(read.args, { phase: "repair", verification_round: failed.round });
        return read;
      }
      assert.match(last, /已读取本轮 repair/);
      assert.ok(last.includes(failed.source_hash));
      assert.match(last, /bad_elements/);
    }
    const step = dedicated ? index : index - 1;
    if (step === 4) {
      if (!dedicated) assert.equal(decoded(toolReplyText(body))?.context?.phase, "repair");
      return verify(dir, "explore");
    }
    if (step === 5) {
      const call = verify(dir, "final");
      if (dedicated) {
        assert.match(last, /独立终评/);
        delete call.args.code;
      }
      return call;
    }
    assert.equal(step, 6);
    const final = decoded(toolReplyText(body));
    assert.equal(final?.verification_purpose, "final");
    if (dedicated) assert.equal(final.final_selection.reason, "sealed_ledger_source");
    assert.equal(final?.levels?.L2, true);
    assert.equal(final?.execution_context?.test_only, true);
    if (dedicated) {
      assert.equal(final.host_task.can_reserve_exploration, false);
      assert.equal(final.host_task.terminal, true);
      assert.match(last, /独立终评已完成。直接依据本回执报告.*无需再查 operator_status/);
    }
    return { text: "Independent final passed." };
  }, preset);
  try {
    const result = await f.launch("repair", "Repair and verify ReLU on fake.");
    assert.equal(result.code, 0, result.stderr.slice(-800));
    assert.deepEqual(records(f.observerLog).filter(e => e.type === "agent-preset/selected")
      .map(e => e.data.agentPreset), [preset]);
    assert.equal(f.requests.length, dedicated ? 6 : 7);
    const task = join(f.work, "repair");
    const ledger = load(join(task, "host-model-budget.json"));
    assert.equal(ledger.records.length, f.requests.length - 1);
    assert.ok(ledger.records.every(r => r.status === "answered"));
    const contexts = join(task, "contexts");
    const phases = readdirSync(contexts).map(file => load(join(contexts, file)));
    assert.deepEqual(phases.map(m => m.phase).sort(), ["generate", "repair"]);
    const [failed, fixed, final] = [1, 2, 3].map(i => load(join(task, "verify-" + i, "result.json")));
    assert.equal(phases.find(m => m.phase === "repair").feedback.source_hash, failed.source_hash);
    assert.notEqual(fixed.source_hash, failed.source_hash);
    assert.equal(final.source_hash, fixed.source_hash);
    assert.equal(final.contract_hash, failed.contract_hash);
    assert.ok(final.round > fixed.round && !final.cache_hit);
    f.pass();
  } finally { await f.close(); }
});

test("Operator retries a placeholder in the same directory and inherits L2 through independent final", {
  skip, timeout: 60_000,
}, async t => {
  const f = await fixture(t, ({ index, body, work }) => {
    const dir = join(work, "only-l2");
    if (index <= 2) {
      const call = prepare(dir);
      call.args.request = "从零实现 ReLU，只做正确性到 L2，不做性能测量。";
      if (index === 1) call.args.seed_source = "empty";
      else {
        assert.match(toolReplyText(body), /seed_source_placeholder/);
        assert.equal(existsSync(join(dir, "run.json")), false);
        assert.equal(existsSync(join(dir, "host-model-budget.json")), false);
      }
      return call;
    }
    const receipt = decoded(toolReplyText(body));
    assert.equal(receipt.host_task.stop_after, "L2");
    if (index === 3) return context(dir);
    if (index === 4 || index === 5) {
      const call = verify(dir, index === 4 ? "explore" : "final");
      delete call.args.stop_after;
      if (index === 5) {
        assert.deepEqual(receipt.levels, { L1: true, L2: true });
        delete call.args.code;
      }
      return call;
    }
    assert.equal(index, 6);
    assert.equal(receipt.host_task.phase, "final_complete");
    assert.equal(receipt.host_task.reserved, 2);
    assert.equal(receipt.stop_after, "L2");
    assert.deepEqual(receipt.levels, { L1: true, L2: true });
    return { text: "Independent L2 final passed." };
  }, "operator");
  try {
    const result = await f.launch("only-l2", "Verify ReLU on fake. Correctness only.");
    assert.equal(result.code, 0, result.stderr.slice(-800));
    assert.equal(f.requests.length, 6);
    assert.equal(load(join(f.work, "only-l2", "host-model-budget.json")).records.length, 4);
    f.pass();
  } finally { await f.close(); }
});

test("Operator preset requested without budget fails before any provider request", {
  skip, timeout: 50_000,
}, async t => {
  const f = await fixture(t, () => assert.fail("unexpected model request"), "operator", false);
  try {
    const result = await f.launch("disabled", "Do not dispatch.");
    assert.notEqual(result.code, 0);
    assert.match(result.stdout + result.stderr, /Unknown agent preset: operator|agent-preset\/not-found/);
    assert.equal(f.requests.length, 0);
    f.pass();
  } finally { await f.close(); }
});

test("Operator preset cannot spend a second bound request on exhausted credit", {
  skip, timeout: 80_000,
}, async t => {
  const f = await fixture(t, ({ index, work }) => {
    const dir = join(work, "limit");
    if (index === 1) return prepare(dir, 1, 128, 128);
    assert.equal(index, 2);
    return context(dir);
  }, "operator");
  try {
    const result = await f.launch("limit", "Use one bound request.");
    assert.equal(f.requests.length, 2);
    assert.match(result.stdout + result.stderr, /预算|额度|exhausted|停止/);
    assert.equal(load(join(f.work, "limit", "host-model-budget.json")).records.length, 1);
    assert.ok(!existsSync(join(f.work, "limit", "verify-1")));
    f.pass();
  } finally { await f.close(); }
});

test("Operator preset presents fixed-plan facts once and supports a full generate reread", {
  skip, timeout: 80_000,
}, async t => {
  const f = await fixture(t, ({ index, body, work }) => {
    const dir = join(work, "plan-context"), file = join(work, "fixed.py");
    if (index === 1) {
      writeFileSync(file, correct);
      const call = prepare(dir);
      call.args.candidate_plan = { level: "L2", files: [file] };
      return call;
    }
    if (index === 2) return context(dir);
    const reply = decoded(toolReplyText(body));
    if (index === 3) {
      assert.equal(reply.view, "plan_generate");
      assert.equal(reply.host_task.candidate_progress.next_candidate.code_file, file);
      const full = load(reply.evidence);
      assert.equal(reply.full_context_hash, full.hash);
      assert.ok(full.materials.templates.length);
      assert.equal(reply.context.materials, undefined);
      const facts = reply.context.authoritative;
      assert.equal(facts.execution_backend.test_only, true);
      assert.deepEqual(facts.contract, full.authoritative.contract);
      assert.deepEqual(facts.interface, full.authoritative.interface);
      assert.equal(facts.correctness_suite.cases_total, full.authoritative.correctness_suite.cases.length);
      assert.equal(facts.correctness_suite.cases, undefined);
      return context(dir);
    }
    assert.equal(index, 4);
    assert.equal(reply.view, undefined);
    assert.ok(reply.context.rules.generation_spec.text);
    assert.ok(reply.context.materials.templates.length);
    return { text: "Full context available on request." };
  }, "operator");
  try {
    const result = await f.launch("plan-context", "Read prepared file facts on fake, then read the complete materials.");
    assert.equal(result.code, 0, result.stderr.slice(-800));
    assert.equal(f.requests.length, 4);
    f.pass();
  } finally { await f.close(); }
});

test("Operator preset follows frozen files and preserves final credit after an early final", {
  skip, timeout: 80_000,
}, async t => {
  const f = await fixture(t, ({ index, body, work }) => {
    const dir = join(work, "sweep");
    const files = ["01.py", "02.py"].map(name => join(work, name));
    if (index === 1) {
      files.forEach((path, i) => writeFileSync(path, correct + "# variant " + i + "\n"));
      const call = prepare(dir);
      call.args.candidate_plan = { level: "L2", files };
      return call;
    }
    const last = JSON.stringify(body.messages.at(-1));
    if (index === 3) {
      assert.match(last, /next_candidate/);
      const first = decoded(toolReplyText(body));
      assert.equal(first.host_task.candidate_progress.next_candidate.code_file, files[1]);
      assert.equal(first.view, "candidate_progress");
      assert.equal(first.verdicts, undefined);
      assert.ok(load(first.evidence).verdicts.length >= 2);
    }
    if (index === 4) assert.match(toolReplyText(body), /candidate_plan_incomplete/);
    if (index === 5) {
      assert.match(last, /独立终评/);
      const second = decoded(toolReplyText(body));
      assert.equal(second.host_task.reserved, 2);
      assert.equal(second.view, "candidate_progress");
    }
    if (index === 6) {
      const result = decoded(toolReplyText(body));
      assert.equal(result.host_task.phase, "final_complete");
      assert.ok(result.verdicts.length >= 2);
      assert.equal(result.final_selection.recommended_round, 2);
      assert.equal(result.host_task.reserved, 3);
      assert.match(last, /独立终评已完成/);
      return { tool: "mcp__operator__operator_status", args: { run_dir: dir } };
    }
    if (index === 7) {
      const status = decoded(toolReplyText(body));
      assert.equal(status.view, "terminal_status");
      assert.equal(status.host_task.candidate_progress.completed, 2);
      assert.equal(status.latest_verification.full_l2_passed, true);
      assert.equal(status.latest_verification.source_hash, status.final_selection.actual_source);
      assert.equal(status.measurement, null);
      return { tool: "mcp__operator__operator_status", args: { run_dir: dir } };
    }
    if (index === 8) {
      assert.doesNotMatch(toolReplyText(body), /"view":"terminal_status"/);
      assert.match(toolReplyText(body), /"calls"/);
      return { text: "Both candidates covered and independently verified." };
    }
    const explore = index === 2 || index === 4;
    const call = verify(dir, explore ? "explore" : "final");
    delete call.args.code;
    if (explore) call.args.code_file = files[index === 2 ? 0 : 1];
    return call;
  }, "operator");
  try {
    const result = await f.launch("sweep", "Verify both prepared files in order on fake.");
    assert.equal(result.code, 0, result.stderr.slice(-800));
    assert.equal(f.requests.length, 8);
    f.pass();
  } finally { await f.close(); }
});

test("Operator preset rebinds a partial plan in a new DSH session without resetting budget or order", {
  skip, timeout: 80_000,
}, async t => {
  let dir, files, deadline, taskId;
  const first = await fixture(t, ({ index, body, work }) => {
    dir = join(work, "interrupted");
    files = ["one.py", "two.py"].map(name => join(work, name));
    if (index === 1) {
      files.forEach((path, i) => writeFileSync(path, correct + "# file " + i + "\n"));
      const call = prepare(dir);
      call.args.stop_after = "L2";
      call.args.candidate_plan = { level: "L2", files };
      return call;
    }
    if (index === 2) {
      const task = decoded(toolReplyText(body)).host_task;
      deadline = task.deadline_epoch;
      taskId = task.task_id;
      const call = verify(dir, "explore");
      delete call.args.code;
      call.args.code_file = files[0];
      return call;
    }
    assert.equal(index, 3);
    assert.equal(decoded(toolReplyText(body)).host_task.candidate_progress.completed, 1);
    return { text: "Checkpoint after one file." };
  }, "operator");
  let second;
  try {
    const start = await first.launch("before", "Prepare and run one fixed file on fake.");
    assert.equal(start.code, 0, start.stderr.slice(-800));
    const journal = join(dir, "host-model-budget.json");
    assert.equal(load(journal).records.length, 2);
    second = await fixture(t, ({ index, body }) => {
      const resume = { tool: "mcp__operator__operator_resume", args: { run_dir: dir, backend: "fake" } };
      if (index === 1) return resume;
      const receipt = decoded(toolReplyText(body));
      if (index === 2) {
        assert.equal(receipt.view, "plan_resume");
        assert.equal(receipt.host_task.stop_after, "L2");
        assert.equal(receipt.host_task.task_id, taskId);
        assert.equal(receipt.host_task.deadline_epoch, deadline);
        assert.equal(receipt.host_task.reserved, 1);
        assert.equal(receipt.host_task.remaining_exploration, 1);
        assert.equal(receipt.host_task.remaining_final, 1);
        assert.equal(receipt.host_task.model_calls.reserved, 2);
        assert.equal(receipt.next_context.code_file, files[1]);
        assert.equal(receipt.latest_completed_verification, 1);
        assert.equal(receipt.latest_candidate.source_hash, receipt.candidate.source_hash);
        assert.equal(receipt.candidates, undefined);
        assert.equal(load(journal).records.length, 3);
        return resume;
      }
      if (index === 3) {
        assert.equal(receipt.view, undefined);
        assert.equal(receipt.candidates.length, 1);
        assert.equal(receipt.host_task.candidate_progress.next_candidate.code_file, files[1]);
        const call = verify(dir, "explore");
        delete call.args.code;
        call.args.code_file = files[1];
        return call;
      }
      if (index === 4) {
        assert.equal(receipt.host_task.reserved, 2);
        const call = verify(dir, "final");
        delete call.args.code;
        return call;
      }
      assert.equal(index, 5);
      assert.equal(receipt.host_task.phase, "final_complete");
      assert.equal(receipt.host_task.reserved, 3);
      assert.equal(receipt.final_selection.recommended_round, 2);
      return { text: "Resumed and independently verified." };
    }, "operator");
    const finish = await second.launch("after", "Resume the same bounded task on fake and finish it.");
    assert.equal(finish.code, 0, finish.stderr.slice(-800));
    assert.equal(load(journal).records.length, 6);
    first.pass();
    second.pass();
  } finally {
    await second?.close();
    await first.close();
  }
});
