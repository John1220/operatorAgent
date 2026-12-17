import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { existsSync, mkdtempSync, mkdirSync, readFileSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { installHostModelBudget, recoverHostBinding } from "../host-model-budget.mjs";
import { configureJournalRunner, drainJournal } from "../journal.mjs";
import { MANIFEST } from "../manifest.mjs";
import { HostModelLedger, MODEL_BUDGET_FILE } from "../host-model-ledger.mjs";

const PREFIX = "mcp__operator__";
const TASK = "a".repeat(32);
const CONTRACT = "b".repeat(64);
const canonical = value => Array.isArray(value) ? "[" + value.map(canonical).join(",") + "]"
  : value && typeof value === "object" ? "{" + Object.keys(value).sort()
    .map(key => JSON.stringify(key) + ":" + canonical(value[key])).join(",") + "}"
    : JSON.stringify(value);
const hash = value => createHash("sha256").update(value).digest("hex");

/** 预算状态住在任务账本里：落一条 `budget_opened`，与 Python 写的形状一致。 */
function seedBudget(dir, state) {
  const rows = [
    { schema: "operator-task-journal-v2", rev: 1, kind: "task_prepared", task_id: state.task_id },
    { schema: "operator-task-journal-v2", rev: 2, kind: "budget_opened",
      task_id: state.task_id, budget: { host_task: state } },
  ];
  writeFileSync(join(dir, "journal.jsonl"), rows.map(row => JSON.stringify(row)).join("\n") + "\n");
}

/** 改写预算状态 = 追加一条新快照（账本只追加，不改历史）。 */
function patchBudget(dir, change) {
  const path = join(dir, "journal.jsonl");
  const events = readFileSync(path, "utf8").trim().split("\n").map(line => JSON.parse(line));
  const state = { ...events.filter(event => event.budget?.host_task).pop().budget.host_task };
  change(state);
  writeFileSync(path, readFileSync(path, "utf8") + JSON.stringify({
    schema: "operator-task-journal-v2", rev: events.length + 1, kind: "budget_reserved",
    task_id: state.task_id, budget: { host_task: state } }) + "\n");
}

function fixture(t, overrides = {}, taskId = TASK, directory, record) {
  const dir = directory ?? mkdtempSync(join(tmpdir(), "operator-host-hook-"));
  if (directory) mkdirSync(dir, { mode: 0o700 });
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const policy = { schema: "operator-host-task-budget-v1", contract_hash: CONTRACT,
    limits: { wall_clock_s: 60, max_verifications: 6, final_reserve: 1,
      max_model_calls: 3, max_output_tokens_per_call: 64,
      total_output_token_reservations: 192, ...overrides }, required_case_ids: ["case"] };
  const bytes = canonical(policy);
  writeFileSync(join(dir, "host-task-policy.json"), bytes + "\n", { mode: 0o400 });
  const started = Date.now() / 1000;
  // 真实目录里一定有 run.json（Python 每次 prepare 都写，并带 tool_version）。
  // 夹具照抄这一条，否则「绑定期握手」测的就是一个不存在的形状。
  writeFileSync(join(dir, "run.json"), JSON.stringify({ tool: "operator_prepare",
    tool_version: MANIFEST.tool_version, task_id: taskId, contract_hash: CONTRACT,
    created_at: started, ...(record ?? {}) }));
  const hostState = {
    schema: policy.schema, task_id: taskId, contract_hash: CONTRACT,
    policy_hash: hash(bytes), started_epoch: started, started_monotonic: 0,
    max_elapsed_s: 0, records: [],
  };
  seedBudget(dir, hostState);
  const body = { ok: true, workflow: "host", run_dir: dir, contract_hash: CONTRACT,
    host_task: { task_id: taskId, contract_hash: CONTRACT, run_dir: dir,
      remaining_s: policy.limits.wall_clock_s,
      deadline_epoch: started + policy.limits.wall_clock_s } };
  return { dir, body,
    ledger: () => new HostModelLedger(dir, { taskId, contractHash: CONTRACT }),
    state: () => JSON.parse(readFileSync(join(dir, MODEL_BUDGET_FILE), "utf8")) };
}

function fakeHost({ events = [], inheritedEventCount = 0, sessionId = "session-1", header = {},
  observeErrors = [] } = {}) {
  const handlers = new Map();
  const guards = [];
  let currentController;
  const agent = { session: { id: sessionId }, status: "idle", cancel: () => currentController?.abort() };
  const errors = [];
  let observed = 0, disposed = 0;
  const ctx = {
    on(name, callback) {
      const list = handlers.get(name) ?? [];
      list.push(callback); handlers.set(name, list);
      return () => list.splice(list.indexOf(callback), 1);
    },
    tools: { guard(callback) { guards.push(callback); return () => guards.splice(guards.indexOf(callback), 1); } },
    logger: { error: value => errors.push(value), warn: value => errors.push(value) },
    sessionQuery: { async observeSession(id) {
      assert.equal(id, sessionId); observed += 1;
      if (observeErrors.length) throw observeErrors.shift();
      return { events, inheritedEventCount, header, [Symbol.dispose]() { disposed += 1; } };
    } },
  };
  const dispose = installHostModelBudget(ctx, {});
  const emit = (name, ...args) => (handlers.get(name) ?? []).map(handler => handler(...args));
  let seq = Math.max(0, ...events.map(event => event.seq ?? 0));
  let ready;
  const restoreReady = () => {
    ready = Promise.all(emit("agent/created", { agent, signal: new AbortController().signal }));
    ready.catch(() => {});
    return ready;
  };
  restoreReady();
  const native = event => {
    const value = { ...event, seq: ++seq };
    events.push(value);
    emit("session/event", agent.session, value);
    return value;
  };
  const emitTool = async (body, name = "operator_prepare", { isError = false } = {}) => {
    await ready;
    if (!events.some(event => event.type === "turn/start")) native({ type: "turn/start", data: { turn: 1 } });
    const callId = "call-" + events.length;
    const content = [{ type: "text", text: JSON.stringify(body) }];
    native({ type: "tool/call", data: { callId, name: PREFIX + name, arguments: JSON.stringify({ run_dir: body.run_dir }) } });
    emit("tools/result", { name: PREFIX + name, callId, agent, arguments: { run_dir: body.run_dir } },
      { isError, value: { content }, content });
    native({ type: "tool/result", data: { message: { role: "tool", toolCallId: callId,
      source: { kind: "tool", callId }, isError, content } } });
  };
  const request = async (base = {}, controller = new AbortController()) => {
    await ready;
    currentController = controller;
    let next = async () => ({ provider: "fixture", model: "model", maxTokens: 1000, ...base });
    for (const handler of [...(handlers.get("agent/request") ?? [])].reverse()) {
      const rest = next;
      next = () => handler({ agent, signal: controller.signal, turn: 1, step: 1 }, rest);
    }
    return { ...await next(), sessionId, signal: controller.signal };
  };
  const stream = (options, provider) => {
    let next = provider;
    for (const handler of [...(handlers.get("llm/stream") ?? [])].reverse()) {
      const rest = next;
      next = () => handler(options, rest);
    }
    return next();
  };
  const dispatch = async (provider, base, controller) => {
    const options = await request(base, controller);
    for await (const _chunk of stream(options, provider)) { /* exercise iterator to completion */ }
    return options;
  };
  const newTask = async (runDir, { source = "user", nativeCommand = true } = {}) => {
    await ready;
    const commandId = "command-" + (events.length + 1);
    if (nativeCommand) native({ type: "command/run", data: { commandId, name: "op",
      args: "new" + (runDir ? " " + runDir : ""), source: { kind: source } } });
    try {
      const result = await dispose.newTask({ agent, commandId, runDir, signal: new AbortController().signal });
      native({ type: "command/done", data: { commandId, kind: "success", text: result } });
      return result;
    } catch (error) {
      if (nativeCommand) native({ type: "command/done", data: { commandId, kind: "error", text: error.message } });
      throw error;
    }
  };
  return { agent, ctx, events, errors, emit, emitTool, request, stream, dispatch, dispose, native, newTask,
    get ready() { return ready; }, restore: restoreReady,
    guard: (name, arguments_ = {}, callId) => guards.map(guard => guard({ name, arguments: arguments_, agent, callId })).find(Boolean),
    observations: () => ({ observed, disposed }) };
}

function provider(usage = { inputTokens: 5, outputTokens: 2, totalTokens: 7 }) {
  let dispatched = 0;
  const next = async function* () {
    dispatched += 1;
    if (usage) yield { type: "usage", usage };
    yield { type: "finish", reason: { kind: "stop" } };
  };
  return { next, count: () => dispatched };
}

test("successful prepare binds real durable credit, clamps native requests and settles API usage", async t => {
  const task = fixture(t);
  const host = fakeHost(); t.after(host.dispose);
  const upstream = provider();
  await host.dispatch(upstream.next); // preparation dispatch is not part of this task
  await host.emitTool(task.body);
  assert.equal(task.ledger().summary().calls_reserved, 0);
  const options = await host.dispatch(upstream.next);
  assert.equal(options.maxTokens, 64);
  assert.equal(upstream.count(), 2);
  const state = task.ledger().summary();
  assert.equal(state.calls_reserved, 1);
  assert.equal(state.output_tokens_reserved, 64);
  assert.equal(state.records[0].status, "answered");
  assert.equal(state.api_usage_known_calls, 1);
  assert.deepEqual(host.observations(), { observed: 1, disposed: 1 });
});

test("exhausted call count stops before invoking provider next", async t => {
  const task = fixture(t, { max_model_calls: 1 });
  const host = fakeHost(); t.after(host.dispose); await host.emitTool(task.body);
  const upstream = provider();
  await host.dispatch(upstream.next);
  await assert.rejects(() => host.dispatch(upstream.next), error => error.code === "host_model_call_budget");
  assert.equal(upstream.count(), 1);
  assert.equal(task.state().records.length, 1);
});

test("total output reservations shrink the next request then stop without refunds", async t => {
  const task = fixture(t, { total_output_token_reservations: 96 });
  const host = fakeHost(); t.after(host.dispose); await host.emitTool(task.body);
  const upstream = provider({ inputTokens: 1, outputTokens: 1, totalTokens: 2 });
  assert.equal((await host.dispatch(upstream.next)).maxTokens, 64);
  assert.equal((await host.dispatch(upstream.next)).maxTokens, 32);
  await assert.rejects(() => host.dispatch(upstream.next), error => error.code === "host_model_token_budget");
  assert.equal(upstream.count(), 2);
  assert.equal(task.ledger().summary().output_tokens_reserved, 96);
});

test("a later middleware cannot raise the actual output cap past frozen policy", async t => {
  const task = fixture(t);
  const host = fakeHost(); t.after(host.dispose); await host.emitTool(task.body);
  const options = await host.request();
  const upstream = provider();
  await assert.rejects(async () => {
    for await (const _ of host.stream({ ...options, maxTokens: 65 }, upstream.next)) { /* rejected */ }
  }, error => error.code === "host_model_output_limit");
  assert.equal(upstream.count(), 0);
  assert.equal(task.ledger().summary().calls_reserved, 0);
});

test("provider failure and client cancellation each consume their own full reservation", async t => {
  const task = fixture(t, { max_model_calls: 2, total_output_token_reservations: 128 });
  const host = fakeHost(); t.after(host.dispose); await host.emitTool(task.body);
  await assert.rejects(() => host.dispatch(async function* () { throw new Error("provider unavailable"); }), /provider unavailable/);
  const controller = new AbortController();
  await host.dispatch(async function* () {
    controller.abort();
    yield { type: "finish", reason: { kind: "aborted" } };
  }, undefined, controller);
  const summary = task.ledger().summary();
  assert.deepEqual(summary.records.map(record => record.status), ["failed", "cancelled"]);
  assert.equal(summary.output_tokens_reserved, 128);
  assert.equal(summary.api_usage_unknown_calls, 2);
});

test("native tool-call completion is answered while output truncation remains failed and charged", async t => {
  const task = fixture(t);
  const host = fakeHost(); t.after(host.dispose); await host.emitTool(task.body);
  for (const kind of ["tool-calls", "max-tokens"]) {
    await host.dispatch(async function* () {
      yield { type: "usage", usage: { inputTokens: 8, outputTokens: 3, totalTokens: 11 } };
      yield { type: "finish", reason: { kind } };
    });
  }
  const summary = task.ledger().summary();
  assert.deepEqual(summary.records.map(record => record.status), ["answered", "failed"]);
  assert.equal(summary.calls_reserved, 2);
  assert.equal(summary.output_tokens_reserved, 128);
  assert.equal(summary.api_usage_known_calls, 2);
});

test("bound tasks reject new directories and alternate model tools, keeping operator status available", async t => {
  const task = fixture(t);
  const host = fakeHost(); t.after(host.dispose); await host.emitTool(task.body);
  assert.match(host.guard(PREFIX + "operator_prepare", { run_dir: join(task.dir, "refill") }), /当前任务目录/);
  for (const name of ["subagent", "renamed-subagent", "run_code", "shell", "workflow"]) {
    assert.match(host.guard(name), /only its operator tools/);
  }
  assert.equal(host.guard(PREFIX + "operator_status", { run_dir: task.dir }), undefined);
  assert.equal(host.guard(PREFIX + "operator_cancel", { run_dir: task.dir, invocation_id: "a".repeat(32) }), undefined);
});

test("training repro is a standalone task: it needs its own new directory, not the bound one", async t => {
  // 训练复现自己开一个新任务目录（Python 侧要求 run_dir 不存在），而活跃算子任务
  // 要求沿用当前任务目录 —— 两条不能同时满足。这不是缺陷，是边界：训练复现不该
  // 挂在正在跑的算子任务上。守卫必须把它挡在活跃任务外，并指明下一步。
  const task = fixture(t);
  const host = fakeHost(); t.after(host.dispose); await host.emitTool(task.body);
  const name = PREFIX + "operator_training_repro_export";
  const args = { run_dir: join(task.dir, "training"), snapshot: "/tmp/s.json", defect_file: "/tmp/d.py" };
  assert.match(host.guard(name, args), /当前任务目录/);
  assert.match(host.guard(name, args), /\/op new/);
});

test("the guard compares directories, not their spelling: a symlinked path is the bound directory", async t => {
  // Python 回执里的 run_dir 是 `Path(...).resolve()` 出来的（解析符号链接）。模型用
  // 软链写法给出**同一个**目录时，字面量比较会把它判成别的目录 → 守卫误挡当前任务目录。
  const task = fixture(t);
  const host = fakeHost(); t.after(host.dispose); await host.emitTool(task.body);
  const alias = join(task.dir, "alias");
  symlinkSync(task.dir, alias, "dir");
  assert.equal(host.guard(PREFIX + "operator_context", { run_dir: alias }), undefined);
  assert.match(host.guard(PREFIX + "operator_context", { run_dir: join(task.dir, "other") }), /当前任务目录/);
});

test("development tools require a binding to the task's model credit", async t => {
  const task = fixture(t);
  const host = fakeHost(); t.after(host.dispose); await host.ready;
  const names = ["operator_context", "operator_verify", "operator_repro_observe", "operator_repro_export"];
  for (const name of names) {
    assert.equal(typeof host.guard(PREFIX + name, { run_dir: task.dir }), "string");
  }
  assert.equal(host.guard(PREFIX + "operator_prepare", { run_dir: task.dir }), undefined);
  assert.equal(host.guard(PREFIX + "operator_resume", { run_dir: task.dir }), undefined);
  await host.emitTool(task.body);
  for (const name of names) {
    assert.equal(host.guard(PREFIX + name, { run_dir: task.dir }), undefined);
    assert.match(host.guard(PREFIX + name, { run_dir: task.dir + "-other" }), /当前任务目录/);
  }
});

test("a fresh plugin restores successful durable binding without resetting counters", async t => {
  const task = fixture(t, { max_model_calls: 1 });
  const first = fakeHost(); await first.emitTool(task.body);
  await first.dispatch(provider().next);
  first.dispose();
  const restored = fakeHost({ events: structuredClone(first.events) }); t.after(restored.dispose);
  await Promise.all(restored.emit("agent/created", { agent: restored.agent, signal: new AbortController().signal }));
  const upstream = provider();
  await assert.rejects(() => restored.dispatch(upstream.next), error => error.code === "host_model_call_budget");
  assert.equal(upstream.count(), 0);
  assert.equal(task.ledger().summary().calls_reserved, 1);
});

test("a backward wall-clock change cannot renew the main model deadline", async t => {
  const task = fixture(t);
  const host = fakeHost(); t.after(host.dispose); await host.emitTool(task.body);
  const wall = Date.now();
  const monotonic = process.hrtime.bigint();
  t.mock.method(Date, "now", () => wall - 60_000);
  t.mock.method(process.hrtime, "bigint", () => monotonic + 61_000_000_000n);
  const upstream = provider();
  await assert.rejects(() => host.dispatch(upstream.next), error => error.code === "host_task_deadline");
  assert.equal(upstream.count(), 0);
  assert.equal(task.ledger().summary().calls_reserved, 0);
  assert.equal(host.guard(PREFIX + "operator_status", { run_dir: task.dir }), undefined);
  assert.equal(host.guard(PREFIX + "operator_cancel", { run_dir: task.dir, invocation_id: "a".repeat(32) }), undefined);
});

test("a backward wall-clock change cannot postpone cancellation of an in-flight main model", async t => {
  const task = fixture(t);
  const host = fakeHost(); t.after(host.dispose); await host.emitTool(task.body);
  const wall = Date.now();
  t.mock.method(Date, "now", () => wall - 60_000);
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const controller = new AbortController();
  const options = await host.request({}, controller);
  const stream = host.stream(options, async function* () {
    await new Promise(resolve => controller.signal.addEventListener("abort", resolve, { once: true }));
    yield { type: "finish", reason: { kind: "aborted" } };
  })[Symbol.asyncIterator]();
  const first = stream.next();
  t.mock.timers.tick(60_001);
  assert.equal(controller.signal.aborted, true, "deadline must retain its original elapsed-time limit");
  await first;
  await stream.next();
  const summary = task.ledger().summary();
  assert.equal(summary.records[0].status, "cancelled");
  assert.equal(summary.output_tokens_reserved, 64);
});

test("durable restoration cannot restart the deadline from an old prepare transcript", async t => {
  const task = fixture(t);
  const first = fakeHost(); await first.emitTool(task.body); first.dispose();
  const wall = Date.now();
  const monotonic = process.hrtime.bigint();
  t.mock.method(Date, "now", () => wall - 60_000);
  t.mock.method(process.hrtime, "bigint", () => monotonic + 61_000_000_000n);
  const restored = fakeHost({ events: structuredClone(first.events) }); t.after(restored.dispose);
  const upstream = provider();
  await assert.rejects(() => restored.dispatch(upstream.next), error => error.code === "host_task_deadline");
  assert.equal(upstream.count(), 0);
  assert.equal(task.ledger().summary().calls_reserved, 0);
});

test("an observed exhausted wall clock cannot gain time when the clock returns or the session restarts", async t => {
  const task = fixture(t);
  const first = fakeHost(); t.after(first.dispose); await first.emitTool(task.body);
  const initial = Date.now();
  let wall = initial + 61_000;
  t.mock.method(Date, "now", () => wall);
  const upstream = provider();
  await assert.rejects(() => first.dispatch(upstream.next), error => error.code === "host_task_deadline");
  wall = initial;
  await assert.rejects(() => first.dispatch(upstream.next), error => error.code === "host_task_deadline");
  const restored = fakeHost({ events: structuredClone(first.events) }); t.after(restored.dispose);
  await assert.rejects(() => restored.dispatch(upstream.next), error => error.code === "host_task_deadline");
  assert.equal(upstream.count(), 0);
});

test("fork-inherited prepare events do not become the child's own task binding", async t => {
  const task = fixture(t);
  const parent = fakeHost(); await parent.emitTool(task.body); parent.dispose();
  const child = fakeHost({ events: structuredClone(parent.events), inheritedEventCount: parent.events.length,
    sessionId: "fork-child" }); t.after(child.dispose);
  await Promise.all(child.emit("agent/created", { agent: child.agent, signal: new AbortController().signal }));
  assert.equal(recoverHostBinding(child.events, child.events.length), undefined);
  assert.equal(typeof child.guard(PREFIX + "operator_verify", { run_dir: task.dir }), "string");
  assert.equal(task.ledger().summary().lease.session_id, "session-1");
});

test("delegated and forked sessions cannot create or resume a task under a fresh uncounted lease", async t => {
  const task = fixture(t);
  for (const [index, header] of [{ origin: "subagent" }, { origin: "fork", parentSession: "parent" }].entries()) {
    const child = fakeHost({ sessionId: "child-" + index, header }); t.after(child.dispose);
    await Promise.all(child.emit("agent/created", { agent: child.agent, signal: new AbortController().signal }));
    for (const name of ["operator_prepare", "operator_resume", "operator_context", "operator_verify"]) {
      assert.match(child.guard(PREFIX + name, { run_dir: task.dir }), /仅支持主会话/);
    }
    assert.equal(child.guard(PREFIX + "operator_status", { run_dir: task.dir }), undefined);
  }
});

test("a transient session observation failure can be retried before binding", async t => {
  const submitted = journalStub(t);
  const task = fixture(t);
  const host = fakeHost({ observeErrors: [new Error("temporary observe failure")] });
  t.after(host.dispose);
  await assert.rejects(() => host.request(), /temporary observe failure/);
  await host.restore();
  await host.emitTool(task.body);
  await host.dispatch(provider().next);
  await drainJournal();
  assert.equal(host.observations().observed, 2);
  const settled = submitted("budget_settled").pop();
  assert.ok(settled, JSON.stringify({ submitted: ["budget_reserved", "budget_settled"].flatMap(submitted), errors: host.errors }));
  assert.equal(settled.budget.model.records.length, 1);
});

test("binding failure blocks later native dispatch instead of observer errors being ignored", async t => {
  const task = fixture(t);
  const host = fakeHost(); t.after(host.dispose);
  await host.emitTool({ ...task.body, host_task: { ...task.body.host_task, task_id: "c".repeat(32) } });
  const upstream = provider();
  await assert.rejects(() => host.dispatch(upstream.next), /host_model_binding/);
  assert.equal(upstream.count(), 0);
  assert.ok(host.errors.length > 0);
});

test("unreadable successful host preparation fails closed before another model dispatch", async t => {
  const host = fakeHost(); t.after(host.dispose); await host.ready;
  host.emit("tools/result", { name: PREFIX + "operator_prepare", agent: host.agent },
    { isError: false, value: { content: [{ type: "text", text: "not the host task result" }] } });
  const upstream = provider();
  await assert.rejects(() => host.dispatch(upstream.next), /host_model/);
  assert.equal(upstream.count(), 0);
});

test("unreadable successful binding remains blocked after durable session restoration", async t => {
  for (const name of ["operator_prepare", "operator_resume"]) {
    const events = [
      { type: "tool/call", data: { callId: "broken-bind", name: PREFIX + name } },
      { type: "tool/result", data: { message: { toolCallId: "broken-bind", isError: false,
        content: [{ type: "text", text: "not the host task result" }] } } },
    ];
    const restored = fakeHost({ events }); t.after(restored.dispose);
    const upstream = provider();
    await assert.rejects(() => restored.dispatch(upstream.next), /host_model/);
    assert.equal(upstream.count(), 0);
    assert.deepEqual(restored.observations(), { observed: 1, disposed: 1 });
  }
});

test("legacy relay auxiliary requests remain outside the native main-task counter", async t => {
  const task = fixture(t);
  const host = fakeHost(); t.after(host.dispose); await host.emitTool(task.body);
  const upstream = provider();
  for await (const _ of host.stream({ sessionId: host.agent.session.id,
    purpose: "operator-delegation", signal: new AbortController().signal,
    provider: "fixture", model: "model", maxTokens: 64 }, upstream.next)) { /* legacy adapter */ }
  assert.equal(upstream.count(), 1);
  assert.equal(task.ledger().summary().calls_reserved, 0);
});

test("final summary remains charged until turn/end; discussion then leaves the old journal byte-identical", async t => {
  const task = fixture(t);
  const host = fakeHost(); t.after(host.dispose); await host.emitTool(task.body);
  await host.dispatch(provider().next);
  await host.emitTool({ ...task.body, host_task: { ...task.body.host_task, terminal: true, phase: "final_complete" } }, "operator_verify");
  await host.dispatch(provider().next); // original turn's final summary
  assert.equal(task.state().records.length, 2);
  host.native({ type: "turn/end", data: { turn: 1, reason: { kind: "completed" } } });
  const original = readFileSync(join(task.dir, MODEL_BUDGET_FILE), "utf8");
  host.native({ type: "turn/start", data: { turn: 2 } });
  await host.dispatch(provider().next);
  assert.equal(readFileSync(join(task.dir, MODEL_BUDGET_FILE), "utf8"), original);
  assert.match(host.guard(PREFIX + "operator_verify", { run_dir: task.dir }), /讨论模式/);
  assert.match(host.guard(PREFIX + "operator_prepare", { run_dir: task.dir + "-other" }), /op new/);
  await host.emitTool(task.body, "operator_resume");
  await host.dispatch(provider().next);
  assert.equal(readFileSync(join(task.dir, MODEL_BUDGET_FILE), "utf8"), original, "read-only resume cannot reactivate execution");
});

// 顺延封账（2026-12-07）：契约声明了框架验收时，终评完成**不是**终态 —— 设计里的链把
// 最后一步排在终评之后。封账看的是预算快照里的 `terminal` / `terminal_deferred`
// （`readHostTask` 从账本读），所以夹具要改的是账本里那份快照。
//
// 这里钉宿主侧的两条：快照说「顺延」⇒ 不封账；快照回到终态 ⇒ 封账。
// 产生那份快照的判据在 Python 侧（`tests/unit/host/test_deferred_closure.py`）。
const FINAL_RECORD = [{ purpose: "final", status: "completed" }];

function finishFinal(task, host, { terminal, deferred }) {
  return (async () => {
    await host.emitTool(task.body);
    await host.dispatch(provider().next);
    patchBudget(task.dir, state => {
      state.records = FINAL_RECORD; state.phase = "final_complete";
      state.terminal = terminal; state.terminal_deferred = deferred;
    });
    host.native({ type: "turn/end", data: { turn: 1, reason: { kind: "completed" } } });
  })();
}

test("a task still owing its framework acceptance is not closed", async t => {
  const task = fixture(t);
  const host = fakeHost(); t.after(host.dispose);
  await finishFinal(task, host, { terminal: false, deferred: "framework_accept_pending" });
  host.native({ type: "turn/start", data: { turn: 2 } });
  await host.dispatch(provider().next);

  assert.equal(host.guard(PREFIX + "operator_framework_accept", { run_dir: task.dir }), undefined,
    "顺延期间框架验收必须还能调 —— 这一步本来就是在等它");
  assert.equal(host.guard(PREFIX + "operator_verify", { run_dir: task.dir }), undefined,
    "没封账，相位就该还在 active");
});

test("the same task closes once the snapshot says the chain is done", async t => {
  const task = fixture(t);
  const host = fakeHost(); t.after(host.dispose);
  await finishFinal(task, host, { terminal: true, deferred: null });
  host.native({ type: "turn/start", data: { turn: 2 } });
  await host.dispatch(provider().next);

  assert.match(host.guard(PREFIX + "operator_verify", { run_dir: task.dir }), /讨论模式/,
    "快照说终态了就该封账，别再让任务挂着");
});

test("discussion mode releases the workspace tools and still holds the budget-spending ones", async t => {
  // 这条钉的是 2026-12-07 的实况：任务一封账，会话连同 read/grep/bash/edit/write 一起被锁死，
  // 于是「把回执写进设计文档、跑一遍测试、读证据目录」这些**不收算子预算**的事全都做不了。
  // 讨论态该拦的只有会花预算的两类：算子工具（除只读）与派发工具。
  const task = fixture(t);
  const host = fakeHost(); t.after(host.dispose); await host.emitTool(task.body);
  await host.dispatch(provider().next);
  await host.emitTool({ ...task.body, host_task: { ...task.body.host_task, terminal: true, phase: "final_complete" } }, "operator_verify");
  await host.dispatch(provider().next);

  // 绑定期内，同一批工作区工具仍是拦的 —— 这一半不能被上面的放宽带走。
  for (const name of ["read", "grep", "bash", "edit", "write"]) {
    assert.match(host.guard(name, {}), /only its operator tools/, `${name} 在任务执行期仍该拦`);
  }

  host.native({ type: "turn/end", data: { turn: 1, reason: { kind: "completed" } } });
  host.native({ type: "turn/start", data: { turn: 2 } });
  await host.dispatch(provider().next);

  for (const name of ["read", "grep", "bash", "edit", "write"]) {
    assert.equal(host.guard(name, {}), undefined, `${name} 在讨论态应放行`);
  }
  // 只读的算子工具照常可用（查状态、读回执、起草声明）。
  for (const name of ["operator_status", "operator_capabilities", "operator_framework_accept", "operator_normalize"]) {
    assert.equal(host.guard(PREFIX + name, { run_dir: task.dir }), undefined, `${name} 是只读，讨论态可用`);
  }
  // 花预算的算子工具仍然拦：verify 会开一轮验证，cancel 之外的写操作会改任务账本。
  for (const name of ["operator_verify", "operator_cancel", "operator_prepare", "operator_run"]) {
    assert.match(host.guard(PREFIX + name, { run_dir: task.dir + "-elsewhere" }), /讨论模式|op new|全新/,
      `${name} 在讨论态应拦`);
  }
  // 派发工具一律拦：子代理带自己的预算开任务，主会话账本管不住。
  for (const name of ["subagent", "subagent_fork", "workflow"]) {
    assert.match(host.guard(name, {}), /不派发子代理/, `${name} 在讨论态应拦`);
  }
});

test("a budget stop ends execution scope; the next turn can discuss but not verify", async t => {
  const task = fixture(t, { max_model_calls: 1 });
  const host = fakeHost(); t.after(host.dispose); await host.emitTool(task.body);
  await host.dispatch(provider().next);
  await assert.rejects(() => host.dispatch(provider().next), /本任务已停止.*|Task model calls exhausted/s);
  host.native({ type: "turn/end", data: { turn: 1, reason: { kind: "error" } } });
  const original = readFileSync(join(task.dir, MODEL_BUDGET_FILE), "utf8");
  host.native({ type: "turn/start", data: { turn: 2 } });
  await host.dispatch(provider().next);
  assert.equal(readFileSync(join(task.dir, MODEL_BUDGET_FILE), "utf8"), original);
  assert.match(host.guard(PREFIX + "operator_verify", { run_dir: task.dir }), /讨论模式/);
});

test("only a native user command permits a fresh task, preserving the previous task", async t => {
  const a = fixture(t), fresh = join(a.dir, "fresh-task");
  const host = fakeHost(); t.after(host.dispose); await host.emitTool(a.body);
  await host.dispatch(provider().next);
  host.native({ type: "turn/end", data: { turn: 1, reason: { kind: "completed" } } });
  const original = readFileSync(join(a.dir, MODEL_BUDGET_FILE), "utf8");
  await assert.rejects(() => host.newTask(fresh, { source: "tool" }), /原生用户/);
  await assert.rejects(() => host.newTask(fresh, { nativeCommand: false }), /原生用户/);
  await host.newTask(fresh);
  assert.match(host.guard(PREFIX + "operator_prepare", { run_dir: a.dir }), /目录|旧任务/);
  assert.equal(host.guard(PREFIX + "operator_prepare", { run_dir: fresh }), undefined);
  host.native({ type: "turn/start", data: { turn: 2 } });
  const b = fixture(t, {}, "b".repeat(32), fresh);
  await host.emitTool(b.body);
  await host.dispatch(provider().next);
  assert.equal(b.state().records.length, 1);
  assert.equal(readFileSync(join(a.dir, MODEL_BUDGET_FILE), "utf8"), original);
});

test("new task refuses a running turn, unfinished model record, and unknown verification owner", async t => {
  const task = fixture(t);
  const host = fakeHost(); t.after(host.dispose); await host.emitTool(task.body);
  host.agent.status = "running";
  await assert.rejects(() => host.newTask(), /仍在运行/);
  host.agent.status = "idle";
  const ledger = task.ledger(), state = ledger.summary();
  const reservation = ledger.reserve(host.agent.session.id, state.lease.id,
    { requestId: "unfinished", maxTokens: 32, provider: "fixture", model: "model" });
  await assert.rejects(() => host.newTask(), /未结算模型|未清理/);
  ledger.finish(host.agent.session.id, state.lease.id, reservation.id, { status: "cancelled" });
  patchBudget(task.dir, state => {
    state.records.push({ status: "reserved", owner_invocation_id: "f".repeat(32) });
  });
  await assert.rejects(() => host.newTask(), /未清理/);
  assert.equal(task.state().records.length, 1);
  assert.equal(task.state().records[0].status, "cancelled");
});

test("new task cannot abandon an unconfirmed prepare across process restart", async t => {
  const events = [
    { type: "turn/start", data: { turn: 1 } },
    { type: "tool/call", data: { callId: "interrupted-prepare", name: PREFIX + "operator_prepare",
      arguments: JSON.stringify({ run_dir: "/tmp/interrupted-operator-task" }) } },
  ];
  const restored = fakeHost({ events }); t.after(restored.dispose);
  await assert.rejects(() => restored.newTask("/tmp/different-operator-task"), /结果尚未确认/);
  assert.match(restored.guard(PREFIX + "operator_prepare", { run_dir: "/tmp/different-operator-task" }), /绑定目标目录/);
});

test("initial and manual entries reject a second unresolved prepare but admit their current call and failed retry", async t => {
  const root = fixture(t);
  for (const manual of [false, true]) {
    const host = fakeHost(); t.after(host.dispose); await host.ready;
    const run = join(root.dir, manual ? "manual-entry" : "initial-entry");
    if (manual) await host.newTask(run);
    host.native({ type: "turn/start", data: { turn: 1 } });
    const call = callId => ({ type: "tool/call", data: { callId, name: PREFIX + "operator_prepare", arguments: { run_dir: run } } });
    const failed = callId => ({ type: "tool/result", data: { message: { role: "tool", toolCallId: callId, isError: true, content: [] } } });
    host.native(call("first"));
    assert.equal(host.guard(PREFIX + "operator_prepare", { run_dir: run }, "first"), undefined,
      "native tool/call may be recorded before its own guard runs");
    assert.match(host.guard(PREFIX + "operator_resume", { run_dir: run }, "first"), /尚未确认/);
    assert.match(host.guard(PREFIX + "operator_prepare", { run_dir: run }, "parallel"), /尚未确认/);
    host.native(call("parallel"));
    assert.match(host.guard(PREFIX + "operator_prepare", { run_dir: run }, "parallel"), /尚未确认/);
    host.native(failed("parallel"));
    assert.match(host.guard(PREFIX + "operator_prepare", { run_dir: run }, "another"), /尚未确认/);
    host.native(failed("first"));
    host.native(call("retry"));
    assert.equal(host.guard(PREFIX + "operator_prepare", { run_dir: run }, "retry"), undefined);
    assert.match(host.guard(PREFIX + "operator_prepare", { run_dir: run + "-other" }, "retry"), /绑定目标目录/);
  }
});

test("a pending automatic prepare cannot make a read-only resume bind model credit", async t => {
  const a = fixture(t), host = fakeHost(); t.after(host.dispose);
  await host.emitTool(a.body);
  await host.emitTool({ ...a.body, host_task: { ...a.body.host_task, terminal: true } }, "operator_verify");
  host.native({ type: "turn/end", data: { turn: 1 } });
  host.native({ type: "turn/start", data: { turn: 2 } });
  host.native({ type: "user/message", data: { role: "user", source: { kind: "user" } } });
  const run = join(a.dir, "next-task"), callId = "automatic-prepare";
  host.native({ type: "tool/call", data: { callId, name: PREFIX + "operator_prepare", arguments: { run_dir: run } } });
  assert.equal(host.guard(PREFIX + "operator_prepare", { run_dir: run }, callId), undefined);
  const original = readFileSync(join(a.dir, MODEL_BUDGET_FILE), "utf8");
  await host.emitTool(a.body, "operator_resume");
  const result = body => ({ isError: false, value: { content: [{ type: "text", text: JSON.stringify(body) }] } });
  host.emit("tools/result", { name: PREFIX + "operator_resume", callId, agent: host.agent }, result(a.body));
  assert.equal(readFileSync(join(a.dir, MODEL_BUDGET_FILE), "utf8"), original,
    "read-only resume remains read-only while a different binding is pending");
  const b = fixture(t, {}, "b".repeat(32), run);
  host.emit("tools/result", { name: PREFIX + "operator_prepare", callId, agent: host.agent }, result(b.body));
  host.native({ type: "tool/result", data: { message: { role: "tool", toolCallId: callId,
    isError: false, content: result(b.body).value.content } } });
  await host.dispatch(provider().next);
  assert.equal(b.state().records.length, 1, "the matching result still binds synchronously before dispatch");
  assert.equal(readFileSync(join(a.dir, MODEL_BUDGET_FILE), "utf8"), original);
});

test("an unrelated successful result cannot bind an initial or manual pending entry before native replay", async t => {
  for (const { manual, pendingName, resultCallId } of [
    { manual: false, pendingName: "operator_prepare", resultCallId: "unrelated" },
    { manual: false, pendingName: "operator_resume", resultCallId: "pending" },
    { manual: true, pendingName: "operator_prepare", resultCallId: "unrelated" },
  ]) {
    const task = fixture(t), host = fakeHost(); t.after(host.dispose); await host.ready;
    if (manual) await host.newTask();
    host.native({ type: "tool/call", data: { callId: "pending", name: PREFIX + pendingName, arguments: { run_dir: task.dir } } });
    host.emit("tools/result", { name: PREFIX + "operator_prepare",
      callId: resultCallId, agent: host.agent },
    { isError: false, value: { content: [{ type: "text", text: JSON.stringify(task.body) }] } });
    assert.equal(existsSync(join(task.dir, MODEL_BUDGET_FILE)), false);
    await assert.rejects(() => host.dispatch(provider().next), /matching authorized pending call/);
  }
});

test("new user turn can automatically prepare a fresh task but cannot refill old credit", async t => {
  const a = fixture(t), host = fakeHost(); t.after(host.dispose);
  await host.emitTool(a.body);
  await host.dispatch(provider().next);
  await host.emitTool({ ...a.body, host_task: { ...a.body.host_task, terminal: true } }, "operator_verify");
  host.native({ type: "turn/end", data: { turn: 1 } });
  const old = readFileSync(join(a.dir, MODEL_BUDGET_FILE), "utf8");
  const fresh = join(a.dir, "automatic-task");
  assert.match(host.guard(PREFIX + "operator_prepare", { run_dir: fresh }), /讨论模式/);
  host.native({ type: "turn/start", data: { turn: 2 } });
  host.native({ type: "user/message", data: { role: "user", source: { kind: "user" } } });
  assert.equal(host.guard(PREFIX + "operator_prepare", { run_dir: fresh }), undefined);
  assert.match(host.guard(PREFIX + "operator_prepare", { run_dir: a.dir }), /全新/);
  const b = fixture(t, {}, "b".repeat(32), fresh);
  await host.emitTool(b.body);
  await host.dispatch(provider().next);
  assert.equal(b.state().records.length, 1);
  assert.equal(readFileSync(join(a.dir, MODEL_BUDGET_FILE), "utf8"), old);
});

function seedCall(dir, invocation, events) {
  const call = join(dir, "tool-calls", invocation);
  mkdirSync(call, { recursive: true, mode: 0o700 });
  writeFileSync(join(call, "launch.json"), JSON.stringify({ invocation_id: invocation, kind: "tool_call" }));
  const path = join(dir, "journal.jsonl");
  const existing = existsSync(path) ? readFileSync(path, "utf8").trim().split("\n").filter(Boolean) : [];
  const rows = existing.some(line => JSON.parse(line).kind === "task_activated") ? [] : [
    { schema: "operator-task-journal-v2", kind: "task_activated", task_id: "a".repeat(32) },
  ];
  rows.push(...events.map(event => ({ schema: "operator-task-journal-v2", task_id: "a".repeat(32),
    job_id: invocation, invocation, operation: "verify", ...event })));
  const appended = rows.map((event, index) => JSON.stringify({
    ...event, rev: existing.length + index + 1 }));
  writeFileSync(path, [...existing, ...appended].join("\n") + "\n");
}

test("a settled tool call lets the closed task release its directory", async t => {
  const task = fixture(t), host = fakeHost(); t.after(host.dispose);
  await host.emitTool(task.body);
  await host.dispatch(provider().next);
  seedCall(task.dir, "c".repeat(32), [
    { kind: "job_queued", pid: process.pid },
    { kind: "job_started", stage: "executing" },
    { kind: "job_finished", outcome: "completed", result: "received",
      cleanup: { worker_reaped: true, status: "reaped" } },
  ]);
  await host.emitTool({ ...task.body, host_task: { ...task.body.host_task, terminal: true } }, "operator_verify");
  host.native({ type: "turn/end", data: { turn: 1, reason: { kind: "completed" } } });
  host.native({ type: "turn/start", data: { turn: 2 } });
  host.native({ type: "user/message", data: { role: "user", source: { kind: "user" } } });
  assert.equal(host.guard(PREFIX + "operator_prepare", { run_dir: join(task.dir, "next") }), undefined,
    "a settled call no longer blocks the next task");
});

test("an in-flight tool call keeps the closed task from releasing its directory", async t => {
  const task = fixture(t), host = fakeHost(); t.after(host.dispose);
  await host.emitTool(task.body);
  await host.dispatch(provider().next);
  seedCall(task.dir, "d".repeat(32), [
    { kind: "job_queued", pid: process.pid },
    { kind: "job_started", stage: "executing" },
  ]);
  await host.emitTool({ ...task.body, host_task: { ...task.body.host_task, terminal: true } }, "operator_verify");
  host.native({ type: "turn/end", data: { turn: 1, reason: { kind: "completed" } } });
  host.native({ type: "turn/start", data: { turn: 2 } });
  host.native({ type: "user/message", data: { role: "user", source: { kind: "user" } } });
  assert.match(host.guard(PREFIX + "operator_prepare", { run_dir: join(task.dir, "next") }),
    /未结算调用|未回收/);
});

/** 一个假 CLI：记下每次 `journal-append` 的 stdin，再回一条成功。 */
function journalStub(t) {
  const dir = mkdtempSync(join(tmpdir(), "journal-calls-"));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const log = join(dir, "calls.jsonl"), script = join(dir, "cli.mjs");
  writeFileSync(script, `
import { appendFileSync } from "node:fs";
const chunks = [];
for await (const chunk of process.stdin) chunks.push(chunk);
appendFileSync(${JSON.stringify(log)}, Buffer.concat(chunks).toString("utf8") + "\\n");
process.stdout.write(JSON.stringify({ ok: true, event: { rev: 1 } }));
`);
  configureJournalRunner({ command: process.execPath, args: [script],
    env: { PATH: process.env.PATH || "" } });
  t.after(() => configureJournalRunner({ command: "operator-agent", args: [],
    env: { PATH: process.env.PATH || "" } }));
  return kind => existsSync(log)
    ? readFileSync(log, "utf8").trim().split("\n").filter(Boolean)
        .map(line => JSON.parse(line)).filter(event => event.kind === kind)
    : [];      // 一次都没调过 CLI ⇒ 没有文件，这正是「不该提交」时的形状
}

test("closing a task submits exactly one task_closed through the Python entry", async t => {
  const task = fixture(t);
  const submitted = journalStub(t);
  const host = fakeHost(); t.after(host.dispose);
  await host.emitTool(task.body);
  await host.dispatch(provider().next);
  await host.emitTool({ ...task.body, host_task: { ...task.body.host_task, terminal: true } }, "operator_verify");
  host.native({ type: "turn/end", data: { turn: 1, reason: { kind: "completed" } } });
  host.native({ type: "turn/start", data: { turn: 2 } });
  await host.dispatch(provider().next);
  await drainJournal();
  const closed = submitted("task_closed");
  assert.equal(closed.length, 1, "封账只提交一次");
  assert.match(closed[0].reason, /^host_closed/);
  assert.ok(["completed", "failed"].includes(closed[0].outcome), closed[0].outcome);
});

test("a directory with no journal fails closed instead of being re-interpreted", async t => {
  // 老目录（账本之前）：预算状态只在旧文件里。宿主**不**去解释它 —— 读不到就拦住，
  // 并且**不调** CLI 提交任何东西。拒绝的 code 要说清是「老目录」，不是「文件不存在」。
  const task = fixture(t);
  rmSync(join(task.dir, "journal.jsonl"));
  writeFileSync(join(task.dir, "host-task.json"), JSON.stringify({ task_id: TASK }));
  const submitted = journalStub(t);
  const host = fakeHost(); t.after(host.dispose);
  await host.emitTool(task.body).catch(() => {});
  await assert.rejects(() => host.dispatch(provider().next), /\[host_task_legacy\]/);
  await drainJournal();
  assert.equal(submitted("task_closed").length, 0);
  assert.equal(submitted("budget_settled").length, 0);
});

test("a task written by another tool generation is refused at bind, naming both versions", async t => {
  // 2026-12-06 的实况：Python 已升到 23，进程内插件还是旧代码，报错落在 lstat 上。
  // 现在两侧版本可以在绑定期对上 —— 对不上就说出两个数字，别让它变成 ENOENT。
  const task = fixture(t, {}, TASK, undefined, { tool_version: MANIFEST.tool_version - 1 });
  const host = fakeHost(); t.after(host.dispose);
  await host.emitTool(task.body).catch(() => {});
  await assert.rejects(() => host.dispatch(provider().next), (error) => {
    assert.match(error.message, /\[host_task_version\]/);
    assert.match(error.message, new RegExp(`tool_version ${MANIFEST.tool_version - 1}`));
    assert.match(error.message, new RegExp(`配对的?是 ${MANIFEST.tool_version}`));
    return true;
  });
  assert.equal(existsSync(join(task.dir, MODEL_BUDGET_FILE)), false, "拒绝发生在建账之前");
});

test("a directory without run.json is refused as the wrong shape", async t => {
  const task = fixture(t);
  rmSync(join(task.dir, "run.json"));
  const host = fakeHost(); t.after(host.dispose);
  await host.emitTool(task.body).catch(() => {});
  await assert.rejects(() => host.dispatch(provider().next), /\[host_task_layout\]/);
});

test("a journal without budget_opened is refused as the wrong generation", async t => {
  const task = fixture(t);
  // 账本存在、但没有预算快照：这是「另一代 Python」的目录，不是「老目录」。
  writeFileSync(join(task.dir, "journal.jsonl"), JSON.stringify({ schema: "operator-task-journal-v2",
    rev: 1, kind: "task_prepared", task_id: TASK }) + "\n");
  const host = fakeHost(); t.after(host.dispose);
  await host.emitTool(task.body).catch(() => {});
  await assert.rejects(() => host.dispatch(provider().next), /\[host_task_ledger\]/);
});

test("each model reservation and settlement lands as a budget snapshot", async t => {
  const task = fixture(t);
  const submitted = journalStub(t);
  const host = fakeHost(); t.after(host.dispose);
  await host.emitTool(task.body);
  await host.dispatch(provider().next);
  await drainJournal();
  const reserved = submitted("budget_reserved"), settled = submitted("budget_settled");
  assert.equal(reserved.length, 1, "一次派发一条预留");
  assert.equal(settled.length, 1, "一次结算一条");
  // 形状是**快照**（与预算事件留给 fold 的合并语义一致），不是增量。
  assert.equal(reserved[0].budget.model.calls_reserved, 1);
  assert.equal(settled[0].budget.model.calls_reserved, 1);
  assert.equal(settled[0].budget.model.records[0].status, "answered");
});

for (const limits of [{ max_model_calls: 3 }, { total_output_token_reservations: 192 },
                      { wall_clock_s: 900 }]) {
  test("search keeps final and reporting credit in the live DSH ledger " + JSON.stringify(limits), async t => {
    const task = fixture(t, { wall_clock_s: 3600, max_model_calls: 6, total_output_token_reservations: 384, ...limits });
    task.body.host_task.search = { mode: "improve_seed" };
    const host = fakeHost(); t.after(host.dispose);
    await host.emitTool(task.body);
    const args = { run_dir: task.dir };
    if (!limits.wall_clock_s) assert.equal(host.guard(PREFIX + "operator_verify", args), undefined);
    await host.dispatch(provider().next);
    for (const tool of ["operator_verify", "operator_profile", "operator_context"]) {
      assert.match(host.guard(PREFIX + tool, args), /终评预留/);
    }
    assert.equal(host.guard(PREFIX + "operator_status", args), undefined);
    assert.equal(host.guard(PREFIX + "operator_verify", { ...args, verification_purpose: "final" }), undefined);
  });
}
