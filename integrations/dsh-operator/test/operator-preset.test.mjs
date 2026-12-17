import assert from "node:assert/strict";
import { test } from "node:test";
import { toolNames } from "../manifest.mjs";
import { recoverHostSession } from "../host-session-lifecycle.mjs";
import { apply, operatorPreset, selectHeadless, verificationStep } from "../operator-preset.mjs";

const tools = toolNames("host_tools");
const run_dir = "/tmp/operator-preset-fixture";
function failure() {
  return { ok: true, verification_purpose: "explore", round: 2, backend: "fake",
    source_hash: "a".repeat(64), contract_hash: "b".repeat(64),
    levels: { L1: true, L2: false }, route: { route: "debug_fix", kind: "numeric" },
    host_task: { task_id: "test", run_dir, contract_hash: "b".repeat(64), can_reserve_exploration: true } };
}

function repair() {
  const { source_hash, contract_hash, levels, host_task } = failure();
  return { ok: true, workflow: "host", run_dir, contract_hash, host_task, evidence: run_dir + "/contexts/id.json",
    context: { phase: "repair", contract_hash,
      authoritative: { execution_backend: { name: "fake" } },
      candidate: { source_hash, source: "omit candidate" },
      feedback: { source_hash, contract_hash, levels, verdicts: [{ level: "L2", passed: false }], hold_reasons: [] },
      diagnosis: { bindings: { source_hash, contract_hash }, state: "supported_hypothesis",
        findings: [{ kind: "test", source_sites: [{ line: 12, role: "load", excerpt: "omit excerpt" }] }] } } };
}

const wire = body => ({ value: { content: [{ type: "text", text: JSON.stringify(body) }] } });
function setup(registered = tools) {
  const hooks = {}, masks = new Set(), calls = [];
  const ctx = { on(event, handler) { hooks[event] = handler; },
    tools: {
      get: name => registered.includes(name),
      schemas: () => registered.map(name => ({ name })),
      presentAs: mode => assert.equal(mode, "native"),
      restrict(filter) { masks.add(filter.allow); return () => masks.delete(filter.allow); },
      async execute(call) { calls.push(call); return wire(repair()); },
    } };
  apply(ctx);
  const controller = new AbortController();
  const exec = { name: "mcp__operator__operator_verify", arguments: { run_dir },
    signal: controller.signal, agent: {}, callId: "v2" };
  const post = (result = wire(failure()), decision = { kind: "accept" }) =>
    hooks["tools/post-execute"](exec, result, async () => decision);
  return { ctx, hooks, masks, calls, controller, exec, post };
}

test("only the complete manifest opens the scoped surface, late discovery and loss included", async () => {
  const available = [];
  const { masks, hooks } = setup(available);
  const request = () => hooks["agent/request"]({ agent: {} }, async () => "dispatch");
  assert.deepEqual([...masks], [[]]);
  await assert.rejects(request(), /工具不完整/);
  available.push(...tools);
  hooks["tools/change"]();
  hooks["tools/change"]();
  assert.deepEqual([...masks], [tools]);
  assert.equal(await request(), "dispatch");
  available.pop();
  await assert.rejects(request(), /工具不完整/);
  available.push("shell");
  await assert.rejects(request(), /工具不完整/);
});

test("headless selection is opt-in and cannot adopt an existing conversation", async () => {
  let created, selected;
  const registry = { defaultId: "standard", async select(agent, id) { selected = id; } };
  const ctx = { on(event, fn) { assert.equal(event, "agent/created"); created = fn; },
    agentPresets: registry, headlessStartup: {} };
  selectHeadless(ctx);
  const request = { agent: { session: { header: {} } } };
  await created(request);
  assert.equal(selected, undefined);
  registry.defaultId = operatorPreset().id;
  ctx.headlessStartup.sessionId = "existing";
  await assert.rejects(created(request), /全新主会话/);
  delete ctx.headlessStartup.sessionId;
  await created(request);
  assert.equal(selected, "operator");
});

test("routing distinguishes repair, infrastructure, measurement, optimization and final gates", () => {
  const failed = failure();
  const slow = { ...failed, levels: { L1: true, L2: true, L3: false }, validity: "valid",
    eligibility: { can_tune: true }, route: { route: "search", kind: "performance" } };
  assert.equal(verificationStep(failed), "repair");
  assert.equal(verificationStep({ ...failed, levels: { L1: false }, route: { route: "fix" } }), "repair");
  assert.equal(verificationStep({ ...failed, route: { kind: "infra", route: "retry" } }), "hold");
  assert.equal(verificationStep({ ...failed, conflict: { action: "hold_for_measurement" } }), "hold");
  assert.equal(verificationStep({ ...failed, host_task: { terminal: true } }), "report");
  assert.equal(verificationStep({ ...failed, verification_purpose: "final" }), "report");
  assert.equal(verificationStep({ ok: true, submitted: true }), "inspect");
  assert.equal(verificationStep({ ...failed, verification_purpose: "final",
    host_task: { terminal_deferred: "framework_accept_pending" } }), "framework");
  assert.equal(verificationStep(slow), "optimize");
  const throughL2 = { ...slow, levels: { L1: true, L2: true }, host_task: {
    can_reserve_exploration: true, can_reserve_final: true, final_recommended: false,
    final_recommendation_reason: "performance_target_not_established" } };
  assert.equal(verificationStep(throughL2), "measure");
  assert.equal(verificationStep({ ...throughL2, host_task: { ...throughL2.host_task,
    final_recommended: true, final_recommendation_reason: "correctness_only" } }), "final");
  for (const validity of ["degraded", "unknown", "uninformative", null]) {
    assert.equal(verificationStep({ ...slow, validity }), "hold");
  }
  assert.equal(verificationStep({ ...slow, eligibility: null }), "hold");
  assert.equal(verificationStep({ ...slow, host_task: {
    can_reserve_final: true, can_reserve_exploration: false } }), "final");
});

test("one repair read shares the agent and round, adds bounded facts and keeps original results", async () => {
  const { calls, post, exec } = setup();
  const result = wire(failure());
  const before = structuredClone(result);
  const decision = await post(result, { kind: "accept", additionalContexts: ["prior"] });
  assert.deepEqual(result, before);
  assert.equal(calls.length, 1);
  assert.equal(calls[0].name, "mcp__operator__operator_context");
  assert.equal(calls[0].agent, exec.agent);
  assert.equal(calls[0].rootCallId, exec.callId);
  assert.deepEqual(calls[0].arguments, { run_dir, phase: "repair", backend: "fake", verification_round: 2 });
  assert.equal(decision.additionalContexts[0], "prior");
  const notice = decision.additionalContexts[1];
  assert.equal(notice.source.kind, "operator-workflow");
  assert.match(notice.content[0].text, /"line":12/);
  assert.doesNotMatch(notice.content[0].text, /omit/);
  assert.ok(notice.content[0].text.length <= 4096);
});

test("binding drift, unreadable or oversized evidence falls back without poisoning verification", async () => {
  const { ctx, post } = setup();
  for (const change of [
    r => { r.host_task.task_id = "other"; },
    r => { r.host_task.run_dir = "/tmp/other"; },
    r => { r.run_dir = "/tmp/other"; },
    r => { r.contract_hash = "other"; },
    r => { r.context.candidate.source_hash = "other"; },
    r => { r.context.feedback.levels.L2 = true; },
    r => { r.context.diagnosis.bindings.source_hash = "other"; },
    r => { r.context.authoritative.execution_backend.name = "ssh"; },
    r => { r.evidence = "x".repeat(5000); },
    () => { throw new Error("read failed"); },
  ]) {
    ctx.tools.execute = async () => { const r = repair(); change(r); return wire(r); };
    const decision = await post();
    assert.equal(decision.kind, "accept");
    assert.match(decision.additionalContexts[0].content[0].text, /自动读取未获得可用摘要/);
  }
  const held = repair();
  held.context.feedback.hold_reasons.push("unknown_reference_or_input_fidelity");
  ctx.tools.execute = async () => wire(held);
  assert.equal((await post()).additionalContexts[0].source.summary, "operator/hold");
});

test("never fetch from blocked, replaced, failed, unrelated or cancelled calls", async () => {
  const { post, calls, exec, controller } = setup();
  for (const decision of [{ kind: "block" }, { kind: "accept", content: [] }, { kind: "accept", value: {} }]) {
    assert.equal(await post(wire(failure()), decision), decision);
  }
  assert.deepEqual(await post({ ...wire(failure()), isError: true }), { kind: "accept" });
  exec.arguments.backend = "ssh";
  assert.match((await post()).additionalContexts[0].content[0].text, /自动读取未获得可用摘要/);
  delete exec.arguments.backend;
  exec.name = "mcp__operator__operator_context";
  assert.deepEqual(await post(), { kind: "accept" });
  exec.name = "mcp__operator__operator_verify";
  controller.abort();
  assert.deepEqual(await post(), { kind: "accept" });
  assert.equal(calls.length, 0);
});

test("a fixed sweep continues by source identity even if a performance hint suggests stopping", async () => {
  const { post, calls } = setup();
  const body = failure();
  body.levels.L2 = true;
  Object.assign(body.host_task, { final_recommended: true,
    candidate_progress: { level: "L2", remaining: 1, next_candidate: { code_file: "02.py" } } });
  assert.equal(verificationStep(body), "sweep");
  assert.match((await post(wire(body))).additionalContexts[0].content[0].text, /next_candidate/);
  assert.equal(calls.length, 0);
  body.host_task.candidate_progress.level = "L3";
  assert.equal(verificationStep(body), "hold");
  body.validity = "valid";
  assert.equal(verificationStep(body), "sweep");
  body.host_task.candidate_progress.remaining = 0;
  body.host_task.can_reserve_final = true;
  assert.equal(verificationStep(body), "final");
});

function measured() {
  const body = failure();
  const metrics = { median_time_ms: 1.2, speedup_vs_baseline: 1.01, measurement_validity: "valid",
    benchmark_contaminated: false };
  Object.assign(body, { levels: { L1: true, L2: true, L3: false }, validity: "valid", passed: false,
    route: { route: "search", kind: "performance" }, eligibility: { can_persist: true },
    verdicts: [
      { level: "L2", passed: true, metrics: { correctness: {
        verdict: "passed", cases_total: 15, cases: [{ verdict: "passed" }] } } },
      { level: "L3", passed: false, metrics },
    ], evidence: run_dir + "/verify-2/result.json" });
  Object.assign(body.host_task, { reserved: 2, remaining_final: 1, baseline: { source: "old source" },
    best_candidate: { round: 1, source_hash: "c".repeat(64), performance: { median_time_ms: 1.1 } },
    candidate_progress: { level: "L3", total: 2, completed: 1, remaining: 1,
      last_completed: { source_hash: body.source_hash, verification_round: body.round },
      next_candidate: { code_file: run_dir + "/02.py", source_hash: "d".repeat(64) } } });
  return body;
}

test("fixed-plan progress keeps current facts, best, budget and next source without hiding L3 misses", async () => {
  const { post, calls } = setup();
  const body = measured(), result = wire(body), original = structuredClone(result);
  const decision = await post(result, { kind: "accept", additionalContexts: ["other"] });
  assert.deepEqual(result, original);
  assert.equal(decision.additionalContexts[0], "other");
  assert.equal(decision.value, undefined);
  const view = JSON.parse(decision.content[0].text);
  assert.equal(view.view, "candidate_progress");
  assert.equal(view.levels.L3, false);
  assert.equal(view.passed, false);
  assert.deepEqual(view.measurement, body.verdicts[1].metrics);
  assert.deepEqual(view.host_task.candidate_progress, body.host_task.candidate_progress);
  assert.equal(view.host_task.best_candidate.median_time_ms, 1.1);
  assert.equal(view.host_task.remaining_final, 1);
  assert.equal(view.evidence, body.evidence);
  assert.equal(view.cases_passed, 15);
  assert.doesNotMatch(decision.content[0].text, /old source/);
  assert.equal(calls.length, 0);
});

test("unconfirmed progress, changed binding, measurement warnings and independent final retain full content", async () => {
  const { post, exec } = setup();
  for (const change of [
    b => { delete b.host_task.candidate_progress; },
    b => { b.host_task.candidate_progress.last_completed.source_hash = "other"; },
    b => { b.host_task.candidate_progress.last_completed.verification_round = 1; },
    b => { b.host_task.contract_hash = "other"; },
    b => { b.host_task.run_dir = "/tmp/other"; },
    b => { b.verification_purpose = "final"; },
    b => { b.submitted = true; },
    b => { b.validity = "degraded"; },
    b => { b.verdicts[0].metrics.correctness.cases[0].verdict = "failed"; },
    b => { b.verdicts[1].metrics.benchmark_contaminated = true; },
    b => { b.verdicts[1].passed = true; },
    b => { b.eligibility.can_persist = false; },
    b => { b.conflict = { present: true }; },
    b => { b.notes = ["warning"]; },
    b => { b.host_task.unfinished = 1; },
  ]) {
    const body = measured();
    change(body);
    assert.equal((await post(wire(body))).content, undefined);
  }
  exec.arguments.backend = "ssh";
  assert.equal((await post(wire(measured()))).content, undefined);
});

test("only the same agent's last successfully summarized repair receipt skips another automatic read", async () => {
  const { ctx, post, calls, exec } = setup();
  const body = { ...failure(), invocation_id: "v2" };
  const read = async () => (await post(wire(body))).additionalContexts[0].content[0].text;
  assert.match(await read(), /已读取/);
  assert.match(await read(), /已处理/);
  assert.equal(calls.length, 1);
  exec.agent = {};
  assert.match(await read(), /已读取/);
  body.round++;
  assert.match(await read(), /已读取/);
  assert.equal(calls.length, 3);
  body.invocation_id = "v3";
  const execute = ctx.tools.execute;
  ctx.tools.execute = async () => { throw Error("timeout"); };
  assert.match(await read(), /未获得/);
  ctx.tools.execute = execute;
  assert.match(await read(), /已读取/);
  assert.equal(calls.length, 4);
});

function generation() {
  const { contract_hash, host_task } = measured();
  Object.assign(host_task, { phase: "awaiting_host", can_reserve_final: false });
  return { ok: true, workflow: "host", run_dir, contract_hash, host_task,
    evidence: run_dir + "/contexts/generate.json",
    context: { phase: "generate", schema: "operator-host-context-v1", context_owner: "host",
      contract_hash, hash: "f".repeat(64), verification_policy: "frozen",
      material_integrity: { complete: true, truncated: false, phase: "generate" },
      authoritative: {
        task: { kernel_type: "matmul", precision: "fp16" },
        contract: { min_speedup: 1.2, required_caps: ["real_device"] },
        execution_backend: { name: "ssh", test_only: false, restrictions: "real device required" },
        interface: { signature: "def kernel(A, B):" }, suite_intent: { tested_layouts: ["strided"] },
        correctness_suite: { cases_total: 1, cases: [{ case_id: "omitted" }], test_values_disclosed: false },
      }, rules: { anti_cheat: { enforcement: "guard" }, generation_spec: { text: "omitted" } },
      materials: { templates: ["omitted"] } } };
}

function generateFixture() {
  const fixture = setup();
  fixture.exec.name = "mcp__operator__operator_context";
  Object.assign(fixture.exec.arguments, { phase: "generate", backend: "ssh" });
  return fixture;
}

test("plan generate retains contract, target and next source, with an explicit full reread per task", async () => {
  const { exec, calls, post } = generateFixture();
  const body = generation(), result = wire(body), original = structuredClone(result);
  const decision = await post(result, { kind: "accept", additionalContexts: ["prior"] });
  assert.deepEqual(decision.additionalContexts, ["prior"]);
  assert.deepEqual(result, original);
  assert.equal(decision.value, undefined);
  const view = JSON.parse(decision.content[0].text);
  assert.equal(view.view, "plan_generate");
  assert.equal(view.full_context_hash, body.context.hash);
  assert.equal(view.evidence, body.evidence);
  assert.deepEqual(view.host_task.candidate_progress, body.host_task.candidate_progress);
  assert.deepEqual(view.context.rules.anti_cheat, body.context.rules.anti_cheat);
  const facts = structuredClone(body.context.authoritative);
  delete facts.correctness_suite.cases;
  assert.deepEqual(view.context.authoritative, facts);
  assert.doesNotMatch(decision.content[0].text, /omitted/);
  assert.equal((await post(result)).content, undefined);
  exec.agent = {};
  assert.ok((await post(result)).content);
  body.host_task.task_id = "another";
  assert.ok((await post(wire(body))).content);
  assert.equal(calls.length, 0);
});

test("open tasks, pending seeds, incomplete materials and mismatched bindings retain the original generate", async () => {
  const { post } = generateFixture();
  for (const change of [
    b => { delete b.host_task.candidate_progress; },
    b => { b.host_task.candidate_progress.remaining = 0; },
    b => { b.host_task.candidate_progress.next_candidate.code_file = "relative.py"; },
    b => { b.host_task.phase = "awaiting_final"; },
    b => { b.host_task.seed = { status: "pending" }; },
    b => { b.host_task.terminal = true; },
    b => { b.host_task.unfinished = 1; },
    b => { b.host_task.can_reserve_exploration = false; },
    b => { b.host_task.contract_hash = "different"; },
    b => { b.host_task.run_dir = "/tmp/different"; },
    b => { b.context.contract_hash = "different"; },
    b => { b.context.phase = "repair"; },
    b => { b.context.authoritative.execution_backend.name = "fake"; },
    b => { b.context.authoritative.correctness_suite.cases_total = 40; },
    b => { b.context.material_integrity.truncated = true; },
    b => { b.context.feedback = { hold_reasons: ["unknown"] }; },
    b => { delete b.context.hash; },
  ]) {
    const body = generation();
    change(body);
    assert.deepEqual(await post(wire(body)), { kind: "accept" });
  }
  assert.ok((await post(wire(generation()))).content);
});

test("generate honors other policies, errors, cancellation and manual non-generate calls", async () => {
  const { post, exec, controller } = generateFixture(), result = wire(generation());
  for (const decision of [{ kind: "block" }, { kind: "accept", content: [] }, { kind: "accept", value: {} }]) {
    assert.equal(await post(result, decision), decision);
  }
  assert.equal((await post({ ...result, isError: true })).content, undefined);
  for (const phase of ["optimize", "repair", "profile_detail", "profile_compare"]) {
    exec.arguments.phase = phase;
    assert.equal((await post(result)).content, undefined);
  }
  exec.arguments.phase = "generate";
  assert.ok((await post(result)).content);
  exec.agent = {};
  controller.abort();
  assert.equal((await post(result)).content, undefined);
});

function resumedPlan() {
  const { contract_hash, host_task: task } = generation();
  const plan = task.candidate_progress;
  const latest = { source_hash: plan.last_completed.source_hash, round: 2, purpose: "explore",
    status: "completed", measurement_validity: "valid", eligible: true, median_time_ms: 1.2 };
  const candidate = { round: 1, source_hash: task.best_candidate.source_hash, source: run_dir + "/verify-1/candidate.py" };
  Object.assign(task, { task_id: "1".repeat(32), terminal: false, expired: false, deadline_epoch: 2111111111,
    remaining_s: 71.5, remaining_exploration: 1, remaining_verifications: 2, limits: { max_verifications: 4 },
    baseline: { ...task.best_candidate }, last_correct_candidate: { source_hash: latest.source_hash },
    selection: { best_round: 1 }, noise_band: { pct: 0.4, gpu_uuid: "gpu", device: { index: 3 } },
    model_budget: { calls: { reserved: 5, remaining: 8, unfinished: 0 } } });
  return { ok: true, workflow: "host", resumed: true, task_id: task.task_id, run_dir,
    contract_hash, phase: task.phase, host_task: task, candidate, candidates: [candidate, latest],
    candidates_total: 2, latest_completed_verification: 2, selected_verification: 1,
    incomplete_verifications: [], unfinished_owners: [], next_action: "verify_candidate",
    next_context: { run_dir, backend: "ssh", stop_after: "L3", verification_purpose: "explore",
      code_file: plan.next_candidate.code_file } };
}

function resumeFixture() {
  const fixture = setup();
  fixture.exec.name = "mcp__operator__operator_resume";
  fixture.exec.arguments.backend = "ssh";
  return fixture;
}

test("resume keeps the latest observation distinct from the selected source and survives DSH replay", async () => {
  const { exec, post, calls } = resumeFixture();
  const body = resumedPlan(), raw = wire(body), original = structuredClone(raw);
  const decision = await post(raw, { kind: "accept", additionalContexts: ["existing"] });
  assert.deepEqual(raw, original);
  assert.equal(decision.value, undefined);
  assert.deepEqual(decision.additionalContexts, ["existing"]);
  const visible = JSON.parse(decision.content[0].text);
  assert.equal(visible.view, "plan_resume");
  assert.equal(visible.candidates, undefined);
  assert.equal(visible.latest_candidate.round, 2);
  assert.equal(visible.latest_candidate.median_time_ms, 1.2);
  assert.equal(visible.candidate.round, 1);
  assert.equal(visible.host_task.best_candidate.median_time_ms, 1.1);
  assert.deepEqual(visible.host_task.candidate_progress, body.host_task.candidate_progress);
  assert.deepEqual(visible.host_task.model_calls, body.host_task.model_budget.calls);
  assert.deepEqual(visible.next_context, body.next_context);
  const replay = recoverHostSession([
    { type: "tool/call", data: { name: exec.name, arguments: exec.arguments, callId: "resume" } },
    { type: "tool/result", data: { message: { toolCallId: "resume", content: decision.content } } },
  ]);
  assert.equal(replay.phase, "active");
  for (const key of ["task_id", "contract_hash", "deadline_epoch", "remaining_s", "remaining_final", "reserved"]) {
    assert.equal(replay.binding.host_task[key], body.host_task[key]);
  }
  assert.equal((await post(raw)).content, undefined);
  exec.agent = {};
  assert.ok((await post(raw)).content);
  assert.equal(calls.length, 0);
});

test("explicit round reads, incomplete work, mismatched plans and final actions keep full resume results", async () => {
  const { exec, post } = resumeFixture();
  exec.arguments.verification_round = 1;
  assert.equal((await post(wire(resumedPlan()))).content, undefined);
  delete exec.arguments.verification_round;
  for (const change of [
    b => { delete b.host_task.candidate_progress; },
    b => { b.host_task.seed = { status: "pending" }; },
    b => { b.host_task.model_budget.calls.unfinished = 1; },
    b => { b.host_task.terminal = true; },
    b => { b.host_task.expired = true; },
    b => { b.host_task.deadline_epoch = null; },
    b => { b.host_task.remaining_s = 0; },
    b => { b.host_task.task_id = "different"; },
    b => { b.host_task.contract_hash = "different"; },
    b => { b.host_task.run_dir = "/tmp/other"; },
    b => { b.incomplete_verifications = [3]; },
    b => { b.unfinished_owners = [{ id: 3 }]; },
    b => { b.next_action = "final_verify"; },
    b => { b.next_action = "run_framework_accept"; },
    b => { b.next_context.code_file = "/tmp/other.py"; },
    b => { b.next_context.backend = "fake"; },
    b => { b.next_context.stop_after = "L2"; },
    b => { b.host_task.candidate_progress.last_completed.verification_round = 9; },
    b => { b.candidates[1].eligible = false; },
    b => { b.candidates[1].status = "failed"; },
    b => { b.candidate.source_hash = "different"; },
  ]) {
    const body = resumedPlan();
    change(body);
    assert.deepEqual(await post(wire(body)), { kind: "accept" });
  }
  assert.ok((await post(wire(resumedPlan()))).content);
});

test("resume presentation never overrides another policy or consumes its first view on a failed result", async () => {
  const { exec, post, controller } = resumeFixture(), result = wire(resumedPlan());
  for (const decision of [{ kind: "block" }, { kind: "accept", content: [] }, { kind: "accept", value: {} }]) {
    assert.equal(await post(result, decision), decision);
  }
  assert.equal((await post({ ...result, isError: true })).content, undefined);
  assert.ok((await post(result)).content);
  exec.agent = {};
  controller.abort();
  assert.equal((await post(result)).content, undefined);
});

function completed() {
  const body = measured();
  const { source_hash, host_task: task, round: id, evidence } = body;
  const final = { source_hash, evidence, id, full_l2_passed: true, status: "completed", finished_after_deadline: false };
  const final_selection = { actual_source: source_hash, recommended_round: 1, reason: "sealed_ledger_source" };
  const formal_delivery = { submitted_source: source_hash, submitted_round: id, gain: false,
    reasons: ["below_min_speedup"] };
  const latest_verification = { id, source_hash, evidence, validity: "valid", full_l2_passed: true,
    source: run_dir + "/verify-2/candidate.py", report: run_dir + "/verify-2/report.md" };
  const performance = { ...body.verdicts.at(-1).metrics, measurement_can_persist: true, l3_passed: false };
  Object.assign(body, { verification_purpose: "final", final_selection, stop_after: "L3" });
  body.eligibility.can_report = true;
  Object.assign(task, { final_selection, formal_delivery, final_verification: final, terminal: true,
    phase: "final_complete", stop_reason: "independent_final_completed", expired: false, unfinished: 0,
    can_reserve_final: false, can_reserve_exploration: false, development_closed: true, remaining_final: 0,
    model_budget: { task_id: task.task_id, receipt_verified: true, calls: { unfinished: 0 } },
    records: [{ ...final, ...latest_verification, owner_invocation_id: "call", purpose: "final", performance }] });
  Object.assign(task.candidate_progress, { completed: 2, remaining: 0, next_candidate: null });
  const status = { ok: true, workflow: "host", phase: task.phase, run_dir, host_task: task, final_selection,
    formal_delivery, latest_verification, calls: [{ ok: true, phase: "done", invocation_id: "call",
      backend: "ssh", cleanup: { worker_reaped: true, remote_execution: "quiescent" } }] };
  return { body, status };
}

test("final completion preserves the raw verification even when L3 misses", async () => {
  const { post } = setup();
  const { body } = completed();
  const result = wire(body), before = structuredClone(result);
  const accepted = await post(result);
  assert.deepEqual(result, before);
  assert.equal(accepted.content, undefined);
  assert.match(accepted.additionalContexts[0].content[0].text, /独立终评已完成.*formal_delivery/);
  for (const alter of [
    b => { b.host_task.terminal_deferred = "framework_accept_pending"; b.host_task.terminal = false; },
    b => { b.next_action = "run_framework_accept"; },
    b => { b.submitted = true; },
    b => { b.levels.L2 = false; },
    b => { b.validity = "invalid"; },
    b => { b.host_task.final_verification.id++; },
    b => { b.host_task.final_verification.finished_after_deadline = true; },
    b => { b.source_hash = "other"; },
    b => { b.conflict = { present: true }; },
    b => { b.contract_hash = "other"; },
  ]) {
    const copy = structuredClone(body);
    alter(copy);
    const decision = await post(wire(copy));
    assert.doesNotMatch(decision.additionalContexts[0].content[0].text, /独立终评已完成/);
  }
});

test("settled task status preserves selection, delivery, evidence and measurement once per agent", async () => {
  const { exec, post, calls } = setup();
  exec.name = "mcp__operator__operator_status";
  const { status } = completed();
  const result = wire(status), before = structuredClone(result);
  const prior = { kind: "accept", additionalContexts: ["other"] };
  const decision = await post(result, prior);
  const view = JSON.parse(decision.content[0].text);
  assert.deepEqual(decision.additionalContexts, ["other"]);
  assert.deepEqual(result, before);
  assert.equal(view.view, "terminal_status");
  assert.equal(view.calls, undefined);
  assert.equal(view.host_task.records, undefined);
  assert.deepEqual(view.measurement, status.host_task.records.at(-1).performance);
  assert.deepEqual(view.host_task.final_verification, status.host_task.final_verification);
  for (const key of ["latest_verification", "formal_delivery", "final_selection"]) assert.deepEqual(view[key], status[key]);
  assert.equal(await post(result, prior), prior);
  exec.agent = {};
  assert.ok((await post(result)).content);
  assert.deepEqual(calls, []);
});

test("live, failed, ambiguous, invocation and framework status stay intact without consuming the summary", async () => {
  const { exec, post, controller } = setup();
  exec.name = "mcp__operator__operator_status";
  const { status } = completed();
  const decision = { kind: "accept" };
  for (const alter of [
    b => { b.phase = "verifying"; },
    b => { b.host_task.terminal = false; },
    b => { b.host_task.unfinished = 1; },
    b => { b.host_task.terminal_deferred = "framework_accept_pending"; },
    b => { b.framework_receipt = {}; },
    b => { b.framework_decision = {}; },
    b => { b.host_task.phase = "final_failed"; },
    b => { b.host_task.expired = true; },
    b => { b.host_task.candidate_progress.remaining = 1; },
    b => { b.host_task.records[0].performance.measurement_validity = "invalid"; },
    b => { b.host_task.records[0].performance = null; },
    b => { b.host_task.records[0].accepted_by_supervisor = false; },
    b => { b.host_task.final_verification.full_l2_passed = false; },
    b => { b.host_task.model_budget.receipt_verified = false; },
    b => { b.host_task.model_budget.calls.unfinished = 1; },
    b => { b.host_task.model_budget.task_id = "other"; },
    b => { b.host_task.formal_delivery.submitted_source = "other"; },
    b => { b.latest_verification.evidence = "other"; },
    b => { b.run_dir = "/tmp/other"; },
    b => { b.calls[0].phase = "running"; },
    b => { b.calls[0].error = "error"; },
    b => { b.calls[0].cleanup.remote_execution = "unknown"; },
    b => { b.calls[0].cancellation = {}; },
    b => { b.calls[0].invocation_id = "other"; },
  ]) {
    const copy = structuredClone(status);
    alter(copy);
    assert.equal(await post(wire(copy), decision), decision);
  }
  const result = wire(status);
  exec.arguments.invocation_id = "call";
  assert.equal(await post(result, decision), decision);
  delete exec.arguments.invocation_id;
  for (const prior of [{ kind: "block" }, { ...decision, value: {} }, { ...decision, content: [] }]) {
    assert.equal(await post(result, prior), prior);
  }
  assert.equal(await post({ ...result, isError: true }, decision), decision);
  assert.ok((await post(result)).content);
  exec.agent = {};
  controller.abort();
  assert.equal(await post(result, decision), decision);
});

test("late JIT failure supplies a full candidate span without logs or numerical advice", async () => {
  const { ctx, post } = setup();
  const r = repair();
  r.context.feedback.repair_evidence = { round: 2, kind: "compile", cases: { not_run: 15 },
    source_span: { line: 61, column: 4, end_line: 61, end_column: 69, excerpt: "raw candidate" },
    log: "raw log" };
  ctx.tools.execute = async () => wire(r);
  const body = failure();
  body.route = { route: "fix", kind: "compile" };
  const notice = (await post(wire(body))).additionalContexts[0].content[0].text;
  assert.match(notice, /编译失败/);
  assert.match(notice, /"line":61/);
  assert.match(notice, /"not_run":15/);
  assert.doesNotMatch(notice, /raw candidate|raw log|步长/);
  for (const drift of [{ round: 3 }, { kind: "numeric" }, { source_span: { line: 0 } }]) {
    const copy = structuredClone(r);
    Object.assign(copy.context.feedback.repair_evidence, drift);
    ctx.tools.execute = async () => wire(copy);
    assert.match((await post(wire(body))).additionalContexts[0].content[0].text, /自动读取未获得可用摘要/);
  }
});

test("numeric evidence describes matched layouts and progress, no claim based on layout alone", async () => {
  const { ctx, post } = setup();
  const r = repair();
  const facts = r.context.feedback.repair_evidence = { round: 2, kind: "numeric",
    by_layout: { contiguous: { passed: 22, failed: 0 }, strided: { passed: 5, failed: 5 } },
    strided_failed_contiguous_passed: 5, changes: { failed_to_passed: 5, arbitrary: "ignore me" },
    examples: { strided: { shapes: [[8,33],[8,33]], pattern: "ignore me", bad: 264, total: 264, first_bad: 0 } } };
  ctx.tools.execute = async () => wire(r);
  const notice = (await post()).additionalContexts[0].content[0].text;
  assert.match(notice, /步长/);
  assert.match(notice, /"failed_to_passed":5/);
  assert.match(notice, /"first_bad":0/);
  assert.doesNotMatch(notice, /ignore me/);
  facts.strided_failed_contiguous_passed = 0;
  assert.doesNotMatch((await post()).additionalContexts[0].content[0].text, /步长/);
});

test("only known JIT operation and reason pairs reach the workflow notice", async () => {
  const { ctx, post } = setup();
  const body = failure(), r = repair();
  body.route = { route: "fix", kind: "compile" };
  const facts = r.context.feedback.repair_evidence = { round: 2, kind: "compile", cases: { not_run: 4 },
    source_span: { line: 3, column: 1, end_line: 3, end_column: 19 },
    operation: "tl.arange", reason: "constexpr_required", log: "private" };
  ctx.tools.execute = async () => wire(r);
  const notice = async () => (await post(wire(body))).additionalContexts[0].content[0].text;
  assert.match(await notice(), /"operation":"tl.arange","reason":"constexpr_required"/);
  for (const change of [{ reason: "private" }, { reason: "incompatible_dimensions" }, { operation: "private" }]) {
    Object.assign(facts, change);
    const text = await notice();
    assert.match(text, /"line":3/);
    assert.doesNotMatch(text, /private|"reason"|"operation"/);
  }
});

test("only a repeated full repair body is shortened, preserving current receipts and explicit recovery", async () => {
  const { exec, post, ctx } = setup();
  const r = repair(), c = r.context;
  c.hash = "c".repeat(64);
  c.feedback.repair_evidence = { round: 2, kind: "compile",
    source_span: { line: 3, column: 1, end_line: 3, end_column: 19 } };
  c.material_integrity = { complete: true, truncated: false };
  const args = { run_dir, phase: "repair", backend: "fake", verification_round: 2 };
  const name = "mcp__operator__operator_context";
  ctx.tools.execute = async call => {
    const before = { ...exec };
    Object.assign(exec, call);
    assert.equal((await post(wire(r))).content, undefined);
    Object.assign(exec, before);
    return wire(r);
  };
  const body = failure();
  body.route = { route: "fix", kind: "compile" };
  assert.match((await post(wire(body))).additionalContexts[0].content[0].text, /已读取本轮/);
  Object.assign(exec, { name, arguments: args });
  const read = async () => (await post(wire(r))).content;
  assert.equal(await read(), undefined);
  r.evidence += ".new";
  r.host_task.remaining_s = 42;
  const view = JSON.parse((await read())[0].text);
  assert.equal(view.view, "repair_unchanged");
  assert.equal(view.host_task.remaining_s, 42);
  assert.equal(view.evidence, r.evidence);
  assert.equal(view.context, undefined);
  assert.equal(await read(), undefined);
  for (const change of [
    () => { exec.agent = {}; },
    () => { args.offset = 0; },
    () => { c.repro = { changed: true }; },
    () => { args.verification_round = c.feedback.repair_evidence.round = 3; },
    () => { c.feedback.source_hash = c.candidate.source_hash = "d".repeat(64); },
    () => { r.host_task.task_id = "second"; },
    () => { c.feedback.hold_reasons = ["stop"]; },
  ]) {
    change();
    assert.equal(await read(), undefined);
  }
  assert.equal(await read(), undefined);
});

test("search feedback takes priority over generic L3 and repair hints", async () => {
  const body = failure();
  for (const [action, expected] of Object.entries({ explore: "explore", refine: "refine", redirect: "redirect",
    finalize: "final", retest: "retest", repair: "repair", wait: "inspect", pause: "hold" })) {
    body.host_task.search = { action, best: 1, gap: 2 };
    assert.equal(verificationStep(body), expected);
    const notice = (await setup().post(wire(body))).additionalContexts[0].content[0].text;
    if (action === "redirect") assert.match(notice, /verification_round=1.*experiment_id/);
    if (action === "finalize") assert.match(notice, /覆盖尚缺 2/);
  }
});

test("optional independent final is visible alongside the next search direction", async () => {
  const body = failure();
  body.host_task.search = { action: "redirect", best: 2, early_final_allowed: true };
  body.host_task.can_reserve_final = true;
  assert.equal(verificationStep(body), "redirect");
  const notice = (await setup().post(wire(body))).additionalContexts[0].content[0].text;
  assert.match(notice, /verification_round=2.*verification_purpose=final/);
});
