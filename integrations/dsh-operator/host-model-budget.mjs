/** Native DSH task binding and pre-dispatch gates; never an agent loop. */
import { existsSync, readFileSync, readdirSync, lstatSync, statSync } from "node:fs";
import { isAbsolute, resolve } from "node:path";
import { randomUUID } from "node:crypto";
import { performance } from "node:perf_hooks";
import { MANIFEST } from "./manifest.mjs";
import { HostModelLedger, HostModelBudgetError, recoveryEligible } from "./host-model-ledger.mjs";
import { recoverHostSession, newTaskReceipt, canAutoStartTask, sameDirectory } from "./host-session-lifecycle.mjs";
import { appendJournal, drainJournal, readHostTask, readJournal } from "./journal.mjs";

const PREFIX = "mcp__operator__";

// 工具名单与分类**全部来自构建期清单**（`manifest.mjs` 是唯一加载点）。
// 它们此前在 JS 里各有手抄副本：TASK_TOOLS 七条、READ_ONLY 四条、BIND_TOOLS 两条。
// 名单是判据 —— 落后了不会编译失败，只会静默地守着一个不存在的工具集。
export { MANIFEST };
const TASK_TOOLS = new Set(MANIFEST.host_tools.map(name => PREFIX + name));
const BIND_TOOLS = new Set(MANIFEST.bind_tools.map(name => PREFIX + name));
// 讨论态仍要拦的**派发**工具：它们把活儿交给别的 agent，各自带着自己的模型额度。
// 主会话的算子预算管不住子会话的开销，所以这一层必须拦在派发之前。
const DELEGATION_TOOLS = new Set(["subagent", "subagent_fork", "workflow"]);
const USAGE_FIELDS = ["inputTokens", "outputTokens", "totalTokens", "cacheReadTokens", "cacheWriteTokens"];
const text = content => Array.isArray(content)
  ? content.filter(block => block?.type === "text").map(block => block.text).join("\n") : "";

export function decodeHostResult(value) {
  try {
    const body = JSON.parse(text(value?.content));
    return body?.ok === true && body.workflow === "host" ? body : null;
  } catch { return null; }
}

/** Recover only this session's own successful durable binding, never a fork's. */
export function recoverHostBinding(events, inheritedEventCount = 0) {
  const calls = new Map();
  let binding;
  for (const event of events.slice(inheritedEventCount)) {
    const data = event.data;
    if (event.type === "tool/call" && data?.callId) calls.set(data.callId, data);
    if (event.type !== "tool/result") continue;
    const message = data?.message;
    const call = calls.get(message?.toolCallId ?? message?.source?.callId);
    if (!call || !BIND_TOOLS.has(call.name) || message.isError) continue;
    const body = decodeHostResult(message);
    if (body) binding = body;
    else throw new HostModelBudgetError("host_model_restore_binding", "A successful durable prepare/resume has no verifiable task binding; refusing an unbound restart.");
  }
  return binding;
}

/**
 * 绑定期握手：这个任务目录，是不是**这一代**插件能驱动的那一代？
 *
 * 为什么要有这一步（2026-12-06 实测）：进程内插件在启动时解析，MCP 子进程按当前 patch
 * 拉起 —— 两者可以差好几代而不自知。当晚的形态是「Python 已经只写账本，JS 还在读
 * `host-task.json`」，每一次事件提交都以 `ENOENT … lstat '…/host-task.json'` 收场：
 * 报错指向的是一个**文件**，而不是「两侧不是同一代」这个事实。
 *
 * 所以绑定期先读 `run.json`（Python 每次 prepare 都写，带 `tool_version`），与插件自带
 * 清单的 `tool_version` 对齐；再确认预算状态确实在账本里（`budget_opened`），否则区分
 * 「老任务目录」与「目录形状不对」。三种情况各自一个稳定 code，重启或换目录能对症。
 */
const GENERATIONS = new Map();
function readOwnedJson(path) {
  if (lstatSync(path).isSymbolicLink()) throw new Error("Task evidence must not be a symbolic link.");
  return JSON.parse(readFileSync(path, "utf8"));
}

export function verifyGeneration(runDir) {
  const hit = GENERATIONS.get(runDir);
  if (hit) return hit;
  let recorded;
  try {
    recorded = readOwnedJson(resolve(runDir, "run.json"));
  } catch (error) {
    throw new HostModelBudgetError("host_task_layout", error?.code === "ENOENT"
      ? `任务目录缺 run.json：任务不是由 operator_prepare 写的，或目录已被移动（${runDir}）。`
      : `读不到任务记录 run.json：${error.message}`);
  }
  const schema = "operator-task-journal-v2";
  let events;
  try {
    events = readJournal(runDir);
  } catch (error) {
    throw new HostModelBudgetError("host_task_ledger", `任务账本不可用：${error.message}`);
  }
  const budgeted = events.filter(event => event?.schema === schema && event?.budget?.host_task).pop();
  if (!budgeted) {
    // 账本之前的老目录只有 host-task.json：它读得出事实，但不是这一代插件驱动的对象。
    if (existsSync(resolve(runDir, "host-task.json"))) {
      throw new HostModelBudgetError("host_task_legacy",
        `这个目录是账本之前的老任务（只有 host-task.json），本插件不再驱动它；`
        + `用 operator_status 只读查看已有结果：${runDir}`);
    }
    throw new HostModelBudgetError("host_task_ledger",
      `任务账本里没有 budget_opened，预算状态无法建立（${runDir}）。`
      + "若刚 prepare 过，说明宿主插件与 Python 不是同一代，重启 DSH 后再试。");
  }
  const recordedVersion = Number(recorded?.tool_version);
  if (!Number.isInteger(recordedVersion)) {
    throw new HostModelBudgetError("host_task_version",
      `run.json 没有记录 tool_version，无法确认它与本插件（工具契约 ${MANIFEST.tool_version}）同代。`);
  }
  if (recordedVersion !== MANIFEST.tool_version) {
    throw new HostModelBudgetError("host_task_version",
      `工具契约不一致：这个任务由 tool_version ${recordedVersion} 写出，`
      + `本插件配对的是 ${MANIFEST.tool_version}。两侧不是同一代 —— 重启 DSH 让插件与 Python `
      + `对齐，或在全新目录重新 prepare；原任务用 operator_status 只读查看。`);
  }
  const facts = Object.freeze({ toolVersion: recordedVersion, budgetRev: budgeted.rev });
  GENERATIONS.set(runDir, facts);
  return facts;
}

function boundFacts(body) {
  const budget = body?.host_task;
  const runDir = budget?.run_dir ?? body?.run_dir;
  if (!budget?.task_id || !budget?.contract_hash || budget.contract_hash !== body.contract_hash
      || typeof runDir !== "string" || !isAbsolute(runDir)
      || !Number.isFinite(budget.deadline_epoch)
      || !Number.isFinite(budget.remaining_s) || budget.remaining_s < 0) {
    throw new HostModelBudgetError("host_model_binding", "A canonical prepared host task and deadline are required.");
  }
  const resolved = resolve(runDir);
  return { runDir: resolved, taskId: budget.task_id, contractHash: budget.contract_hash,
    deadline: budget.deadline_epoch * 1000, remainingSeconds: budget.remaining_s,
    search: Boolean(budget.search), generation: verifyGeneration(resolved) };
}

function nativeUsage(value) {
  if (!value || typeof value !== "object") return null;
  return Object.fromEntries(USAGE_FIELDS.filter(key => value[key] !== undefined).map(key => [key, value[key]]));
}

export function installHostModelBudget(ctx, config = {}) {
  if (!config || typeof config !== "object" || Array.isArray(config) || Object.keys(config).length) {
    throw new Error("hostModelBudget accepts an empty object; task limits are frozen by operator_prepare.");
  }
  const sessions = new Map(), blocked = new Map(), restores = new Map();
  const childSessions = new Set(), nativeSignals = new WeakMap(), disposers = [];
  const READ_ONLY = new Set(MANIFEST.read_only_tools.map(name => PREFIX + name));
  const read = path => {
    if (lstatSync(path).isSymbolicLink()) throw new Error("Task evidence must not be a symbolic link.");
    return JSON.parse(readFileSync(path, "utf8"));
  };
  const fail = (id, error) => {
    const err = new Error(`[${error.code ?? "host_model_binding_failed"}] ${error.message}`);
    blocked.set(id, err); ctx.logger?.error?.(`operator-tools: ${err.message}`); return err;
  };
  function taskState(binding) {
    const model = binding.ledger.summary(), task = readHostTask(binding.runDir);
    if (!task) {
      throw new HostModelBudgetError("host_task_ledger",
        `任务账本里读不到预算状态（${binding.runDir}）；宿主插件与 Python 可能不是同一代。`);
    }
    if (task.task_id !== binding.taskId || task.policy_hash !== model.policy_hash || !Array.isArray(task.records)) {
      throw new HostModelBudgetError("host_task_identity",
        "The task identity or verification journal cannot be established.");
    }
    const unfinished = task.records.some(r => r.status === "reserved") || model.unfinished > 0;
    let cleanupPending = unfinished;
    const calls = resolve(binding.runDir, "tool-calls");
    if (existsSync(calls)) {
      const journal = callJournal(binding.runDir);
      for (const name of readdirSync(calls)) {
        const directory = resolve(calls, name);
        if (!statSync(directory).isDirectory()) continue;
        if (callSettled(directory, journal.get(name))) continue;
        cleanupPending = true;
      }
    }
    const final = task.records.find(r => r.purpose === "final");
    // 终态**以预算快照为准**，不再从 `final` 记录自己推一遍。两个理由：
    // ① 快照知道「顺延封账」——契约声明了框架验收、而它的决定还没入账时，终评完成
    //    也不再是终态（设计里的链最后一步排在终评之后）；
    // ② 两处各推一次，就有两个会漂的判据。旧账本没有这一格时才退回本地推断。
    const terminal = typeof task.terminal === "boolean"
      ? task.terminal : (!!final && final.status !== "reserved");
    return { model, task, cleanupPending, terminal,
      terminalDeferred: task.terminal_deferred ?? null };
  }
  // 每次调用的终态只从任务账本读。账本之前的老目录不再被解释：它们没有这条记录，
  // 于是「还有调用没结算」—— 对旧任务，这是唯一不靠猜的答案。
  function callJournal(runDir) {
    const states = new Map();
    for (const event of readJournal(runDir)) {
      if (event.invocation || event.job_id) states.set(event.invocation || event.job_id, event);
    }
    return states;
  }
  function callSettled(directory, event) {
    // 账本里没有这次调用 ⇒ 未结算。旧目录（账本之前）也没有，于是同样未结算：
    // 「没有记录」不能被读成「已经收干净」。
    if (!event) return false;
    // 账本里的终态是在 worker 回收之后写的；`worker_not_started` 是没有 worker 要收。
    return event.kind === "job_finished"
      && (event.cleanup?.worker_reaped === true || event.cleanup?.status === "worker_not_started");
  }
  // 事件提交只在两条前提下发生：目录**确实有账本**（没有就不写，绝不伪造「已准备」），
  // 且 Python 入口可用。失败只记一行，不打断宿主 —— 账本写不进去是证据问题，
  // 不是「现在该停下来」的理由。
  function journalAppend(runDir, event) {
    if (!existsSync(resolve(runDir, "journal.jsonl"))) {
      return Promise.resolve({ ok: false, error: "journal_absent" });
    }
    const receipt = appendJournal(runDir, event);
    receipt.then(result => {
      if (!result.ok && result.error !== "journal_closed") {
        ctx.logger?.error?.(`operator-tools: 任务账本追加 ${event.kind} 失败 ${result.error} ${result.detail ?? ""}`);
      }
    });
    return receipt;
  }
  /**
   * 宿主封账：任务账本里**唯一**有权说「整段工作结束了」的事件。
   *
   * 什么时候是「结束」由宿主决定（终评完成 / 额度用尽 / 截止到点 / 这一轮结束了），
   * 而**怎么结束的**只用任务账本里的预算状态与模型账本回答 —— 不去猜，也不读散文。
   */
  function closeTaskJournal(binding, why) {
    if (!binding?.runDir) return;
    let outcome = "failed", final = null;
    try {
      const task = readHostTask(binding.runDir);
      final = Array.isArray(task.records) ? task.records.find(r => r.purpose === "final") : null;
      if (final && final.status === "completed" && final.full_l2_passed === true) outcome = "completed";
    } catch { outcome = "failed"; }
    const reason = why || (final ? "host_closed_final_verification" : "host_closed");
    return journalAppend(binding.runDir, { kind: "task_closed", outcome, reason });
  }
  function attach(id, body, restoring, execute) {
    const facts = boundFacts(body), old = sessions.get(id)?.binding;
    const ledger = new HostModelLedger(facts.runDir, facts);
    let summary;
    if (execute) {
      const exists = existsSync(resolve(facts.runDir, "host-model-budget.json"));
      if (exists && restoring) {
        const prior = ledger.summary();
        if (prior.unfinished) ledger.abandon(prior.lease.session_id, prior.lease.id, { checked_dead_pid: prior.lease.owner_pid });
      }
      summary = ledger.bind(id, { reattach: exists });
      const clock = ledger.clock({ remainingSeconds: facts.remainingSeconds, deadlineEpoch: facts.deadline / 1000, restoring });
      return { ...facts, ledger, lease: summary.lease, monotonicDeadline: Math.min(
        old?.taskId === facts.taskId ? old.monotonicDeadline ?? Infinity : Infinity, performance.now() + clock.remaining_ms) };
    }
    return { ...facts, ledger }; // discussion never takes a dispatch lease or recreates time
  }
  function replay(id, data, restoring = false) {
    const previous = data.state;
    const next = recoverHostSession(data.events, data.inherited);
    if (next.error) throw fail(id, new HostModelBudgetError(next.error.code, next.error.detail));
    // Budget stops have native turn/end records, but no new plugin event. The
    // frozen ledger determines the stopped scope after restart, never its prose.
    if (data.closed && next.phase === "active" && next.binding?.host_task.task_id === data.closed) next.phase = "discussion";
    data.state = next;
    if (next.binding) {
      const changed = data.binding?.taskId !== next.binding.host_task.task_id;
      if (changed || (next.phase === "active" && !data.binding?.lease)) {
        let execute = next.phase === "active";
        const readonly = attach(id, next.binding, restoring, false);
        if (execute && !next.turnRunning) {
          const facts = taskState(readonly);
          const spent = facts.model.remaining_calls <= 0 || facts.model.remaining_output_token_reservations <= 0
            || facts.model.provider_output_cap_violation;
          if (!facts.cleanupPending && (facts.terminal || spent || readonly.ledger.clock({ readonly: true }).expired)) {
            next.phase = "discussion"; data.closed = readonly.taskId; execute = false;
            data.closeReason = facts.terminal ? "host_closed_final_verification"
              : spent ? "host_closed_model_budget" : "host_closed_deadline";
          }
        }
        data.binding = execute ? attach(id, next.binding, restoring, true) : readonly;
      }
      if (next.phase === "discussion") data.closed = next.binding.host_task.task_id;
    } else if (next.phase === "new_authorized") {
      data.previousBinding = data.binding ?? data.previousBinding;
      data.binding = null; data.closed = null;
    }
    if (next.phase === "active" && !next.turnRunning && data.binding) {
      const facts = taskState(data.binding);
      let expired = false;
      if (!facts.terminal) expired = data.binding.ledger.clock({ readonly: true }).remaining_ms <= 0;
      if (!facts.cleanupPending && (facts.terminal || expired || facts.model.remaining_calls <= 0
          || facts.model.remaining_output_token_reservations <= 0 || facts.model.provider_output_cap_violation)) {
        next.phase = "discussion"; data.closed = data.binding.taskId;
        data.closeReason = facts.terminal ? "host_closed_final_verification"
          : expired ? "host_closed_deadline"
          : facts.model.provider_output_cap_violation ? "host_closed_provider_cap"
          : "host_closed_model_budget";
      }
    }
    // 封账只有这一个落点：相位**最终**成了 discussion。上面几条路（终评完成、额度用尽、
    // 截止到点、会话生命周期在 turn/end 判定）都会走到这里，所以「一次任务只封一次账」
    // 只需要记一个 taskId。
    if (next.phase === "discussion" && data.binding && data.journalClosed !== data.binding.taskId) {
      data.journalClose = closeTaskJournal(data.binding, data.closeReason);
      data.journalClosed = data.binding.taskId;
    }
    return previous;
  }
  async function restore(agent, signal) {
    const id = agent.session.id;
    if (!restores.has(id)) {
      const attempt = (async () => {
        let observation;
        try {
          observation = await ctx.sessionQuery.observeSession(id, { signal, projectionMode: "none" });
        } catch (error) {
          ctx.logger?.warn?.(`operator-tools: 会话观察失败，下次请求可重试：${error.message}`);
          throw error;
        }
        try {
          if (observation.header?.origin === "subagent" || observation.header?.parentSession !== undefined) childSessions.add(id);
          const data = { events: [...observation.events], inherited: observation.inheritedEventCount ?? 0,
            state: null, binding: null, previousBinding: null, closed: null };
          sessions.set(id, data); replay(id, data, true);
        } catch (error) { throw fail(id, error); }
        finally { observation[Symbol.dispose](); }
      })();
      restores.set(id, attempt);
      attempt.catch(() => {}).finally(() => {
        if (restores.get(id) === attempt && !sessions.has(id)) restores.delete(id);
      });
    }
    try { await restores.get(id); }
    catch (error) {
      if (!sessions.has(id)) restores.delete(id);
      throw error;
    }
    return sessions.get(id);
  }
  function remainingTime(binding) {
    const persisted = binding.ledger.clock().remaining_ms, mono = performance.now();
    const remaining = Math.min(persisted, binding.deadline - Date.now(), binding.monotonicDeadline - mono);
    binding.monotonicDeadline = Math.min(binding.monotonicDeadline, mono + remaining);
    if (remaining <= 0) throw new HostModelBudgetError("host_task_deadline", "Task wall clock exhausted before model dispatch.");
    return remaining;
  }
  function stopMessage(data, error) {
    const b = data.binding;
    const reason = ({ host_task_deadline: "原任务截止时间已到，不会自动续时。",
      host_model_call_budget: "原任务的模型调用额度已用完。",
      host_model_token_budget: "原任务的输出 token 预留额度已用完。",
      host_model_provider_cap: "服务商输出超过预留上限，已停止后续任务派发。" })[error.code] ?? "任务执行条件不再满足。";
    return new HostModelBudgetError(error.code ?? "host_task_stopped", [
      "本任务已停止后续模型派发；会话仍可用于讨论。", reason,
      `任务目录：${b?.runDir ?? "未知"}`,
      "本轮停止后可继续提问；下一轮直接说明要测试的新任务即可，DSH 会使用独立目录和预算。",
      `查看已有结果：/op status ${b?.runDir ?? "<run_dir>"}`,
      "原任务的截止和消耗保留，普通讨论按 DSH 正常计费。",
    ].join("\n"));
  }
  const listener = (session, event) => {
    const id = session.id, data = sessions.get(id);
    if (!data) return;
    if (event.seq !== undefined && data.events.some(e => e.seq === event.seq)) return;
    data.events.push(event);
    try { replay(id, data); } catch (error) { fail(id, error); }
  };
  disposers.push(ctx.on("session/event", listener));
  disposers.push(ctx.on("agent/created", async ({ agent, signal }) => restore(agent, signal)));
  // A max-tokens turn stays failed in DSH. Queue a fresh native turn so partial
  // output is never parsed as a tool call and the usual request gates still run.
  const recoveries = new WeakMap();
  function recoveryReady(data, b) {
    if (!b?.search || data.state.phase !== "active" || data.state.terminalSeen) return false;
    const facts = taskState(b);
    if (facts.cleanupPending || facts.terminal) return false;
    const policy = read(resolve(b.runDir, "host-task-policy.json")).search_policy;
    return recoveryEligible(policy, facts.task, facts.model, remainingTime(b));
  }
  disposers.push(ctx.on("agent/turn-stopping", ({ agent, signal }) => {
    const id = agent.session.id, data = sessions.get(id), cut = data?.truncation;
    if (!cut || cut.signal !== signal) return;
    delete data.truncation;
    if (signal.aborted || blocked.has(id) || agent.inbox?.hasPending || data.binding !== cut.binding
        || !recoveryReady(data, cut.binding)) return;
    agent.followup({ id: randomUUID(), role: "user",
      source: { kind: "operator-workflow", form: "notice", summary: "operator/recover",
        taskId: cut.binding.taskId, recoveryOf: cut.id },
      content: [{ type: "text", text: "上轮达到输出上限，已计费。仅恢复一次，不续时、不补额度。" +
        "丢弃未完成的输出，先只调用 operator_resume 核对原任务，按 search 和剩余额度简短行动。" +
        "允许终评时优先用 operator_verify(verification_purpose=final) 复验推荐版，省略源码。" +
        "原目录 " + cut.binding.runDir }] });
  }));
  disposers.push(ctx.on("agent/pre-step", async ({ messages, signal }, next) => {
    const notice = messages.find(m => m.source?.kind === "operator-workflow"
      && m.source.summary === "operator/recover");
    if (notice) recoveries.set(signal, notice.source);
    return next();
  }));
  disposers.push(ctx.on("agent/request", async ({ agent, signal }, next) => {
    if (!agent?.session?.id) return next();
    const id = agent.session.id, data = await restore(agent, signal);
    if (blocked.has(id)) throw blocked.get(id);
    if (signal) nativeSignals.set(signal, { sessionId: id, agent });
    const options = await next();
    if (data.state.phase !== "active" || !data.binding) return options;
    const b = data.binding, state = b.ledger.summary();
    try {
      remainingTime(b);
      if (state.remaining_calls <= 0) throw new HostModelBudgetError("host_model_call_budget", "Task model calls exhausted before dispatch.");
      if (state.remaining_output_token_reservations <= 0) throw new HostModelBudgetError("host_model_token_budget", "Task output reservations exhausted before dispatch.");
      if (state.provider_output_cap_violation) throw new HostModelBudgetError("host_model_provider_cap", "Provider output exceeded the reserved cap.");
    } catch (error) { data.stopped = true; throw stopMessage(data, error); }
    return { ...options, maxTokens: Math.min(options.maxTokens ?? state.limits.max_output_tokens_per_call,
      state.limits.max_output_tokens_per_call, state.remaining_output_token_reservations) };
  }));
  disposers.push(ctx.tools.guard(exec => {
    const id = exec.agent?.session.id, data = sessions.get(id);
    if (blocked.has(id)) return blocked.get(id).message;
    const developing = BIND_TOOLS.has(exec.name) || exec.name === PREFIX + "operator_context" || exec.name === PREFIX + "operator_verify";
    if (childSessions.has(id) && developing) return "算子任务仅支持主会话，不能通过子代理或分支开启执行。";
    const state = data?.state;
    if (!state) return;
    // 目录身份按**同一个目录**比（解析符号链接）：Python 回执里的 run_dir 是
    // `Path(...).resolve()` 出来的，词法比较会把它和模型给的同一个目录判成两个。
    const run = typeof exec.arguments?.run_dir === "string" && isAbsolute(exec.arguments.run_dir)
      ? resolve(exec.arguments.run_dir) : null;
    if (state.phase === "discussion") {
      if (exec.name === PREFIX + "operator_prepare" && canAutoStartTask(state)) {
        if (!run || state.runDirs.some(dir => sameDirectory(dir, run)) || existsSync(resolve(run, "host-task-policy.json"))) return "下一项任务须使用全新绝对目录，旧任务不能重开。";
        if (state.pendingBind && ((state.pendingBind.status === "pending" && state.pendingBind.callId !== exec.callId) || state.pendingBind.runDir !== run)) return "上次 prepare 尚未确认或已锁定目录，不能换目录补额度。";
        try { if (taskState(data.binding).cleanupPending) return "旧任务尚有未结算调用或未回收 worker，不能开启下一项任务。"; }
        catch { return "旧任务清理状态未知，不能开启下一项任务。"; }
        return;
      }
      // 讨论态只拦**会花预算**的两类：算子工具（除只读那几条）与派发工具。
      // 之前的写法是「除只读之外全拦」，连 `read`/`grep`/`bash`/`edit`/`write` 一起锁死 ——
      // 任务一封账，会话就读不了自己的证据、写不了报告、跑不了测试。那些工具与算子预算
      // 无关（真正的额度在算子工具与子代理身上），拦它们只是把工程师的手绑起来。
      // 代价如实说：`bash` 放行意味着讨论态可以绕过工具面直接调 CLI；算子侧的验证额度仍由
      // Python 账本约束，但模型预算不再由本插件的账本计。这是有意的取舍。
      if (exec.name.startsWith(PREFIX) && !READ_ONLY.has(exec.name)) return "当前为结果讨论模式；下一轮说明新任务即可自动切换，也可手动 /op new。旧任务不会获得新额度。";
      if (DELEGATION_TOOLS.has(exec.name)) return "讨论模式不派发子代理：子代理会带着自己的预算开算子任务，主会话的账本管不住它。";
      return;
    }
    if (state.phase === "active") {
      if (data.binding?.search && (exec.name === PREFIX + "operator_profile" ||
          exec.name === PREFIX + "operator_context" ||
          (exec.name === PREFIX + "operator_verify" && exec.arguments?.verification_purpose !== "final"))) {
        try {
          const binding = data.binding, live = binding.ledger.summary();
          const calls = Math.min(live.remaining_calls,
            Math.floor(live.remaining_output_token_reservations / live.limits.max_output_tokens_per_call));
          if (calls <= 2 || remainingTime(binding) < 1080_000) {
            return "已进入终评预留。用 operator_verify(verification_purpose=final) 提交推荐版，保留报告额度。";
          }
        } catch (error) { return error.message; }
      }
      if (!TASK_TOOLS.has(exec.name)) return "A bound operator task uses only its operator tools; child agents, shell and alternate workflows are outside this task budget.";
      if (exec.name !== PREFIX + "operator_capabilities" && !sameDirectory(run, data.binding?.runDir)) return "请保留当前任务目录；开始独立的新任务需用户直接输入 /op new。";
      return;
    }
    if (exec.name === PREFIX + "operator_context" || exec.name === PREFIX + "operator_verify" ||
        exec.name.startsWith(PREFIX + "operator_repro_")) {
      return "Prepare or explicitly resume the original host task before using its development tools.";
    }
    if (BIND_TOOLS.has(exec.name)) {
      if (!run) return "任务目录必须是绝对路径。";
      const lock = state.pendingBind?.runDir ?? state.authorization?.runDir;
      if (lock && !sameDirectory(lock, run)) return "本次任务入口已绑定目标目录，不能改目录补额度。";
      if (state.pendingBind?.status === "pending" && (state.pendingBind.callId !== exec.callId || state.pendingBind.name !== exec.name)) return "上次 prepare/resume 的结果尚未确认，不能并行重试任务入口。";
      if (state.oldRunDirs.some(dir => sameDirectory(dir, run))) return "旧任务目录不能重新 prepare 取得额度；请只读查看其结果。";
      if (state.phase === "new_authorized" && (exec.name !== PREFIX + "operator_prepare" || existsSync(resolve(run, "host-task-policy.json")))) return "新任务入口仅允许 prepare 一个全新目录；旧任务不会重开。";
    }
  }));
  // Bind synchronously before the next request. Native tool/result then supplies
  // the durable replay record, including the phase and final completion hint.
  disposers.push(ctx.on("tools/result", (exec, result) => {
    if (!BIND_TOOLS.has(exec.name) || result.isError) return;
    const id = exec.agent?.session.id, data = sessions.get(id);
    if (!data) return;
    const pending = data.state.pendingBind;
    const pendingResult = pending?.status === "pending" && pending.callId === exec.callId && pending.name === exec.name;
    if (["discussion", "new_authorized", "blocked"].includes(data.state.phase) && exec.name === PREFIX + "operator_resume") return;
    if (data.state.phase === "blocked") return;
    try {
      if (data.state.phase !== "active" && (!pendingResult || (data.state.phase === "discussion" && !pending.autoNew))) {
        throw new HostModelBudgetError("host_model_result", "A successful task binding has no matching authorized pending call.");
      }
      const body = decodeHostResult(result.value ?? result);
      if (!body) throw new HostModelBudgetError("host_model_result", "Successful prepare/resume returned no verifiable host task binding.");
      if (pendingResult && !sameDirectory(boundFacts(body).runDir, pending.runDir)) throw new HostModelBudgetError("host_model_result", "The task binding result does not match its pending call directory.");
      if (data.binding && data.binding.taskId !== body.host_task.task_id && !(pendingResult && pending.autoNew)) throw new Error("The active task identity changed.");
      data.binding = attach(id, body, false, true);
      // Native replay still owns authorization consumption and durable phase.
      data.state.phase = "active";
    } catch (error) { fail(id, error); }
  }));
  disposers.push(ctx.on("llm/stream", (options, next) => {
    const id = options.sessionId, data = sessions.get(id);
    const recovery = options.purpose === undefined && recoveries.get(options.signal);
    if (recovery && (recovery.taskId !== data?.binding?.taskId || !recoveryReady(data, data.binding))) {
      throw new HostModelBudgetError("host_model_recovery", "Original task is no longer eligible for recovery.");
    }
    if (!data?.binding || data.state.phase !== "active" || options.purpose !== undefined) return next();
    const b = data.binding;
    return (async function* () {
      if (blocked.has(id)) throw blocked.get(id);
      const native = nativeSignals.get(options.signal);
      if (native?.sessionId !== id) throw fail(id, new HostModelBudgetError("host_model_native_request", "Cannot identify the bound main-agent request."));
      let record, status = "failed", usage = null, timer, finish, truncated = false;
      delete data.truncation;
      try {
        remainingTime(b);
        record = b.ledger.reserve(id, b.lease.id, { requestId: randomUUID(), maxTokens: options.maxTokens,
          provider: options.provider, model: options.model, reasoningEffort: options.reasoningEffort,
          recoveryOf: recovery?.recoveryOf });
        if (recovery) recoveries.delete(options.signal);
        journalAppend(b.runDir, { kind: "budget_reserved", budget: { model: b.ledger.summary() } });
        const allowance = remainingTime(b) - (recovery ? 600_000 : 0);
        timer = setTimeout(() => native.agent.cancel({ kind: "user" }), Math.max(1, allowance)); timer.unref?.();
        for await (const chunk of next()) {
          if (chunk.type === "usage") usage = nativeUsage(chunk.usage);
          if (chunk.type === "finish") finish = finish === undefined ? chunk.reason?.kind ?? null : null;
          yield chunk;
        }
        if (["stop", "tool-calls"].includes(finish)) status = "answered";
        truncated = finish === "max-tokens";
      } finally {
        clearTimeout(timer);
        if (options.signal?.aborted) status = "cancelled";
        if (record) try {
          b.ledger.finish(id, b.lease.id, record.id, { status, usage, truncated });
          if (truncated && status === "failed") data.truncation = { binding: b, id: record.id, signal: options.signal };
          journalAppend(b.runDir, { kind: "budget_settled", budget: { model: b.ledger.summary() } });
        } catch (error) { throw fail(id, error); }
      }
    })();
  }));
  const newTask = async ({ agent, commandId, runDir, signal }) => {
    if (!agent?.session?.id || !commandId) throw new Error("新任务入口需要 DSH 的原生用户命令。");
    const id = agent.session.id, data = await restore(agent, signal);
    if (blocked.has(id)) throw blocked.get(id);
    if (childSessions.has(id)) throw new Error("请在主会话开启新任务。");
    if (agent.status === "running") throw new Error("当前轮仍在运行，请先停止并等执行结算后再开启新任务。");
    if (data.state.pendingBind?.status === "pending") throw new Error("上次 prepare/resume 的结果尚未确认，请先核对原任务；不能切换目录开启新任务。");
    const command = data.events.findLast(e => e.type === "command/run" && e.data?.commandId === commandId);
    if (command?.data?.name !== "op" || command.data.source?.kind !== "user" || !/^new(?:\s+[\s\S]+)?$/.test(command.data.args?.trim() ?? "")) throw new Error("缺少可核对的原生用户新任务命令。");
    const prior = data.binding ?? data.previousBinding;
    if (prior && taskState(prior).cleanupPending) throw new Error("旧任务还有未结算模型或未清理验证实例；先用 /op status 查询并取消，不能并行新开执行。");
    if (runDir && (!isAbsolute(runDir) || data.state.runDirs.some(dir => sameDirectory(dir, runDir)) || existsSync(resolve(runDir, "host-task-policy.json")))) throw new Error("新任务请指定全新绝对目录，不能复用旧任务。");
    return newTaskReceipt(commandId, runDir);
  };
  const sessionStatus = async ({ agent, signal }) => {
    const data = await restore(agent, signal), b = data.binding ?? data.previousBinding;
    const label = ({ initial: "等待首项任务", active: "当前任务执行范围内", discussion: "结果讨论",
      new_authorized: "新任务入口已开启，等待 prepare", blocked: "任务绑定异常" })[data.state.phase] ?? "未知";
    const lines = [`✓ 会话任务状态：${label}`, "新任务：直接说明下一项任务，DSH 自动准备独立目录；/op new 为可选手动入口。普通讨论按 DSH 正常计费。"];
    if (b) lines.push(`上次任务：${b.runDir}`, `结果与预算：/op status ${b.runDir}`);
    return lines.join("\n");
  };
  const dispose = async () => {
    for (const fn of disposers.reverse()) if (typeof fn === "function") await fn();
    await Promise.all([drainJournal(), ...[...sessions.values()].map(data => data.journalClose).filter(Boolean)]);
  };
  dispose.newTask = newTask; dispose.sessionStatus = sessionStatus;
  return dispose;
}
