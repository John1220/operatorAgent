// 与**真实宿主**的契约：替身 ctx 只会照单全收，验不出 normalizeDefinition /
// normalizeResult 的规矩。这条用装在机器上的 DSH 自己的 `@deepseek-ai/cordis` 与
// `@deepseek-ai/dsh-commands` 起一个真服务，把插件注册进去、再真执行一次命令。
//
// 可用 `DSH_APP_ROOT` 指向 DSH 的 `Contents/Resources/app`。找不到安装时跳过宿主用例。
// MCP 工具面和账本回放用例需要能导入判定层的 Python。
import { test } from "node:test";
import assert from "node:assert/strict";
import { chmodSync, existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { spawnSync } from "node:child_process";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { apply } from "../index.mjs";
import { verifyGeneration } from "../host-model-budget.mjs";
import { readHostTask, readJournal } from "../journal.mjs";

/** DSH 的安装根（app 目录）；macOS 桌面版给一个默认值，别的形态用环境变量指。 */
function findDshApp() {
  const candidates = [
    process.env.DSH_APP_ROOT,
    "/Applications/DSH Desktop.app/Contents/Resources/app",
  ].filter(Boolean);
  return candidates.find((dir) =>
    existsSync(join(dir, "node_modules", "@deepseek-ai", "cordis", "lib", "index.js")));
}

/** 本包目录：宿主的元数据读取器就是拿裸包名从这里解析子路径的。 */
const PACKAGE_DIR = dirname(dirname(fileURLToPath(import.meta.url)));
/** 判定层仓库根（`integrations/dsh-operator` 的上两级）：起真 server 时要拿它当 cwd。 */
const REPO_ROOT = dirname(dirname(PACKAGE_DIR));

const APP = findDshApp();
const skip = APP ? false : "找不到 DSH 安装（设 DSH_APP_ROOT 后可跑）";

/** 从宿主安装里直接按文件路径导入：裸包名解析不在本仓的 node_modules 里。 */
const fromApp = (specifier) => import(pathToFileURL(join(APP, "node_modules", specifier)).href);

async function realCommandsContext() {
  const [{ Context }, Commands] = await Promise.all([
    fromApp("@deepseek-ai/cordis/lib/index.js"),
    fromApp("@deepseek-ai/dsh-commands/lib/index.js"),
  ]);
  const root = new Context();
  root.plugin(Commands.default);            // 服务是**类**插件（export default）
  await new Promise((resolve) => setTimeout(resolve, 300));
  assert.ok(root.commands, "宿主没有起 commands 服务");
  return root;
}

/** 真 commands 服务 + 最小替身：插件只用 systemPrompt.section 与 logger。 */
function ctxShim(root, onSection = () => {}) {
  return {
    commands: root.commands,
    systemPrompt: { section: onSection },
    logger: { info: () => {}, warn: () => {}, error: () => {} },
    // 真 ctx 上 `get` 是服务查找入口（对未提供的服务返回 undefined，不抛）。
    // 少这一条，插件里「拿不到 workingDirectory 就原样传」的回退分支就会被悄悄走通。
    get: (name) => root.get(name),
  };
}

function fakeCli(body) {
  const dir = mkdtempSync(join(tmpdir(), "host-contract-"));
  const file = join(dir, "operator-agent");
  writeFileSync(file, `#!/bin/sh\n${body}\n`, "utf8");
  chmodSync(file, 0o755);
  return file;
}

/**
 * 拉起**真**的服务栈：fs / sessionProjections / sessions / systemPrompt / workingDirectory /
 * commands 六个宿主服务。`/op status` 的相对路径解析要落到「会话工作区」，而这件事只有
 * 真 `workingDirectory` + 真 session 投影才能证 —— 替身 ctx 只能证明「我传了什么」。
 */
async function realWorkspaceStack() {
  const specs = [
    "@deepseek-ai/dsh-fs", "@deepseek-ai/dsh-session-projection", "@deepseek-ai/dsh-session",
    "@deepseek-ai/dsh-system-prompt", "@deepseek-ai/dsh-working-directory", "@deepseek-ai/dsh-commands",
  ];
  const root = new (await fromApp("@deepseek-ai/cordis/lib/index.js")).Context();
  for (const spec of specs) {
    root.plugin((await fromApp(spec + "/lib/index.js")).default);
    await new Promise((resolve) => setTimeout(resolve, 350));
  }
  for (const service of ["sessions", "workingDirectory", "commands"]) {
    assert.ok(root.get(service), `宿主没起 ${service} 服务`);
  }
  return root;
}

test("真宿主的 commands 服务收下 /op：名字、definitionId、hint 都活在服务侧", { skip }, async () => {
  const root = await realCommandsContext();
  const sections = [];
  apply(ctxShim(root, (s) => sections.push(s)), { command: "operator-agent" });

  const listed = await root.commands.list({});
  assert.equal(listed.length, 1);
  assert.equal(listed[0].name, "op");
  assert.equal(listed[0].definitionId, "dsh-operator-agent");
  assert.equal(listed[0].input.hint, "new [run_dir] | capabilities | doctor | status [run_dir] [invocation_id] | cancel <run_dir> <invocation_id> | repair-lock <run_dir> <dead_pid> | help");
  // 真宿主上同样**不该**有自注册的提示段：说明来自 server 的 instructions，
  // 由 mcp-client 注册成 `mcp:operator`（见 dsh-mcp-client 的 registerServerContext）。
  assert.deepEqual(sections, []);
});

test("命令真的执行：宿主过一遍 normalizeResult，结果与生命周期事件都成立", { skip }, async () => {
  const root = await realCommandsContext();
  const cli = fakeCli(`cat <<'JSON'
{"ok":true,"version":"0.6.0","tool_version":1,
 "backends":{"mock":{"wired":true}},
 "runtime":{"python":"3.9.12","torch_installed":true,"triton_installed":true},
 "kernel_types_with_input_layout":["matmul"]}
JSON`);
  apply(ctxShim(root), { command: cli });

  const log = [];
  const agent = { session: { append: (type, data) => log.push(type) } };
  const out = await root.commands.execute(agent, "/op capabilities", [], new AbortController().signal);

  assert.equal(out.result.kind, "success");
  assert.ok(out.result.text.includes("算子判定层 0.6.0"), out.result.text);
  assert.deepEqual(log, ["command/run", "command/done"]);
});

test("取消由宿主在 handler 之前就挡下（真 AbortError）", { skip }, async () => {
  const root = await realCommandsContext();
  apply(ctxShim(root), { command: "/definitely/not/installed" });
  const controller = new AbortController();
  controller.abort();
  const agent = { session: { append: () => {} } };
  await assert.rejects(
    () => root.commands.execute(agent, "/op capabilities", [], controller.signal),
    (err) => err.name === "AbortError");
});

test("不认识的子命令回 error，且 error 文案非空（宿主会校验）", { skip }, async () => {
  const root = await realCommandsContext();
  apply(ctxShim(root), { command: "operator-agent" });
  const agent = { session: { append: () => {} } };
  const out = await root.commands.execute(agent, "/op nope", [], new AbortController().signal);
  assert.equal(out.result.kind, "error");
  assert.ok(out.result.text.trim().length > 0);
});
test("真宿主把 agent 交给 handler：含空格的相对路径整段到 CLI", { skip }, async () => {
  const root = await realCommandsContext();
  // 假 CLI 把收到的第三个参数（--run-dir 的值）原样回进 payload。
  const cli = fakeCli(`printf '{"ok":true,"phase":"%s"}' "$3"`);
  apply(ctxShim(root), { command: cli });
  const agent = { session: { append: () => {} } };
  const out = await root.commands.execute(agent, "/op status my runs/x", [], new AbortController().signal);

  assert.equal(out.result.kind, "success", out.result.text);
  // 断言 `目录：` 行——它是「实际读了哪个路径」的权威落点（首行那处是被假 CLI
  // 塞进 phase 字段的同一个路径，不是独立证据）。
  assert.ok(out.result.text.includes("目录：my runs/x"),
    `路径没整段到达 CLI（被切碎或被改写了）：${out.result.text}`);
});

test("engines.dsh 与**装在这台机器上的** DSH 版本相容", { skip }, async () => {
  const { evaluatePluginCompatibility, getDshRuntimeVersion, pluginCompatibilityWarning } =
    await fromApp("@deepseek-ai/dsh-app-boot/lib/index.js");
  const pkg = JSON.parse(readFileSync(join(PACKAGE_DIR, "package.json"), "utf8"));
  // 用宿主自己的判据 + 宿主自己的版本：这个范围是人手写的，装了新宿主会悄悄失配，
  // 失配**不会**在 `dsh plugin` 那一刻被拦住（那是 pnpm 透传）：装得上，但 boot 时这个
  // bundle 会被跳过、只在 stderr 留一行 `dsh: skipping profile bundle …` —— 更该提前发现。
  const issue = evaluatePluginCompatibility(pkg, {});
  assert.equal(issue, undefined,
    `engines.dsh=${JSON.stringify(pkg.engines?.dsh)} 不满足装在这台机器上的 dsh `
    + `${getDshRuntimeVersion()}：${issue ? pluginCompatibilityWarning(issue) : ""}`);
});

test("宿主读得到这张「脸」：标题/描述/图标（少一条 exports 就红）", { skip }, async () => {
  const { readPluginMeta } = await fromApp("@deepseek-ai/dsh-app-boot/lib/index.js");
  // 复刻 `link:` 安装形态：一个 node_modules/dsh-operator-agent 指向本包 —— 宿主就是
  // 拿裸包名 + 真模块解析器去读 `<包名>/package.json`、`<包名>/locale/en.json` 的，
  // 所以这条同时钉住了 `exports` 里必须有的那两个子路径。
  const home = mkdtempSync(join(tmpdir(), "plugin-meta-"));
  mkdirSync(join(home, "node_modules"), { recursive: true });
  symlinkSync(PACKAGE_DIR, join(home, "node_modules", "dsh-operator-agent"), "dir");

  const meta = readPluginMeta("dsh-operator-agent", pathToFileURL(join(home, "profile.mjs")).href);
  assert.ok(meta && meta.error === undefined, `读元数据失败：${JSON.stringify(meta)}`);

  // 期望值直接取 locale 原文：说明读到的是**我们的**字典，而不是退化的包名/描述。
  const of = (language) => JSON.parse(
    readFileSync(join(PACKAGE_DIR, "locale", `${language}.json`), "utf8")).meta;
  assert.deepEqual(meta.title, { en: of("en").title, zh: of("zh").title });
  assert.deepEqual(meta.description, { en: of("en").description, zh: of("zh").description });
  assert.notDeepEqual(meta.title, { en: "dsh-operator-agent" }, "标题退化成了裸包名");
  assert.match(meta.icon, /^data:image\/svg\+xml;base64,/);
});

/** 找到一个**能 import 判定层**的 python（显式指定 > PATH 上的 python3）。 */
function findPython() {
  const candidates = [process.env.OPERATOR_AGENT_PYTHON, "python3", "/usr/bin/python3"].filter(Boolean);
  return candidates.find((python) => {
    // 只探**公开**入口：包内布局会变（2026-10-31 分了 core/decide/execute/generate/app 五层），
    // 探 `operator_agent.mcp_server` 这种内部路径会让这条守卫随分目录静默 skip。
    // 探针必须**连 numpy 一起要**：仓库根目录就是那个包，所以系统 python3 也能
    // `import operator_agent` —— 它没有 numpy，MCP server 一启动就死，用例收到的是
    // 一句看不懂的 "Connection closed"，而不是一条「环境不具备」的 skip。
    const probe = spawnSync(python, ["-c", "import operator_agent, numpy"],
                            { cwd: REPO_ROOT, timeout: 30_000 });
    return probe.status === 0;
  });
}

test("框架验收入账后宿主仍能读回预算并绑定任务", (t) => {
  const python = findPython();
  if (!python) return t.skip("找不到能 import 判定层与 numpy 的 python（设 OPERATOR_AGENT_PYTHON 指向仓库的 .venv）");
  const run = mkdtempSync(join(tmpdir(), "framework-journal-"));
  t.after(() => rmSync(run, { recursive: true, force: true }));
  // 走**完整**的验收入口（`accept`），不再直调 `_journal_decision`：入账现在要求先有
  // 「在飞」尝试（queued/started）才能收终态，直调那条内部函数已经拿不到 job_id。
  const script = `
import sys
from pathlib import Path
from operator_agent.app import framework_accept as tool
from operator_agent.app.hitl_tools import prepare
from operator_agent.app.host_workflow import workflow_mode
from operator_agent.framework import from_run as driver

run = Path(sys.argv[1])
inputs = run.parent / (run.name + "-inputs.json")
inputs.write_text('{"model": {"device": "cpu"}, "batches": []}', encoding="utf-8")
declaration = dict(operator="softmax", precision="fp32", request="softmax", shapes=[[8, 5]])
with workflow_mode("host"):
    prepared = prepare(declaration, run, host_budget=dict(max_verifications=3, wall_clock_s=120))
driver.load_candidate = lambda run_dir, round_number: object()
driver.run_from_source = lambda *args, **kwargs: dict(
    candidate_source=dict(contract_hash=prepared["contract_hash"], source_hash="s",
                          verification_round=1),
    candidate=dict(),
    decision=dict(decision="keep_reference", reasons=[]),
    next_action=dict(action="optimize"), measurement={})
tool.accept(run, 1, inputs, backend="local")
`;
  const written = spawnSync(python, ["-B", "-c", script, run], {
    cwd: REPO_ROOT, encoding: "utf8", timeout: 30_000,
  });
  assert.ifError(written.error);
  assert.equal(written.status, 0, written.stderr);

  const events = readJournal(run);
  const jobs = events.filter(event => event.operation === "framework_accept");
  assert.deepEqual(jobs.map(event => event.kind), ["job_queued", "job_started", "job_finished"]);
  assert.equal(jobs.at(-1).framework.decision, "keep_reference");
  const opened = events.find(event => event.kind === "budget_opened");
  assert.equal(readHostTask(run).task_id, opened.budget.host_task.task_id);
  assert.equal(verifyGeneration(run).budgetRev, events.findLast(event => event.budget?.host_task).rev);
});

test("复现调用入账后宿主仍能读回验证预算", (t) => {
  const python = findPython();
  if (!python) return t.skip("找不到能 import 判定层与 numpy 的 python（设 OPERATOR_AGENT_PYTHON 指向仓库的 .venv）");
  const run = mkdtempSync(join(tmpdir(), "repro-journal-"));
  t.after(() => rmSync(run, { recursive: true, force: true }));
  const script = `
import sys
from operator_agent.app.hitl_tools import prepare
from operator_agent.app.tool_calls import run_tool_call

run = sys.argv[1]
declaration = dict(operator="relu", precision="fp32", request="relu", shapes=[[8, 5]])
prepare(declaration, run, host_budget=dict(max_verifications=3, wall_clock_s=120))
for tool, fields in (("operator_repro_observe", dict(spec={})),
                     ("operator_repro_export", dict(target_observation="a", control_observation="b"))):
    reply = run_tool_call(tool, dict(run_dir=run, verification_round=1, **fields))
    assert reply["ok"] is False and reply["error"] == "verification_refused", reply
`;
  const written = spawnSync(python, ["-B", "-c", script, run], {
    cwd: REPO_ROOT, encoding: "utf8", timeout: 30_000,
    env: { ...process.env, OPERATOR_AGENT_WORKFLOW: "host" },
  });
  assert.ifError(written.error);
  assert.equal(written.status, 0, written.stderr);
  const events = readJournal(run);
  for (const operation of ["repro_observe", "repro_export"]) {
    const jobs = events.filter(event => event.operation === operation);
    assert.deepEqual(jobs.map(event => event.kind), ["job_queued", "job_started", "job_finished"]);
    assert.equal(jobs.at(-1).result, "received");
  }
  assert.deepEqual(readHostTask(run).records, []);
  assert.equal(verifyGeneration(run).budgetRev, events.findLast(event => event.budget?.host_task).rev);
});

test("server 的 instructions 真的到达 MCP 客户端（宿主据此渲染 mcp:operator 段）", async (t) => {
  if (!APP) return t.skip("找不到 DSH 安装（设 DSH_APP_ROOT 后可跑）");
  const python = findPython();
  if (!python) return t.skip("找不到能 import 判定层与 numpy 的 python（设 OPERATOR_AGENT_PYTHON 指向仓库的 .venv）");

  // 用**宿主自己依赖的那个** SDK 客户端起真 server：这条验的是「说明真的过线」，
  // 而不是「我们在源码里写了 instructions」。
  const [{ Client }, { StdioClientTransport }] = await Promise.all([
    fromApp("@modelcontextprotocol/client/dist/index.mjs"),
    fromApp("@modelcontextprotocol/client/dist/stdio.mjs"),
  ]);
  const client = new Client({ name: "contract", version: "0" }, { capabilities: {} });
  await client.connect(new StdioClientTransport({
    command: python,
    args: ["-m", "operator_agent.app.mcp_server"],
    cwd: REPO_ROOT,
    // 2026-12-08：旧内层循环退役，`legacy` 工作流模式随之退役 —— 正式路径只剩 host，
    // 这里验的就是 host 那份说明真的过线。
    env: { PATH: process.env.PATH, HOME: process.env.HOME },
  }));
  try {
    const text = client.getInstructions() ?? "";
    assert.ok(text.includes("eligibility"), `instructions 没到客户端：${text.slice(0, 120)}`);
    assert.ok(text.includes("hold_for_measurement"), "冲突处置那条丢了");
    // DSH 默认 maxInstructionBytes = 32768：超了宿主会直接拒绝连接（不是截断）。
    assert.ok(Buffer.byteLength(text) < 32 * 1024, `instructions 超了宿主上限：${Buffer.byteLength(text)}`);
    const { tools } = await client.listTools();
    const names = tools.map((x) => x.name);
    // 退役的工具不许再出现（2026-12-08）。
    for (const retired of ["operator_run", "operator_repair", "operator_bench"]) {
      assert.ok(!names.includes(retired), `退役工具还在工具面里：${retired}`);
    }
  } finally {
    await client.close();
  }
});

test("环境还指着已退役的 legacy 工作流 ⇒ server 拒绝服务那条工具面", async (t) => {
  const python = findPython();
  if (!python) return t.skip("找不到能 import 判定层与 numpy 的 python（设 OPERATOR_AGENT_PYTHON 指向仓库的 .venv）");

  const [{ Client }, { StdioClientTransport }] = await Promise.all([
    fromApp("@modelcontextprotocol/client/dist/index.mjs"),
    fromApp("@modelcontextprotocol/client/dist/stdio.mjs"),
  ]);
  const client = new Client({ name: "contract", version: "0" }, { capabilities: {} });
  await client.connect(new StdioClientTransport({
    command: python,
    args: ["-m", "operator_agent.app.mcp_server"],
    cwd: REPO_ROOT,
    env: { PATH: process.env.PATH, HOME: process.env.HOME, OPERATOR_AGENT_WORKFLOW: "legacy" },
  }));
  try {
    // 必须**报错**，不能静默降级到 host：旧启动器会把普通验证读成整段运行的结果，
    // 而没有任何东西会红。
    await assert.rejects(() => client.listTools(), "legacy 模式没有拒绝服务工具面");
  } finally {
    await client.close();
  }
});

test("host 模式暴露的工具面就是清单里的 host_tools（不多不少）", async (t) => {
  const python = findPython();
  if (!python) return t.skip("找不到能 import 判定层与 numpy 的 python（设 OPERATOR_AGENT_PYTHON 指向仓库的 .venv）");

  // 期望值从**清单**来，不是手抄一遍：这条验的正是「Python 侧构建期声明的工具面」
  // 与「server 在 host 模式下真正暴露的工具面」是不是同一件事。
  const manifest = JSON.parse(readFileSync(new URL("../manifest.json", import.meta.url), "utf8"));

  const [{ Client }, { StdioClientTransport }] = await Promise.all([
    fromApp("@modelcontextprotocol/client/dist/index.mjs"),
    fromApp("@modelcontextprotocol/client/dist/stdio.mjs"),
  ]);
  const client = new Client({ name: "contract", version: "0" }, { capabilities: {} });
  await client.connect(new StdioClientTransport({
    command: python,
    args: ["-m", "operator_agent.app.mcp_server"],
    cwd: REPO_ROOT,
    env: { PATH: process.env.PATH, HOME: process.env.HOME, OPERATOR_AGENT_WORKFLOW: "host" },
  }));
  try {
    const { tools } = await client.listTools();
    assert.deepEqual(tools.map((x) => x.name).sort(), [...manifest.host_tools].sort());
    for (const [name, fields] of [
      ["operator_repro_observe", ["spec"]],
      ["operator_repro_export", ["target_observation", "control_observation"]],
    ]) {
      const schema = tools.find(tool => tool.name === name).inputSchema;
      assert.deepEqual(schema.required, ["run_dir", "verification_round", ...fields]);
      assert.equal(schema.additionalProperties, false);
      assert.equal(schema.properties.wait.type, "boolean");
      assert.ok(!manifest.read_only_tools.includes(name));
    }
    // 训练复现是**另一种形状**：它自己开一个新任务目录，不挂在已绑定的算子任务上，
    // 所以没有 verification_round，多一个 device。它的 schema 走 Python 侧的特判 ——
    // 特判的地方必须被钉住，否则改坏了只有真机才发现。
    {
      const name = "operator_training_repro_export";
      const schema = tools.find(tool => tool.name === name).inputSchema;
      assert.deepEqual(schema.required, ["run_dir", "snapshot", "defect_file"]);
      assert.equal(schema.additionalProperties, false);
      assert.ok(!("verification_round" in schema.properties));
      assert.deepEqual(schema.properties.device.enum, ["cpu", "cuda"]);
      assert.equal(schema.properties.run_dir.type, "string");
      assert.ok(!manifest.read_only_tools.includes(name));
    }
    // legacy 的生成入口在正式路径上不该出现：那是第二条生成路径。
    for (const legacy of manifest.legacy_tools) {
      assert.ok(!tools.some((x) => x.name === legacy), `${legacy} 不该出现在 host 面上`);
    }
  } finally {
    await client.close();
  }
});

test("真 session + 真 workingDirectory：相对 run_dir 按**会话工作区**解析", { skip }, async () => {
  const root = await realWorkspaceStack();
  const cli = fakeCli(`printf '{"ok":true,"phase":"%s"}' "$3"`);
  apply(ctxShim(root), { command: cli });

  // 会话的 cwd 是 header 里的（GUI 建会话时由 workspace 层强制要求，缺了会被判 invalid）。
  const session = await root.sessions.create("workspace-probe", {
    meta: { cwd: "/workspace/operatorAgent" },
  });
  assert.equal(root.workingDirectory.get(session), "/workspace/operatorAgent",
    "真 workingDirectory 没拿到会话工作区");

  const agent = { session, append: () => {} };
  const out = await root.commands.execute(
    agent, "/op status runs/some-dir", [], new AbortController().signal);

  assert.equal(out.result.kind, "success", out.result.text);
  assert.ok(out.result.text.includes("目录：/workspace/operatorAgent/runs/some-dir"),
    `相对路径没落到会话工作区：${out.result.text}`);
});
