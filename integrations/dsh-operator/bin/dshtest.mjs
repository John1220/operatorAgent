#!/usr/bin/env node
/**
 * `dshtest` —— 一个**独立于开发 GUI** 的 DSH 验收实例。
 *
 * 为什么需要它：开发 agent 跑在 `~/.dsh/profiles/desktop` 里，而那个 profile 用
 * `link:` 指向本仓库 —— 于是"改插件"和"跑验收"是同一个进程的两件事。进程内插件在
 * 启动时解析、MCP 子进程按 patch 拉起，两者可以差好几代而不自知（2026-12-06 实况：
 * Python 已只写账本，JS 还在读 `host-task.json`）。
 *
 * 这里的做法把两层拆开：
 *
 *   1. **插件代码取快照**。`pack` 把 `package.json` 的 `files` 拷进
 *      `$DSHTEST_HOME/snapshots/<版本>-<内容哈希>/`；实例只从快照加载，仓库后续的编辑
 *      不会流进正在跑的验收。要升级就重新 `pack` 一次，版本号会变。
 *   2. **实例不碰任何 profile**。它用随发行版交付的 `web` profile，加一份 `--patch`
 *      overlay 把两条插件记录**插进去**；`DSH_HOME` 指向 `$DSHTEST_HOME`，与 `~/.dsh`
 *      完全隔离。不改别人 profile 的 `cordis.patch.yml`，也就不需要备份、不需要回滚。
 *
 * 它**不做**的事：不跑 GPU、不调模型、不装包、不碰 `~/.dsh`。模型只有在你给它
 * `--provider/--model` 并在 GUI 里选一次时才会被调用。
 *
 * 用法：
 *   dshtest pack [--python <exe>] [--python-root <dir>] [--home <dir>]
 *   dshtest up   [--port 3181] [--provider aliyun --model <id>] [--no-credentials]
 *                [--env K=V ...] [--gpu 5 [--gpu-uuid <uuid>] [--gpu-name <name>]]
 *   dshtest status
 *   dshtest down
 *   dshtest doctor
 */
import { createHash } from "node:crypto";
import { spawn, spawnSync } from "node:child_process";
import {
  closeSync, copyFileSync, existsSync, mkdirSync, openSync, readdirSync, readFileSync,
  rmSync, statSync, writeFileSync, chmodSync,
} from "node:fs";
import { dirname, isAbsolute, join, relative, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { homedir } from "node:os";

export const STATE_SCHEMA = "dshtest-state-v1";
export const INSTANCE_SCHEMA = "dshtest-instance-v1";
const PACKAGE = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const DEFAULT_INSTALL = "/Applications/DSH NEXT.app/Contents/Resources/app.asar";
const DEFAULT_ELECTRON = "/Applications/DSH NEXT.app/Contents/MacOS/DSH NEXT";

const fail = (message, code = 1) => {
  const error = new Error(message);
  error.exitCode = code;
  throw error;
};

/** `files` 里只有三种形态：字面路径、`dir/*.ext`、`dir/**`。别假装支持完整 glob。 */
export function expandFiles(packageDir, patterns) {
  const out = new Set();
  for (const pattern of patterns) {
    if (pattern.includes("**")) {
      const root = pattern.slice(0, pattern.indexOf("/**"));
      const walk = (dir) => {
        for (const entry of readdirSync(dir, { withFileTypes: true })) {
          const path = join(dir, entry.name);
          if (entry.isDirectory()) walk(path); else out.add(path);
        }
      };
      walk(join(packageDir, root));
      continue;
    }
    if (pattern.includes("*")) {
      const slash = pattern.lastIndexOf("/");
      const dir = join(packageDir, pattern.slice(0, slash));
      const suffix = pattern.slice(slash + 1).replace(/^\*/, "");
      for (const name of readdirSync(dir)) {
        if (name.endsWith(suffix)) out.add(join(dir, name));
      }
      continue;
    }
    const path = join(packageDir, pattern);
    if (existsSync(path)) out.add(path);
  }
  return [...out].sort();
}

/** 内容哈希：相对路径 + 字节，排序后进 sha256。换任何字节就换快照名。 */
export function treeHash(packageDir, files) {
  const digest = createHash("sha256");
  for (const file of files) {
    digest.update(relative(packageDir, file).split("\\").join("/"));
    digest.update("\0");
    digest.update(readFileSync(file));
    digest.update("\0");
  }
  return digest.digest("hex");
}

/**
 * 复制一份快照。只复制 `files` —— 与 npm 发布同一份清单，所以"快照里有什么"
 * 和"装出来有什么"是同一件事，不会出现测试用到了 `test/` 里的东西。
 */
export function snapshot(packageDir, destination) {
  const manifest = JSON.parse(readFileSync(join(packageDir, "package.json"), "utf8"));
  const files = expandFiles(packageDir, manifest.files ?? []);
  if (!files.some(file => file.endsWith("/index.mjs"))) fail("package.json 的 files 里没有 index.mjs");
  const hash = treeHash(packageDir, files);
  const dir = join(destination, `${manifest.version}-${hash.slice(0, 8)}`);
  rmSync(dir, { recursive: true, force: true });
  for (const file of files) {
    const target = join(dir, relative(packageDir, file));
    mkdirSync(dirname(target), { recursive: true });
    copyFileSync(file, target);
  }
  return { dir, hash, files: files.length, packageVersion: manifest.version };
}

/** 读 Python 侧的身份：版本、工具契约、加载的是哪棵树。 */
export function probePython({ python, root, exec = spawnSync }) {
  const script = [
    "import json, sys",
    `sys.path.insert(0, ${JSON.stringify(root)})`,
    "import operator_agent",
    "from operator_agent.app.hitl_tools import TOOL_VERSION",
    "print(json.dumps({'version': getattr(operator_agent, '__version__', None),",
    "  'tool_version': TOOL_VERSION, 'file': operator_agent.__file__,",
    "  'python': sys.version.split()[0]}))",
  ].join("\n");
  const run = exec(python, ["-c", script], { encoding: "utf8", env: { PATH: process.env.PATH ?? "" } });
  if (run.status !== 0) {
    fail(`Python 探测失败（${python}）：${(run.stderr || run.stdout || "").trim().split("\n").slice(-3).join(" ")}`, 3);
  }
  try {
    return JSON.parse(String(run.stdout).trim().split("\n").pop());
  } catch {
    fail(`Python 探测没有返回 JSON：${String(run.stdout).slice(0, 200)}`, 3);
  }
}

/**
 * 打包期配对检查：插件清单与 Python 判定层必须同代。
 *
 * 这是最便宜的一次拦截 —— 一次 `pack` 就能发现"仓库里 JS 与 Python 不是同一个提交"，
 * 而不是等到验收中途读文件才炸。
 */
export function assertPaired(manifest, pythonFacts) {
  const problems = [];
  if (pythonFacts.tool_version !== manifest.tool_version) {
    problems.push(`工具契约 ${pythonFacts.tool_version} ≠ 清单 ${manifest.tool_version}`);
  }
  if (pythonFacts.version !== manifest.package_version) {
    problems.push(`判定层版本 ${pythonFacts.version} ≠ 清单 ${manifest.package_version}`);
  }
  if (problems.length) fail(`JS 与 Python 不是同一代，拒绝打包：\n  - ${problems.join("\n  - ")}\n`
    + `  清单：${join(PACKAGE, "manifest.json")}\n  Python：${pythonFacts.file}`, 2);
  return true;
}

/** 渲染 `--patch` overlay：两条记录**插入**，不改任何 profile 文件。 */
export function renderPatch({ snapshotDir, install, python, pythonRoot, port, provider, model, providers,
  reasoningEffort, env }) {
  const entries = [
    { id: "webserver", config: { host: "127.0.0.1", port } },
    { id: "web-runtime", config: { openBrowser: false, printUrl: true } },
  ];
  // 随发行版的 web 模板只认它自带的 deepseek-official；要指别的 provider，必须连定义一起给 ——
  // 否则 `agent-default-model` 会指向一个这个家目录里不存在的 provider，直到第一次调用才炸。
  if (providers) entries.push({ id: "llm-pi-ai", config: { providers } });
  if (provider && model) {
    entries.push({ id: "agent-default-model", config: {
      provider, model, ...(reasoningEffort ? { reasoningEffort } : {}) } });
  }
  entries.push({ insert: [
    { id: "mcp-operator", name: join(install, "node_modules/@deepseek-ai/dsh-mcp-client/lib/index.js"),
      config: {
        serverName: "operator", transport: "stdio", command: python,
        args: ["-m", "operator_agent.app.mcp_server"], cwd: pythonRoot,
        toolCallTimeoutMs: 3_600_000, failOnStartupError: false,
        env: { OPERATOR_AGENT_WORKFLOW: "host", PYTHONPATH: pythonRoot, ...env },
      } },
    { id: "operator-tools", name: join(snapshotDir, "index.mjs"),
      config: { command: python, args: ["-m", "operator_agent"], timeoutMs: 60_000,
        env: { PYTHONPATH: pythonRoot }, hostModelBudget: {} } },
  ] });
  return entries;
}

/** 实例只从快照加载：这条是 dshtest 的全部意义，值得单独断言。 */
export function assertFromSnapshot(entries, snapshotDir, repo = PACKAGE) {
  const flat = entries.flatMap(entry => entry.insert ?? [entry]);
  const tools = flat.find(entry => entry.id === "operator-tools");
  if (!tools?.name) fail("patch 里没有 operator-tools 的 name —— 它会在 profile 里按包名解析");
  if (!resolve(tools.name).startsWith(resolve(snapshotDir) + "/")) {
    fail(`operator-tools 没有从快照加载：${tools.name}（快照 ${snapshotDir}）`);
  }
  if (resolve(tools.name).startsWith(resolve(repo) + "/") && !resolve(snapshotDir).startsWith(resolve(repo) + "/")) {
    fail(`operator-tools 指向仓库树本身：${tools.name}`);
  }
  return true;
}

function parse(argv) {
  const out = { _: [], env: [] };
  for (let index = 0; index < argv.length; index += 1) {
    const arg = argv[index];
    if (!arg.startsWith("--")) { out._.push(arg); continue; }
    const key = arg.slice(2);
    if (key === "no-credentials") { out.credentials = false; continue; }
    const value = argv[index + 1];
    if (value === undefined || value.startsWith("--")) fail(`缺参数值：${arg}`, 64);
    index += 1;
    if (key === "env") out.env.push(value); else out[key] = value;
  }
  return out;
}

const home = options => resolve(options.home ?? process.env.DSHTEST_HOME ?? join(homedir(), ".dsh-test"));
const readJson = (path, fallback = null) => {
  try { return JSON.parse(readFileSync(path, "utf8")); } catch { return fallback; }
};

function gitRev(dir) {
  const run = spawnSync("git", ["-C", dir, "rev-parse", "--short", "HEAD"], { encoding: "utf8" });
  if (run.status !== 0) return null;
  const dirty = spawnSync("git", ["-C", dir, "status", "--porcelain"], { encoding: "utf8" });
  return { rev: String(run.stdout).trim(), dirty: Boolean(String(dirty.stdout ?? "").trim()) };
}

function cmdPack(options) {
  const root = home(options);
  const manifest = JSON.parse(readFileSync(join(PACKAGE, "manifest.json"), "utf8"));
  const python = options.python ?? (existsSync(join(PACKAGE, "../../.venv/bin/python"))
    ? resolve(PACKAGE, "../../.venv/bin/python") : "python3");
  const pythonRoot = resolve(options["python-root"] ?? resolve(PACKAGE, "../.."));
  const facts = probePython({ python, root: pythonRoot });
  assertPaired(manifest, facts);
  const snap = snapshot(PACKAGE, join(root, "snapshots"));
  const state = {
    schema: STATE_SCHEMA, packed_at: new Date().toISOString(), home: root,
    snapshot: { dir: snap.dir, hash: snap.hash, files: snap.files, package_version: snap.packageVersion },
    manifest: { tool_version: manifest.tool_version, package_version: manifest.package_version },
    python: { command: python, root: pythonRoot, ...facts },
    repo: { dir: PACKAGE, ...gitRev(PACKAGE) },
  };
  mkdirSync(root, { recursive: true });
  writeFileSync(join(root, "state.json"), JSON.stringify(state, null, 2) + "\n");
  console.log(`✓ 快照 ${relative(root, snap.dir)}（${snap.files} 个文件，${snap.hash.slice(0, 12)}）`);
  console.log(`  插件 ${snap.packageVersion} · 工具契约 ${manifest.tool_version} · Python ${facts.version} (${facts.python})`);
  console.log(`  配对：判定层 ${manifest.package_version}（清单）↔ ${facts.version}（实际）`);
  if (state.repo.dirty) console.log("  ⚠ 仓库工作树有未提交改动：快照取的是当前文件，不是 HEAD");
  return 0;
}

const sleep = ms => Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, ms);

/**
 * 安装目录在 `app.asar` 里时，普通 node 的 `existsSync` 看不见 —— 那不是一个目录。
 * 用 Electron 自己的 asar 感知 fs 探一次，比"先启动再看报错"省一轮。
 */
function probeExists(electron, path) {
  if (!path.includes(".asar")) return existsSync(path);
  const run = spawnSync(electron, ["-e", `process.exit(require('node:fs').existsSync(${JSON.stringify(path)})?0:1)`],
    { env: { ...process.env, ELECTRON_RUN_AS_NODE: "1" }, stdio: "ignore" });
  return run.status === 0;
}

/** 判据侧的环境变量：GPU pin 三件套走便捷参数，其余用 `--env K=V` 逐个给。 */
export function taskEnv(options = {}) {
  const env = {};
  for (const pair of options.env ?? []) {
    const at = pair.indexOf("=");
    if (at < 1) fail(`--env 要写成 K=V：${pair}`, 64);
    env[pair.slice(0, at)] = pair.slice(at + 1);
  }
  if (options.gpu !== undefined) env.OPERATOR_AGENT_REQUIRED_GPU = String(options.gpu);
  if (options["gpu-uuid"] !== undefined) env.OPERATOR_AGENT_REQUIRED_GPU_UUID = String(options["gpu-uuid"]);
  if (options["gpu-name"] !== undefined) env.OPERATOR_AGENT_REQUIRED_GPU_NAME = String(options["gpu-name"]);
  return env;
}

/** `--providers <file>`：`{ "<providerId>": { baseURL, apiKeyEnv, api, models:[…] } }`。 */
export function readProviders(path) {
  let parsed;
  try { parsed = JSON.parse(readFileSync(resolve(path), "utf8")); }
  catch (error) { fail(`读不到 providers 文件 ${path}：${error.message}`, 3); }
  const map = parsed?.providers ?? parsed;
  if (!map || typeof map !== "object" || Array.isArray(map) || !Object.keys(map).length) {
    fail(`providers 文件要是 { "<id>": { baseURL, apiKeyEnv, models } } 形状：${path}`, 3);
  }
  for (const [id, value] of Object.entries(map)) {
    if (id.startsWith("_")) continue; // `_comment` 之类的说明键不是 provider
    if (!value?.baseURL || !value?.apiKeyEnv || !Array.isArray(value?.models)) {
      fail(`provider ${id} 缺 baseURL / apiKeyEnv / models（这三个缺一个都会在调用时才炸）`, 3);
    }
  }
  return Object.fromEntries(Object.entries(map).filter(([id]) => !id.startsWith("_")));
}

async function cmdUp(options) {
  const root = home(options);
  const state = readJson(join(root, "state.json"));
  if (!state) fail(`${root} 里没有快照；先跑 dshtest pack`, 2);
  const running = readJson(join(root, "instance.json"));
  if (running && alive(running.pid)) fail(`实例已经在跑（pid ${running.pid} · ${running.url}）；先 dshtest down`, 2);
  const install = process.env.DSH_INSTALL_DIR ?? DEFAULT_INSTALL;
  const electron = process.env.DSH_TEST_ELECTRON ?? DEFAULT_ELECTRON;
  const entry = join(install, "node_modules/@deepseek-ai/dsh/lib/bin.js");
  if (!probeExists(electron, entry)) fail(`找不到 DSH 入口 ${entry}；用 DSH_INSTALL_DIR 指定安装目录`, 3);
  if (!existsSync(electron)) fail(`找不到 Electron 可执行文件 ${electron}；用 DSH_TEST_ELECTRON 指定`, 3);
  const port = Number(options.port ?? 3181);
  if (options.provider && !options.providers) {
    fail(`指定了 --provider ${options.provider} 却没给 --providers <file>：随发行版的 web 模板里只有 deepseek-official，`
      + "别的 provider 必须连 baseURL / apiKeyEnv / models 一起声明，否则第一次模型调用才失败。", 64);
  }
  const providers = options.providers ? readProviders(options.providers) : undefined;
  const entries = renderPatch({
    snapshotDir: state.snapshot.dir, install, python: state.python.command,
    pythonRoot: state.python.root, port,
    provider: options.provider, model: options.model, providers,
    reasoningEffort: options["reasoning-effort"],
    env: taskEnv(options),
  });
  assertFromSnapshot(entries, state.snapshot.dir);
  const patchPath = join(root, "accept.patch.json");
  writeFileSync(patchPath, JSON.stringify(entries, null, 2) + "\n");
  mkdirSync(join(root, "logs"), { recursive: true });
  const log = join(root, "logs", `instance-${new Date().toISOString().replace(/[:.]/g, "-")}.log`);
  const fd = openSync(log, "a");
  const credentials = join(root, ".credentials.yaml");
  if (options.credentials !== false) {
    const source = join(homedir(), ".dsh", ".credentials.yaml");
    if (existsSync(source)) {
      copyFileSync(source, credentials);
      chmodSync(credentials, 0o600);
    } else console.log("  ⚠ 没有可复制的 ~/.dsh/.credentials.yaml；实例起来后需要在 GUI 里配一次账号");
  }
  const child = spawn(electron, [entry, "--profile", "web", "--patch", patchPath], {
    cwd: root, detached: true, stdio: ["ignore", fd, fd],
    env: { ...process.env, ELECTRON_RUN_AS_NODE: "1", DSH_HOME: join(root, "home"),
      DSH_TELEMETRY_DISABLED: "1", ELECTRON_NO_ATTACH_CONSOLE: "1" },
  });
  child.unref();
  const instance = { schema: INSTANCE_SCHEMA, pid: child.pid, port, patch: patchPath, log,
    snapshot: state.snapshot, started_at: new Date().toISOString() };
  writeFileSync(join(root, "instance.json"), JSON.stringify(instance, null, 2) + "\n");
  console.log(`… 启动中 pid ${child.pid}，端口 ${port}，日志 ${relative(root, log)}`);
  const deadline = Date.now() + 60_000;
  let url = "";
  while (Date.now() < deadline) {
    const text = existsSync(log) ? readFileSync(log, "utf8") : "";
    const match = new RegExp(`http://127\\.0\\.0\\.1:${port}\\S*`).exec(text);
    if (match) { url = match[0]; break; }
    if (!alive(child.pid)) break;
    sleep(400);
  }
  if (!url) {
    const tail = existsSync(log) ? readFileSync(log, "utf8").trim().split("\n").slice(-12).join("\n") : "";
    fail(`实例没有在 60s 内给出 URL（pid ${alive(child.pid) ? "仍在" : "已退出"}）：\n${tail}`, 4);
  }
  // 日志里出现 URL 只说明它打印了；再探一次，要求它真的在听（303 = 带 token 的首次跳转）。
  const probe = await fetch(url, { redirect: "manual" }).then(response => response.status).catch(() => 0);
  if (probe !== 303 && probe !== 200) fail(`实例打印了 URL 但探测返回 ${probe || "连接失败"}：${url}`, 4);
  instance.url = url;
  instance.http = probe;
  writeFileSync(join(root, "instance.json"), JSON.stringify(instance, null, 2) + "\n");
  console.log(`✓ 实例就绪 ${url}（HTTP ${probe}）`);
  console.log(`  DSH_HOME=${join(root, "home")}（与 ~/.dsh 隔离）`);
  console.log(`  插件快照 ${state.snapshot.package_version} · 工具契约 ${state.manifest.tool_version}`);
  return 0;
}

function alive(pid) {
  if (!pid) return false;
  try { process.kill(pid, 0); return true; } catch { return false; }
}

function cmdDown(options) {
  const root = home(options);
  const instance = readJson(join(root, "instance.json"));
  if (!instance) { console.log("没有在跑的实例"); return 0; }
  if (alive(instance.pid)) {
    try { process.kill(instance.pid, "SIGTERM"); } catch { /* already gone */ }
    for (let index = 0; index < 50 && alive(instance.pid); index += 1) {
      sleep(100);
    }
    if (alive(instance.pid)) { try { process.kill(instance.pid, "SIGKILL"); } catch { /* gone */ } }
  }
  rmSync(join(root, "instance.json"), { force: true });
  console.log(`✓ 实例已停（pid ${instance.pid}）`);
  return 0;
}

function cmdStatus(options) {
  const root = home(options);
  const state = readJson(join(root, "state.json"));
  const instance = readJson(join(root, "instance.json"));
  if (!state) { console.log(`未打包：${root}`); return 0; }
  console.log(`家目录：${root}`);
  console.log(`快照：${relative(root, state.snapshot.dir)} · 插件 ${state.snapshot.package_version}`
    + ` · 工具契约 ${state.manifest.tool_version} · 打包于 ${state.packed_at}`);
  console.log(`Python：${state.python.version} / 契约 ${state.python.tool_version}（${state.python.file}）`);
  if (state.repo?.rev) console.log(`仓库：${state.repo.rev}${state.repo.dirty ? "（有未提交改动）" : ""}`);
  if (!instance) console.log("实例：未启动");
  else console.log(`实例：${alive(instance.pid) ? "运行中" : "已退出"} pid ${instance.pid} · ${instance.url ?? "无 URL"}`);
  return 0;
}

function cmdDoctor(options) {
  const root = home(options);
  const state = readJson(join(root, "state.json"));
  if (!state) fail(`${root} 里没有快照；先跑 dshtest pack`, 2);
  const problems = [];
  const note = (ok, text) => { console.log(`${ok ? "✓" : "✗"} ${text}`); if (!ok) problems.push(text); };
  const install = process.env.DSH_INSTALL_DIR ?? DEFAULT_INSTALL;
  const electron = process.env.DSH_TEST_ELECTRON ?? DEFAULT_ELECTRON;
  const entries = renderPatch({
    snapshotDir: state.snapshot.dir, install, python: state.python.command,
    pythonRoot: state.python.root, port: Number(options.port ?? 3181), env: {},
  });
  try { assertFromSnapshot(entries, state.snapshot.dir); note(true, `插件从快照加载：${relative(root, state.snapshot.dir)}`); }
  catch (error) { note(false, error.message); }
  if (resolve(state.snapshot.dir).startsWith(resolve(PACKAGE) + "/")) {
    note(false, "快照落在仓库树里 —— 家目录不要指回仓库");
  } else note(true, "快照不在仓库树里");
  const facts = probePython({ python: state.python.command, root: state.python.root });
  note(facts.tool_version === state.manifest.tool_version,
    `Python 契约 ${facts.tool_version} ${facts.tool_version === state.manifest.tool_version ? "=" : "≠"} 清单 ${state.manifest.tool_version}`);
  note(facts.version === state.manifest.package_version,
    `Python 版本 ${facts.version} ${facts.version === state.manifest.package_version ? "=" : "≠"} 配对的判定层 ${state.manifest.package_version}`);
  if (state.repo?.dirty) note(true, "⚠ 打包时仓库有未提交改动：快照是当时文件的副本，不是 HEAD");
  const snapshots = join(root, "snapshots");
  if (existsSync(snapshots)) {
    const names = readdirSync(snapshots).filter(name => name !== relative(snapshots, state.snapshot.dir));
    if (names.length) console.log(`  （另有 ${names.length} 份旧快照：${names.slice(0, 5).join(" / ")}${names.length > 5 ? " …" : ""}）`);
  }
  if (problems.length) { console.log(`\n${problems.length} 项待修`); return 1; }
  console.log("\n实例环境自检通过");
  return 0;
}

export async function main(argv = process.argv.slice(2)) {
  const options = parse(argv);
  const command = options._[0];
  if (!command || command === "help" || command === "--help") {
    console.log(readFileSync(fileURLToPath(import.meta.url), "utf8").split("*/")[0]
      .split("\n").slice(1).join("\n"));
    return 0;
  }
  const commands = { pack: cmdPack, up: cmdUp, down: cmdDown, status: cmdStatus, doctor: cmdDoctor };
  if (!commands[command]) fail(`未知子命令 ${command}（pack / up / down / status / doctor）`, 64);
  return await commands[command](options);
}

if (process.argv[1] && resolve(process.argv[1]) === resolve(fileURLToPath(import.meta.url))) {
  try { process.exitCode = await main(); }
  catch (error) {
    console.error(`✗ ${error.message}`);
    process.exitCode = error.exitCode ?? 1;
  }
}