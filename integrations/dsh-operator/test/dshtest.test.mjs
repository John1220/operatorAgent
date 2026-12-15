/**
 * `dshtest` 的**纯逻辑**部分：快照、配对、patch 渲染。
 *
 * 这里刻意不启动 DSH、不调 Python —— 起实例那一步要真进程与端口，属于人工/runbook
 * 的范畴；能被自动化反复验证的是「快照里有什么」「从哪加载」「版本对不对」这三件事。
 */
import assert from "node:assert/strict";
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";

import {
  assertFromSnapshot, assertPaired, expandFiles, probePython, readProviders, renderPatch, snapshot,
  taskEnv, treeHash,
} from "../bin/dshtest.mjs";

function packageFixture(t, files = { "index.mjs": "export const x = 1;\n" }) {
  const dir = mkdtempSync(join(tmpdir(), "dshtest-pkg-"));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const declared = ["index.mjs", "manifest.json", "bin/setup.mjs", "locale/*.json", "examples/v07/**"];
  writeFileSync(join(dir, "package.json"), JSON.stringify({ name: "dsh-operator-agent",
    version: "0.2.11", files: declared }));
  writeFileSync(join(dir, "manifest.json"), JSON.stringify({ schema: "dsh-operator-manifest-v1",
    package_version: "0.7.2", tool_version: 23, tools: [] }));
  mkdirSync(join(dir, "bin")); writeFileSync(join(dir, "bin/setup.mjs"), "// setup\n");
  mkdirSync(join(dir, "locale")); writeFileSync(join(dir, "locale/zh.json"), "{}\n");
  mkdirSync(join(dir, "examples/v07"), { recursive: true });
  writeFileSync(join(dir, "examples/v07/demo.mjs"), "// demo\n");
  mkdirSync(join(dir, "test")); writeFileSync(join(dir, "test/spec.test.mjs"), "// never copied\n");
  for (const [name, body] of Object.entries(files)) writeFileSync(join(dir, name), body);
  return dir;
}

test("files 的三种形态都能展开，字面路径缺失就跳过", t => {
  const dir = packageFixture(t);
  const found = expandFiles(dir, ["index.mjs", "bin/setup.mjs", "locale/*.json", "examples/v07/**", "README.md"])
    .map(file => file.slice(dir.length + 1)).sort();
  assert.deepEqual(found, ["bin/setup.mjs", "examples/v07/demo.mjs", "index.mjs", "locale/zh.json"]);
});

test("快照只复制 files 里声明的东西 —— 测试目录不会混进去", t => {
  const dir = packageFixture(t);
  const root = mkdtempSync(join(tmpdir(), "dshtest-home-"));
  t.after(() => rmSync(root, { recursive: true, force: true }));
  const snap = snapshot(dir, root);
  assert.equal(snap.packageVersion, "0.2.11");
  assert.match(snap.dir, /0\.2\.11-[0-9a-f]{8}$/);
  assert.equal(readFileSync(join(snap.dir, "examples/v07/demo.mjs"), "utf8"), "// demo\n");
  assert.throws(() => readFileSync(join(snap.dir, "test/spec.test.mjs")), { code: "ENOENT" });
});

test("改一个字节就换快照名（内容哈希，不是时间戳）", t => {
  const dir = packageFixture(t);
  const first = treeHash(dir, expandFiles(dir, ["index.mjs", "manifest.json"]));
  writeFileSync(join(dir, "index.mjs"), "export const x = 2;\n");
  const second = treeHash(dir, expandFiles(dir, ["index.mjs", "manifest.json"]));
  assert.notEqual(first, second);
});

test("打包期配对：契约或判定层版本对不上就拒绝，并说清两边的数字", () => {
  const manifest = { tool_version: 23, package_version: "0.7.2" };
  assert.equal(assertPaired(manifest, { tool_version: 23, version: "0.7.2" }), true);
  assert.throws(() => assertPaired(manifest, { tool_version: 22, version: "0.7.2" }),
    error => error.exitCode === 2 && /工具契约 22 ≠ 清单 23/.test(error.message));
  assert.throws(() => assertPaired(manifest, { tool_version: 23, version: "0.7.1" }),
    error => error.exitCode === 2 && /判定层版本 0\.7\.1/.test(error.message));
});

test("Python 探测把三样身份读回来；非零退出给可读的失败", () => {
  const ok = probePython({ python: "python3", root: "/repo", exec: (command, argv) => {
    assert.equal(command, "python3");
    assert.match(argv[1], /sys\.path\.insert/);
    return { status: 0, stdout: '{"version": "0.7.2", "tool_version": 23, "file": "/repo/operator_agent/__init__.py", "python": "3.12.16"}\n', stderr: "" };
  } });
  assert.deepEqual(ok, { version: "0.7.2", tool_version: 23,
    file: "/repo/operator_agent/__init__.py", python: "3.12.16" });
  assert.throws(() => probePython({ python: "python3", root: "/repo",
    exec: () => ({ status: 1, stdout: "", stderr: "ModuleNotFoundError: operator_agent" }) }),
  error => error.exitCode === 3 && /ModuleNotFoundError/.test(error.message));
});

test("patch 把两条记录插进来，operator-tools 从快照加载而不是仓库", t => {
  const root = mkdtempSync(join(tmpdir(), "dshtest-patch-"));
  t.after(() => rmSync(root, { recursive: true, force: true }));
  const snapshotDir = join(root, "snapshots/0.2.11-abcdef12");
  const entries = renderPatch({ snapshotDir, install: "/app/app.asar",
    python: "/repo/.venv/bin/python", pythonRoot: "/repo", port: 3181,
    provider: "aliyun", model: "deepseek-v4.1-flash-1017", env: { OPERATOR_AGENT_REQUIRED_GPU: "5" } });
  const flat = entries.flatMap(entry => entry.insert ?? [entry]);
  const byId = Object.fromEntries(flat.map(entry => [entry.id, entry]));
  assert.equal(byId.webserver.config.port, 3181);
  assert.equal(byId["agent-default-model"].config.provider, "aliyun");
  assert.equal(byId["operator-tools"].name, join(snapshotDir, "index.mjs"));
  assert.equal(byId["operator-tools"].config.hostModelBudget && Object.keys(byId["operator-tools"].config.hostModelBudget).length, 0);
  assert.equal(byId["mcp-operator"].config.env.OPERATOR_AGENT_WORKFLOW, "host");
  assert.equal(byId["mcp-operator"].config.env.PYTHONPATH, "/repo");
  assert.equal(byId["mcp-operator"].config.env.OPERATOR_AGENT_REQUIRED_GPU, "5");
  assert.match(byId["mcp-operator"].name, /app\.asar\/node_modules\/@deepseek-ai\/dsh-mcp-client/);
  assert.equal(assertFromSnapshot(entries, snapshotDir, "/repo"), true);
});

test("不自证「从仓库加载」：指回仓库树的 patch 会被拒", () => {
  const entries = renderPatch({ snapshotDir: "/opt/operatorAgent-repo/integrations/dsh-operator",
    install: "/app/app.asar", python: "python3", pythonRoot: "/repo", port: 3181, env: {} });
  assert.throws(() => assertFromSnapshot(entries, "/home/.dsh-test/snapshots/0.2.11-abcdef12",
    "/opt/operatorAgent-repo"), /没有从快照加载/);
});
test("GPU pin 走便捷参数，其余环境变量走 --env，坏写法当场拒绝", () => {
  assert.deepEqual(taskEnv({ gpu: 5 }), { OPERATOR_AGENT_REQUIRED_GPU: "5" });
  assert.deepEqual(taskEnv({ gpu: "5", "gpu-uuid": "GPU-abc", "gpu-name": "NVIDIA H20",
    env: ["A=1", "B=x=y"] }), { A: "1", B: "x=y",
    OPERATOR_AGENT_REQUIRED_GPU: "5", OPERATOR_AGENT_REQUIRED_GPU_UUID: "GPU-abc",
    OPERATOR_AGENT_REQUIRED_GPU_NAME: "NVIDIA H20" });
  assert.deepEqual(taskEnv({}), {});
  assert.throws(() => taskEnv({ env: ["NOVALUE"] }), error => error.exitCode === 64);
});

test("provider 要连定义一起给：缺 baseURL/apiKeyEnv/models 就当场拒绝", t => {
  const dir = mkdtempSync(join(tmpdir(), "dshtest-prov-"));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const file = join(dir, "providers.json");
  writeFileSync(file, JSON.stringify({ _comment: "说明键不算 provider",
    aliyun: { apiKeyEnv: "ALIYUN_API_KEY", api: "openai-responses", baseURL: "https://example/v1",
      models: [{ id: "m" }] } }));
  assert.deepEqual(Object.keys(readProviders(file)), ["aliyun"]);
  writeFileSync(file, JSON.stringify({ broken: { apiKeyEnv: "X", models: [] } }));
  assert.throws(() => readProviders(file), error => error.exitCode === 3 && /缺 baseURL/.test(error.message));
  assert.throws(() => readProviders(join(dir, "missing.json")), error => error.exitCode === 3);
});

test("给了 provider 就把它和默认模型一起写进 patch（顺序：provider 定义先于引用）", () => {
  const entries = renderPatch({ snapshotDir: "/home/.dsh-test/snapshots/0.2.12-abcdef12",
    install: "/app/app.asar", python: "python3", pythonRoot: "/repo", port: 3181,
    provider: "aliyun", model: "deepseek-v4.1-flash-1017", reasoningEffort: "high",
    providers: { aliyun: { baseURL: "/v1", apiKeyEnv: "ALIYUN_API_KEY", models: [] } }, env: {} });
  const ids = entries.map(entry => entry.id ?? "insert");
  assert.ok(ids.indexOf("llm-pi-ai") < ids.indexOf("agent-default-model"));
  const flat = entries.flatMap(entry => entry.insert ?? [entry]);
  assert.deepEqual(flat.find(entry => entry.id === "agent-default-model").config,
    { provider: "aliyun", model: "deepseek-v4.1-flash-1017", reasoningEffort: "high" });
  assert.equal(flat.find(entry => entry.id === "llm-pi-ai").config.providers.aliyun.apiKeyEnv, "ALIYUN_API_KEY");
});
