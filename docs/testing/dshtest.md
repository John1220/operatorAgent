# dshtest：与开发 GUI 隔离的 DSH 验收实例

> 目的：让「改插件」和「跑验收」变成两件互不影响的事。

## 0. 为什么需要它

开发 agent 跑在 `~/.dsh/profiles/desktop`，而那个 profile 用 `link:` 指向本仓库
（`~/.dsh/profiles/desktop/package.json` → `dsh-operator-agent: link:…/integrations/dsh-operator`）。
于是插件仓库、正在运行的 GUI、验收用的会话是同一份东西：

- 进程内插件在**启动时**解析（`name: dsh-operator-agent` 是个裸包名，绑 realpath）；
- MCP 子进程按**当前 patch** 拉起。

两者可以差好几代而不自知。2026-12-06 的实况就是：Python 已经只写任务账本，进程内插件
仍在读 `host-task.json`，每次事件提交都以 `ENOENT … lstat` 收场 —— 报错指向一个文件，
而不是「两侧不是同一代」这个事实（现在绑定期会以 `host_task_version` /
`host_task_ledger` / `host_task_legacy` 明确拒绝，见第 4 节）。

`dshtest` 把两层拆开：

| | 开发 GUI（`~/.dsh`） | 验收实例（`$DSHTEST_HOME`） |
| --- | --- | --- |
| 插件代码 | 仓库软链，改一步就变 | `snapshots/<版本>-<内容哈希>/` 的**只读快照** |
| 配置 | `profiles/desktop/cordis.patch.yml`（手工维护） | `accept.patch.json`（每次 `up` 重新生成） |
| profile 文件 | 会被改，需要备份/回滚 | **不写**：用随发行版的 `web` profile + `--patch` overlay |
| 会话/凭据 | `~/.dsh` | `$DSHTEST_HOME/home` |
| 端口 | GUI 自己的 | 独立 `--port` |

## 1. 三步

```sh
cd integrations/dsh-operator

# ① 取快照（会核对 JS 清单与 Python 判定层是否同代）
node bin/dshtest.mjs pack

# ② 起实例（独立 DSH_HOME + 独立端口；凭据从 ~/.dsh 复制一份，可用 --no-credentials 关掉）
node bin/dshtest.mjs up --port 3181 \
  --provider aliyun --model deepseek-v4.1-flash-1017 --reasoning-effort high \
  --providers docs/testing/dshtest-providers.example.json \
  --gpu 5   # 等价于 --env OPERATOR_AGENT_REQUIRED_GPU=5

# ③ 收工
node bin/dshtest.mjs down
```

`up` 成功后会打印 `http://127.0.0.1:<port>/?token=…`。打开它，在**那个页面**里跑：

- `/op capabilities` —— 必须打 `工具契约：23`（或当前清单号）；
- `/op doctor` —— CLI / MCP / 契约 / 版本配对四条一起看。

**这两个斜杠命令才是「进程内插件真的执行了」的证据**：`up` 只证明组合被加载、服务在听。
若 `/op capabilities` 打出的契约号与 `dshtest status` 里的清单号不同，说明实例加载的不是
快照 —— 先 `dshtest doctor`，它会指出是哪一条对不上。

## 2. 边界（它不做什么）

- **不碰 `~/.dsh`**：`DSH_HOME` 指到 `$DSHTEST_HOME/home`。凭据是**复制**一份
  `~/.dsh/.credentials.yaml` 到 `$DSHTEST_HOME/`（0600），不是共享。
- **不写任何 profile 的 `cordis.patch.yml`**：两条插件记录通过 `--patch` overlay 插入。
  验收结束删掉 `$DSHTEST_HOME` 就干净了，没有残留覆盖需要回滚。
- **不装包**：快照是 `package.json` 的 `files` 清单的副本（与 npm 发布会装出来的东西同一份），
  没有 `pnpm add` 步骤，也就没有"装到一半"的状态。
- **不跑 GPU、不调模型**：只有你在页面里发消息时才会调用模型。

## 3. 升级与回滚

- 升级 = 在仓库改完 → `dshtest down` → `dshtest pack` → `dshtest up`。
  新快照名带内容哈希，旧快照还在 `$DSHTEST_HOME/snapshots/` 里，要回滚就
  `dshtest up` 前把 `state.json` 的 `snapshot` 指回旧目录（或直接留一个旧
  `$DSHTEST_HOME`）。
- `dshtest status` 打三样东西：快照版本 + 工具契约、Python 实际版本与加载路径、打包时的
  仓库 rev。`工作树有未提交改动` 时快照是**当时文件**的副本，不是 HEAD —— 这一行别忽略。

## 4. 绑定期拒绝码（插件侧）

进程内插件在 `operator_prepare` / `operator_resume` 绑定任务时先握手，对不上就拒判，
不会等到读文件才炸：

| code | 含义 | 处置 |
| --- | --- | --- |
| `host_task_version` | 任务由另一代 `tool_version` 写出 | 重启宿主让插件与 Python 对齐，或在全新目录重新 prepare |
| `host_task_ledger` | 账本里没有 `budget_opened` | 同上；这是「另一代 Python」的目录 |
| `host_task_legacy` | 只有 `host-task.json` 的老任务 | 本插件不再驱动它，用 `operator_status` 只读查看 |
| `host_task_layout` | 缺 `run.json` | 目录不是 `operator_prepare` 写的，或已被移动 |
| `host_task_identity` | `task_id` / `policy_hash` 与模型账本不符 | 两个目录混了，别混用 |

## 5. 已知限制

- **Python 侧是"指向"而不是"快照"**：`--python` / `--python-root` 默认取仓库的
  `.venv` 与源码树。要真正冻结判定层，用同一个提交建一个独立 venv 再指过去。
  `pack` 会核对清单里的 `package_version` / `tool_version`，所以「指错树」是当场失败，
  不是跑到一半失败。
- **GPU pin 要自己传**：`--gpu 5`（或 `--env OPERATOR_AGENT_REQUIRED_GPU=5` 等三条）。
  `dshtest` 不去读 desktop 的 patch —— 那正是要被解耦的东西。
- **provider 必须连定义一起给**。随发行版的 `web` 模板只声明 `deepseek-official`；写
  `--provider aliyun` 却不给 `--providers`，`agent-default-model` 会指向一个这个家目录里
  不存在的 provider —— 直到第一次模型调用才炸。`dshtest` 因此把 `--provider` 与
  `--providers` 绑成一对（`docs/testing/dshtest-providers.example.json` 里有 aliyun 的
  完整样例；`apiKeyEnv` 指向 `~/.dsh/.credentials.yaml` 的 `refs` 键名，`up` 会把凭据复制过去）。
- **API key 走环境引用**：`apiKeyEnv: ALIYUN_API_KEY` 由 DSH 的凭据系统解析，key 本身不进
  patch、不进日志、不进 `state.json`。
- **实例是 `web` profile**：没有 Desktop 的窗口/托盘，插件页等功能由 web 面提供。