"""MCP stdio server：host 工具面与兼容的 legacy 工具面。

为什么是这个形态（`docs/dsh-plugin-evaluation.md` §6.2 / §9.6）：

DSH 的插件必须是 Cordis 的 ESM 模块，而本仓是 Python —— 两者之间**官方支持**的接缝只有
两个：`ctx.subprocess` 与 MCP。MCP 这条不需要写任何 JS：宿主侧加一条
`@deepseek-ai/dsh-mcp-client` 配置行，工具就以 `mcp__<serverName>__<tool>` 出现。

**没有引第三方 SDK**：MCP 的 stdio 传输就是「一行一个 JSON-RPC 2.0 消息」，用标准库足够，
与本仓「控制面零第三方依赖」的立场一致（也避免把 `mcp` 包变成新的部署前提）。

协议面（只实现会被用到的哪些，其余显式报错，不假装支持）：

    initialize                 → 版本协商 + capabilities.tools
    notifications/initialized  → 无响应（通知没有 id）
    notifications/cancelled    → 请求取消对应的前台 worker；通知不响应
    ping                       → {}
    tools/list                 → 当前工作流的 JSON Schema（改了要重启进程）
    tools/call                 → 转发给 hitl_tools；拒绝时 isError=true + 可归因的文本

硬约束：**stdout 只许走协议行**。任何别的 print 都会把流打断（DSH 那条 `id` 校验会报
「流错位」），所以这里在启动时把 `sys.stdout` 换成 stderr，只在 `_emit` 里用真正的 stdout。
这与 `remote_scripts/runner_server.py` 的写法同源（同一个教训：doc 60）。

用法：

    python -m operator_agent.app.mcp_server            # 宿主通过 stdio 驱动
    python -m operator_agent.app.mcp_server --selftest # 不依赖宿主，自己走一遍握手（给人看）
"""

from __future__ import annotations

import io
import json
import sys
import queue
import signal
import threading
from pathlib import Path
from typing import Any, BinaryIO, Optional, TextIO

from .. import __version__
from ..core.task_declaration import SUPPORTED_PRECISIONS
from ..app.hitl_tools import (TOOL_VERSION, ToolError, autonomous_status, cancel_task,
                         check_verify_options, verify_option_schema,
                         normalize_declaration, capabilities, prepare, profile, verify)
from ..execute.fake_backend.config import PROFILES, SCENARIOS
from .tool_calls import (TRAINING_REPRO_SELECT_TOOL, TRAINING_REPRO_TOOL,
                         TRAINING_REPRO_VERIFY_TOOL)

SERVER_NAME = "operator"
SERVER_VERSION = __version__

#: 本 server 认的协议版本（新→旧）。协商时：客户端给的支持就用它的，
#: 不支持就回自己最新的一个 —— SDK 会据此决定是否继续。
SUPPORTED_PROTOCOLS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05", "2024-10-07")

#: 给模型的**使用说明**，走 `initialize` 的 `instructions` 字段。
#:
#: 为什么放这儿而不是写进 DSH 宿主插件：任何 MCP 客户端都会把 server 的 instructions
#: 渲染进上下文（DSH 把它做成 `mcp:operator` 提示段，order 取 `MCP_SERVERS`），所以这段
#: 规则只有**一处**来源，不会和工具描述、设计文档漂成三个版本；换客户端也照样在。
#: 长度上限由客户端定（DSH 默认 `maxInstructionBytes` 32 KiB），这里保持精简。


HOST_INSTRUCTIONS = """\
算子工具 workflow=host，DSH 名称 mcp__operator__*。你负责组装上下文、写核和迭代，插件执行判定，不调模型。
operator_prepare 冻结契约和预算。显式传 operator、precision，缺项见 explicit_declaration_required 的
missing_fields。不确定时先用 operator_normalize 起草并核对。仅验正确性设 stop_after=L2。
仅性能基线传 seed_source 源码。从零实现或修错时省略，复现原稿用 operator_verify 的 code 或 code_file。

写核前必须调用 operator_context(phase=generate,backend=实际后端)，按契约、ABI 和生成规约核对
参数名、dtype、shape 和 strides。可选模板和领域指导不能覆盖契约。完整源码用
operator_verify(code=..., candidate_origin=outer) 验证。真卡用 backend=ssh 和已授权目标。
离线用 fake 与 Python/NumPy，始终 test_only。
失败后用 operator_context(phase=repair,verification_round=返回的 round,backend=实际后端)
读取同轮反馈，修改并复验。repair_evidence 若含编译位置，先看完整源码对应行及其输入；
数值失败按布局和同输入对照缩小范围。未执行的用例没有数值结论。诊断仅供参考。route 与 eligibility 一起读。
conflict.action=hold_for_measurement 时先恢复观测资格。validity=degraded/unknown 时不报收益、不调参。

固定 GPU 的任务保持 SSH 后端，复现时省略 gpu 继承固定卡。host_gpu_busy 时等待释放，
不要立即重复派发或切换 mock。已明确编译或数值失败的候选须修改后再提交。
提交前清除占位代码，核对指针推进、运行时步长和边界掩码。

遇到缺少稳定小用例的 L2 数值问题，可以按需复现。先从 repair context 获取该轮的复现材料，
用 operator_repro_observe 调查单个输入，保留稳定触发和通过对照，再把两次观测的标识交给
operator_repro_export。导出自检只验证缺陷版；拿到修复版后由独立评测器用同一份测试复验。
修复后仍走完整验证及适用的框架验收。

用户已有训练快照与缺陷版 Linear dX 实现时，用新会话和新的绝对 run_dir 调用
operator_training_repro_export(snapshot, defect_file, run_dir)。这是单次有界复现任务，
导出包用 python -m operator_agent.repro.evaluate --case <artifact_dir> --fix <fixed.py> 独立复验。
本地用 device=cpu，CUDA 真卡用 device=cuda；SSH 传用户授权的 host。

用户给的是**采集目录**（capture.json 与 sample-*.npz）而非快照时，先用
operator_training_repro_select(capture_dir, defect_file, run_dir) 选样：在目标设备上
挑出触发差异的样本与通过的对照，产出可导入的快照。选样必须在目标卡上做 —— CPU 与 GPU
数值不同，要求 CUDA 输入的候选在 CPU 上进不了算子。选样与导出各用一个新的绝对目录。

导出之后改候选：把修复版源码（入口 kernel(dY, W)）交给
operator_training_repro_verify(run_dir, code) 复验。它回传逐用例的坏点数、最大偏差与
首个坏点 —— 按这些证据改，再复验。它与独立终评同一把尺子。补丁落在该任务的 fixes/ 下，
回归包与回执在导出目录里。

**复验通过 ≠ 链做完了**：真正的判据是**预留的额外输入**（会话期间不在盘上），复验通过后
**不封账** —— 封账与交付由会话外的独立终评决定。额度是**任务级**的：task_timeout 与
max_candidates 在选样那步冻结，各步共消耗。

完整通过 L2 且有 selected_gpu 时可用 operator_profile(run_dir,verification_round,backend=ssh,host=实际目标)
采集 NCU。每任务限 2 次，每次至多 300 秒，与 L3 互斥且单独计次。缓存和时钟不受控，收益由独立 L3 判定。
operator_context 用 phase=optimize 读摘要，用 phase=profile_detail 加同轮 verification_round、profile_id
分页读明细，按 next_offset 续读，无需重复采样。
做前后对照时，在 optimize 登记 metric_prediction，用 experiment_id 验子代。终评前采集子代，
operator_context(phase=profile_compare,experiment_id,parent_profile_id,profile_id,verification_round)
以子代轮次和两份报告检查假设，收益单看 L3。

完整 L2 通过后，使用同一源码再次 operator_verify(verification_purpose=final) 完成独立
终评。保留原 backend 和目标，SSH 必填 host。final 可省略 code 和 code_file，自动复验账本
最快合格源码或最近完整 L2 通过版。显式换版需源码和 override_reason。固定清单任务按
candidate_progress.next_candidate 逐项验证，清单完成才终评，文件编号与验证轮号独立。

契约声明了框架验收（operator_prepare 的 framework_accept 判据块）时，独立终评**不是**
最后一步：终评回包与 operator_resume 会给出同一份 next_action=run_framework_accept 与
next_context，里面是已冻结的输入清单、适配器、测量参数和执行目标，缺的那几格列在
missing。照它调用 operator_framework_accept(verification_round=终评那一轮)，不要凭记忆
拼参数，也不要跳过它直接交付。决定为 adopt_candidate / keep_reference 才进入交付；
证据不足（insufficient_evidence）时用**同一份候选**重测，不要改源码；超时或取消后先用
operator_status 查 framework_receipt 的 attempt 状态，再按同一份 next_context 重跑。

交付源码或链接、验证结论和报告链接，按要求提供完整源码。说明范围、限制、失败原因与后续操作。
按需展开证据细节。用量为总结前快照，结算以模型账本为准。
解释数值容差时遵循该回执的具体判据，不把单独超过 atol 说成必然失败：
当前元素比较失败要求绝对误差同时超过 atol 与相对容差 rtol*abs(reference)，
其他 oracle/套件仍以实际工具回执为准，不把有限测试通过扩大为任意输入域证明。
失败、取消、未知和已发生的调用均保留，不能靠新建目录重置同一任务预算。
operator_status 查询任务账本与最后已证明正确的候选；这不代表它性能最佳。
恢复已有任务用 operator_resume，不要重新 prepare。读取 next_action/next_context，再按需取
领域材料；保留原 task_id、契约、deadline 和所有已花额度，不自动清理未知在飞 owner。

验证次数与墙钟由插件跨调用约束。标准 DSH profile 的 hostModelBudget 在成功绑定任务后，
为主模型请求发送前预留调用次数及输出 token；失败/取消不退款，恢复不增加额度。
准备绑定前和辅助模型调用不计入该任务预算，费用保持未知。同一会话同时只执行一个任务；
原轮 final 后的汇总也计入任务预算，轮次结束后可以讨论已有结果，讨论按 DSH 正常计费。
普通讨论只使用只读算子工具，不得继续旧任务 verify。用户在新一轮明确要求运行另一项任务或测试新 case 时，
由你判断意图并直接 prepare 全新目录，无需用户输入命令；新预算只属于独立任务。
解释结果、查询状态或含糊的“继续”不代表新任务要求；意图不明时先澄清。
同一轮不能自动循环建立新任务、换目录重试耗尽任务或修改原判据补额度。
用户的自然语言新任务要求与本轮 prepare 即为自动切换；/op new 仅保留为可选手动入口。
预算耗尽时如实停止；本轮结束后可以讨论，但旧任务额度不增加。用户可直接 /op status 查会话状态，
或 /op status <run_dir> 查预算、源码和报告，或 /op cancel 取消验证，
这些旁路命令不调用模型。改变冻结判据需用户明确要求，并按支持边界开启新任务。
operator_cancel(run_dir, invocation_id) 取消在飞验证或复现，随后查 status 确认 worker 清理。
工具取消不自动终止整个 DSH 会话；宿主取消也不证明服务商已停止执行/计费。
"""

_REPRO_ARGUMENTS = {
    'run_dir': {'type': 'string', 'description': '已有的有界 host 任务目录'},
    'verification_round': {'type': 'integer', 'minimum': 1,
                           'description': '已完成且具有 L2 数值失败证据的原验证轮次'},
    'backend': {'type': 'string', 'enum': ['local', 'ssh'], 'default': 'local'},
    'host': {'type': 'string', 'description': 'SSH 复现使用已获授权的目标'},
    'port': {'type': 'integer', 'minimum': 1, 'maximum': 65535},
    'user': {'type': 'string'},
    'key_path': {'type': 'string'},
    'remote_python': {'type': 'string', 'description': '远端含所需依赖的解释器路径'},
    'remote_root': {'type': 'string', 'description': '一次性远端目录的可选根路径'},
    'gpu': {'type': 'string', 'description': 'SSH 复现选择的 GPU 索引或 UUID'},
    'timeout': {'type': 'number', 'minimum': 1, 'maximum': 300, 'default': 60},
    'wait': {'type': 'boolean', 'default': True,
             'description': 'false = 异步提交，通过 operator_status 或 operator_cancel 管理 invocation_id'},
}
_REPRO_TOOLS = {
    'operator_repro_observe': (
        '用一份确定性输入观测已封存的失败候选，同冻结参考与容差比较。'
        '成功返回 observation_id，可用两个观测的结果建立触发和对照。',
        {'spec': {'type': 'object', 'description': 'repair context 的复现输入规格'}}),
    'operator_repro_export': (
        '从同一失败轮次的两份已观测输入导出回归测试并在缺陷版自检，交给独立评测器复验。',
        {'target_observation': {'type': 'string', 'description': '稳定触发的 observation_id'},
         'control_observation': {'type': 'string', 'description': '稳定通过的 observation_id'}}),
    TRAINING_REPRO_TOOL: (
        '从训练快照冻结 Linear 输入梯度的目标和通过对照，在缺陷版上各执行两次并导出复验包。',
        {'snapshot': {'type': 'string', 'description': '训练快照 JSON 文件路径'},
         'defect_file': {'type': 'string', 'description': '缺陷版 Python 文件，入口为 kernel(dY, W)'}}),
    TRAINING_REPRO_SELECT_TOOL: (
        '在目标设备上从采集目录里挑出**触发**差异的样本与**通过**的对照，产出可导入的快照。'
        '选样必须在目标卡上做：CPU 与 GPU 的数值并不相同。要求 CUDA 输入的候选在 CPU 上进不了算子。',
        {'capture_dir': {'type': 'string', 'description': '采集目录（含 capture.json 与 sample-*.npz）'},
         'defect_file': {'type': 'string', 'description': '缺陷版 Python 文件，入口为 kernel(dY, W)'}}),
    TRAINING_REPRO_VERIFY_TOOL: (
        '用导出的回归包复验一份候选修复版，回传逐用例的数值证据（坏点数、最大偏差、首个坏点）。'
        '判定与独立终评同一把尺子：这里通过，终评不会给相反的结论。',
        {'code': {'type': 'string', 'description': '候选修复版源码，入口为 kernel(dY, W)'},
         'artifact_dir': {'type': 'string', 'description': '回归包目录；省略时取本任务最后一次导出'}}),
}

#: 训练复现那三步共用的**任务额度**。它不是「这次调用超时多少」，而是「这次任务
#: 一共还能用多少」：开局冻结一次，选样 / 导出 / 复验共同消耗。
_TASK_BUDGET_ARGUMENTS = {
    'task_timeout': {'type': 'number', 'minimum': 60, 'maximum': 7200, 'default': 1800,
                     'description': '整条训练复现任务的总时限（秒）；开局冻结，各步共同消耗'},
    'max_candidates': {'type': 'integer', 'minimum': 1, 'maximum': 10, 'default': 3,
                       'description': '本任务最多提交几个候选修复版（用尽即拒绝）'},
}

#: 执行参数（后端、目标主机、卡、超时）。训练复现那三个工具共用这一份。
_EXECUTION_ARGUMENTS = {key: value for key, value in _REPRO_ARGUMENTS.items()
                        if key not in ('run_dir', 'verification_round')}


def _repro_schema(name):
    fields = _REPRO_TOOLS[name][1]
    if name in (TRAINING_REPRO_SELECT_TOOL, TRAINING_REPRO_VERIFY_TOOL):
        required = ['run_dir', 'capture_dir', 'defect_file'] if name == TRAINING_REPRO_SELECT_TOOL \
            else ['run_dir', 'code']
        properties = {**_EXECUTION_ARGUMENTS, **fields, **_TASK_BUDGET_ARGUMENTS}
        properties['run_dir'] = {'type': 'string', 'description':
                                 ('新的绝对训练复现目录' if name == TRAINING_REPRO_SELECT_TOOL
                                  else '导出训练复现的任务目录')}
        properties['device'] = {'type': 'string', 'enum': ['cpu', 'cuda'], 'default': 'cpu',
                                'description': 'SSH 重放使用 cuda'}
        return dict(type='object', additionalProperties=False, required=required, properties=properties)
    required = ['run_dir', 'verification_round', *fields]
    properties = {**_REPRO_ARGUMENTS, **fields}
    if name == TRAINING_REPRO_TOOL:
        required.remove('verification_round')
        properties.pop('verification_round')
        properties['run_dir'] = {'type': 'string', 'description': '新的绝对训练复现目录'}
        properties['device'] = {'type': 'string', 'enum': ['cpu', 'cuda'], 'default': 'cpu',
                                'description': 'SSH 重放使用 cuda'}
        properties.update(_TASK_BUDGET_ARGUMENTS)
    return dict(type='object', additionalProperties=False, required=required, properties=properties)


def _check_repro_arguments(name, arguments):
    if not isinstance(arguments, dict):
        raise ToolError('invalid_repro_arguments', 'Repro tool arguments must be an object.')
    schema = _repro_schema(name)
    unexpected = arguments.keys() - schema['properties'].keys()
    missing = set(schema['required']) - arguments.keys()
    if unexpected or missing:
        raise ToolError('invalid_repro_arguments',
                        f'Missing fields: {sorted(missing)}. Unexpected fields: {sorted(unexpected)}.')
    if name not in (TRAINING_REPRO_TOOL, TRAINING_REPRO_SELECT_TOOL, TRAINING_REPRO_VERIFY_TOOL):
        verification_round = arguments['verification_round']
        if type(verification_round) is not int or verification_round < 1:
            raise ToolError('invalid_repro_arguments', 'verification_round must be a positive integer.')
    for field, definition in _REPRO_TOOLS[name][1].items():
        if field not in arguments:
            continue
        expected = {'object': dict, 'string': str}[definition['type']]
        if not isinstance(arguments[field], expected):
            raise ToolError('invalid_repro_arguments', f"{field} must be a {definition['type']} value.")
    backend = arguments.get('backend', 'local')
    if backend not in ('local', 'ssh'):
        raise ToolError('invalid_repro_arguments', 'Repro backend must be local or ssh.')
    if backend == 'ssh':
        host = arguments.get('host')
        if not isinstance(host, str) or not host or host.startswith('-'):
            raise ToolError('invalid_repro_arguments', 'SSH repro requires an authorized host.')
    if name in (TRAINING_REPRO_TOOL, TRAINING_REPRO_SELECT_TOOL, TRAINING_REPRO_VERIFY_TOOL):
        device = arguments.get('device', 'cpu')
        if device not in ('cpu', 'cuda') or (backend == 'ssh' and device != 'cuda'):
            raise ToolError('invalid_repro_arguments', 'Use cpu or cuda locally, and cuda for SSH.')
        if backend == 'local' and arguments.get('gpu'):
            raise ToolError('invalid_repro_arguments', 'Select a local CUDA device with CUDA_VISIBLE_DEVICES.')
        task_timeout = arguments.get('task_timeout', 1800)
        if type(task_timeout) not in (int, float) or not 60 <= task_timeout <= 7200:
            raise ToolError('invalid_repro_arguments', 'task_timeout must be between 60 and 7200 seconds.')
        max_candidates = arguments.get('max_candidates', 3)
        if type(max_candidates) is not int or not 1 <= max_candidates <= 10:
            raise ToolError('invalid_repro_arguments', 'max_candidates must be between 1 and 10.')


HOST_TOOLS = frozenset(('operator_prepare', 'operator_resume', 'operator_context', 'operator_verify',
                        'operator_profile', 'operator_status', 'operator_cancel',
                        'operator_capabilities', 'operator_normalize',
                        'operator_framework_accept', *_REPRO_TOOLS))

#: 不消耗模型预算的工具：只读，或只做本地状态迁移。
#: JS 的模型门靠它区分「这次调用要不要预留额度」。这张表此前是 JS 里的第三个手抄
#: 副本（`host-model-budget.mjs` 的 `READ_ONLY`）—— 与工具面同源、随清单发出去，
#: 才能保证「工具面变了，门也跟着变」。
READ_ONLY_TOOLS = frozenset(('operator_capabilities', 'operator_status',
                             'operator_resume', 'operator_context',
                             'operator_normalize', 'operator_framework_accept'))

#: 会把会话绑定到某个任务的工具。绑定之后其余工具才被允许 —— JS 侧的三处
#: 「BINDS / BIND_TOOLS」都是这张表的手抄副本。
BIND_TOOLS = frozenset(('operator_prepare', 'operator_resume'))

#: 构建期清单的 schema 号。工具面一变就换号。
MANIFEST_SCHEMA = 'dsh-operator-manifest-v1'

#: 清单落在 JS 包目录里：它是 Python 与 JS 两个产物之间的握手凭据，必须随包一起发。
#: 只有 `--emit-manifest` 与守卫会用到这个路径，**运行期不读它** —— Python 自己就是来源。
MANIFEST_PATH = Path(__file__).resolve().parents[2] / 'integrations' / 'dsh-operator' / 'manifest.json'


def build_manifest() -> dict:
    """构建期清单：工具面、版本、身份哈希。**由本函数生成，不许手改。**

    为什么需要它：JS 侧手抄过一份工具名单（`host-model-budget.mjs` 的 `TASK_TOOLS`），
    与这里的 `HOST_TOOLS` 一字不差地各存一份。Python 改了工具面，JS 那份不会响 ——
    而那份名单是**模型预算门**的判据，落后了那道门就会守着一个已经不存在的工具集，
    看起来一切正常。清单把「手抄两份」换成「生成一份 + 两侧对账」。
    """
    from .. import __version__ as package_version
    from ..core.run_contract import digest
    rows = [{'name': tool['name'],
             'host': tool['name'] in HOST_TOOLS,
             'schema_hash': digest(tool['inputSchema'])}
            for tool in sorted(_tool_definitions(host_mode=True),
                              key=lambda item: item['name'])]
    return {
        'schema': MANIFEST_SCHEMA,
        'package_version': package_version,
        'tool_version': TOOL_VERSION,
        'tools_hash': digest(rows),
        'host_tools': sorted(HOST_TOOLS),
        # 定义了、但**不该**出现在正式路径上的工具。JS 侧要靠它验「legacy 入口没漏出去」，
        # 不靠手抄一份排除名单 —— 那是又一份会漂的表。
        'legacy_tools': sorted({tool['name'] for tool in _tool_definitions(host_mode=False)}
                               - HOST_TOOLS),
        'read_only_tools': sorted(READ_ONLY_TOOLS),
        'bind_tools': sorted(BIND_TOOLS),
        'tools': rows,
    }


def manifest_problems(manifest: dict) -> list:
    """清单自洽性检查。**不抛错**，返回问题清单（守卫与握手都用它）。"""
    problems = []
    if not isinstance(manifest, dict):
        return ['manifest 不是一个对象']
    if manifest.get('schema') != MANIFEST_SCHEMA:
        problems.append(f"schema 不是 {MANIFEST_SCHEMA!r}: {manifest.get('schema')!r}")
    rows = manifest.get('tools')
    if not isinstance(rows, list) or not rows:
        return problems + ['manifest.tools 必须是条目非空的数组']
    names = [row.get('name') for row in rows if isinstance(row, dict)]
    if len(set(names)) != len(names):
        problems.append('工具名在清单里重复')
    # 每个 host 工具都必须真的被定义 —— 否则「名单里说有」与「实际能调用」两件事会分家。
    undefined = sorted(set(manifest.get('host_tools') or ()) - set(names))
    if undefined:
        problems.append(f'清单声明的 host 工具没有定义: {undefined}')
    marked = {row.get('name') for row in rows if row.get('host') is True}
    if marked != set(manifest.get('host_tools') or ()):
        problems.append(f"host 标记与 host_tools 清单不一致: {sorted(marked)}")
    for key in ('read_only_tools', 'bind_tools'):
        stray = sorted(set(manifest.get(key) or ()) - set(names))
        if stray:
            problems.append(f'{key} 里有未定义的工具: {stray}')
    return problems


def _host_mode():
    from .host_workflow import enabled
    return enabled()


def _guard_host_tool(name):
    """面外工具当场拒绝，并说清是「不存在」还是「这个面不开」。

    2026-12-08 旧内层循环退役后，这两件事要分开说：`operator_run` 这类名字
    **根本没有这个工具**了 —— 报 `host_workflow_only` 会让宿主以为「换个面就有」，
    然后在没有那条路的版本里空转。
    """
    if _host_mode() and name not in HOST_TOOLS:
        defined = {tool['name'] for tool in _tool_definitions(host_mode=False)}
        if name not in defined:
            raise ToolError('unknown_tool',
                            f'没有这个工具: {name}（旧内层循环已于 2026-12-08 退役）')
        raise ToolError('host_workflow_only', 'This profile uses host-owned generation and verification.')

_SHAPES = {"type": "array", "minItems": 1,
           "items": {"type": "array", "minItems": 1,
                     "items": {"type": "integer", "minimum": 0}},
           "description": "形状分布：matmul 是 [M,N,K]，逐元素/归一化是 [M,N]"}

#: 候选来源。**闭合词表只有一处来源**（`hitl_tools.CANDIDATE_ORIGINS`），schema 与实现
#: 各写一份就是「工具说收 A、实现只认 B」。省略 ⇒ 回包记 `undeclared`，不是省略这一格。
#: 2026-12-08：旧内层循环退役，产品不再产出 `inner_fixer` / `inner_coder`。
#: 词表**不收窄** —— 历史回执按这套词表读过，收窄会让旧记录读不出来；留着这两项
#: 只是允许（不可信的）声明，不是承认产品还能产出它们。
_ORIGIN_DESCRIPTION = ("这份源码是谁写的（归因用，**不进判据**）：outer = 你/人写的，"
                           "inner_fixer = 旧内层修复模型改的（该路径已于 2026-12-08 退役，"
                           "现在只可能来自历史记录或外部声明），"
                           "inner_coder = 本仓生成器产的（同样已退役）。省略则回包记 undeclared。"
                           "**如实填**：这一格是用来事后区分「裸写」与「走过 spec/技能注入」的，"
                           "不是为了好看 —— 自己写的核填 outer，不要填 inner_coder。")


def _tool_definitions(host_mode=None) -> list[dict]:
    # `host_mode` 可显式传入：构建期清单要按**正式路径**（host 模式）枚举，
    # 否则 resume/context 这两个只在 host 模式下暴露的工具会缺席，清单就会
    # 声称一套、实际另一套。
    host_mode = _host_mode() if host_mode is None else bool(host_mode)
    definitions = [
        {
            "name": "operator_prepare",
            "description": ("把一个算子任务冻结成可复算的「回合」：返回契约哈希、契约自带的"
                            "输入、必须参与的 case。之后用 operator_verify 判定候选源码。"
                            "不跑 GPU、不调 LLM；判据（容差/反作弊）不可由本工具放宽。"),
            "inputSchema": {
                "type": "object",
                "additionalProperties": False,
                "required": ["request", "shapes", "operator", "precision", "run_dir"],
                "properties": {
                    "request": {"type": "string",
                                "description": "保留原任务语义及验证范围。算子类型与精度须显式声明。"},
                    "shapes": _SHAPES,
                    "run_dir": {"type": "string", "description": "回合目录（绝对路径更好；调用方拥有布局）"},
                    # `operator` / `precision` 没有默认值：本层不做关键词推断，缺了就拒绝。
                    "operator": {"type": "string",
                                 "description": ("算子类型（闭合词表：matmul / softmax / layernorm / "
                                                 "relu / attention / fused_layernorm_residual 等）。"
                                                 "**必填** —— 不再从 request 的关键词推断。"
                                                 "拿不准就先调 operator_normalize 起草一份")},
                    "precision": {"type": "string", "enum": list(SUPPORTED_PRECISIONS),
                                  "description": ("精度。bf16 仅限已配置真实输入的 Qwen3 rmsnorm / swiglu，SwiGLU 使用 request=qwen3-swiglu-bf16-v1。**必填** —— 不再从 request 的关键词推断。"
                                                  "拿不准就先调 operator_normalize 起草一份")},
                    "hardware": {"type": "string", "description": "默认 mock_gpu"},
                    "dsl": {"type": "string", "description": "默认 python（真机上是 triton）"},
                    "min_speedup": {"type": "number", "description": "性能门槛"},
                    "attention_tail": {"type": "boolean", "description": "兼容旧声明。新 FP16 Attention 固定九例，含非因果 1537 尾块，省略或传 false 均不减例。"},
                    "required_caps": {"type": "array", "items": {"type": "string"},
                                      "description": "执行侧必须具备的能力，如 real_device"},
                    "framework": {"type": "string", "description": "默认 pytorch"},
                    "complexity": {"type": "string",
                                   "enum": ["low", "medium", "high"],
                                   "description": "默认 medium（成文默认，不再是关键词推断）"},
                    "schema_version": {"type": "string", "description": "声明版本，目前只有 task-declaration-v1"},
                    "notes": {"type": "string", "description": "只进产物，不进判据"},
                    "framework_accept": {
                        "type": "object", "additionalProperties": False,
                        "description": ("可选：冻结**框架验收判据**。声明了 ⇒ 进契约 hash，"
                                        "operator_framework_accept 的运行时参数必须与它逐子键一致，"
                                        "否则 framework_contract_drift 拒判；未声明 ⇒ accept 沿用运行时参数。"),
                        "properties": {
                            "adapter": {"type": "string", "description": "module:factory"},
                            "min_forward_gain_pct": {"type": "number",
                                "description": "整层 p50 要达到的改善百分比门槛"},
                            "warmup": {"type": "integer", "minimum": 0},
                            "repeat": {"type": "integer", "minimum": 1},
                            "inputs_sha256": {"type": "string", "pattern": "^[0-9a-f]{64}$",
                                "description": "输入清单文件字节的 sha256；accept 核对运行时清单哈希，不符拒判"},
                            "baseline": {"type": "string",
                                "description": "参考臂实现身份（如 torch.nn.functional.scaled_dot_product_attention）；accept 核对参考回执身份，不符拒判"},
                        },
                    },
                },
            },
        },
        {
            "name": "operator_verify",
            "description": ("对一份候选内核源码做 L1/L2/L3 判定（不生成、不修复、不搜索），"
                            "返回正交事实 + 处方 + 资格五位 + 一份报告。"
                            "**route 与 eligibility 必须一起读**：两者冲突时 conflict.action 会是 "
                            "hold_for_measurement，此时不要照着 route 走。"
                            "wait=false 异步提交：立即返回 invocation_id，验证在后台继续，"
                            "用 operator_status 轮询终态判定、operator_cancel 取消。"),
            "inputSchema": {
                "type": "object",
                "additionalProperties": False,
                "required": ["run_dir"],
                "anyOf": [{"required": ["code"]}, {"required": ["code_file"]}],
                "properties": {
                    "run_dir": {"type": "string"},
                    "code": {"type": "string", "description": "候选源码文本"},
                    "code_file": {"type": "string", "description": "候选源码文件路径（与 code 二选一）"},
                    **verify_option_schema(),
                    "wait": {"type": "boolean", "default": True,
                             "description": "false = 异步提交：立即返回 invocation_id，operator_status 查终态"},
                },
            },
        },
        {
            "name": "operator_cancel",
            "description": ("请求取消指定 run/invocation。只写请求，由拥有任务的监督进程清理；"
                            "accepted 不是终态确认，随后查 operator_status。已结束/重复请求幂等。"),
            "inputSchema": {
                "type": "object", "additionalProperties": False,
                "required": ["run_dir", "invocation_id"],
                "properties": {"run_dir": {"type": "string"},
                    "invocation_id": {"type": "string", "pattern": "^[0-9a-f]{32}$"}},
            },
        },
        {
            "name": "operator_status",
            "description": ("查自主任务或指定 invocation 的 running/done/failed/cancelled/lost。"
                            "仅前台工具目录且未指定实例时列出 tool_calls；lost 的清理状态未知。"
                            "工具调用结束后 result 格带终态判定回包（异步 operator_verify 的取回口）。"),
            "inputSchema": {
                "type": "object", "additionalProperties": False,
                "required": ["run_dir"],
                "properties": {"run_dir": {"type": "string"},
                    "invocation_id": {"type": "string", "pattern": "^[0-9a-f]{32}$"}},
            },
        },
        {
            "name": "operator_capabilities",
            "description": ("只读：这台机器上判定层能做什么（装了什么运行时、哪些算子有输入布局、"
                            "哪些后端已接线）。不跑活、不联网、不探测 SSH。"),
            "inputSchema": {"type": "object", "additionalProperties": False, "properties": {}},
        },
    ]
    definitions.insert(1, {
        'name': 'operator_context',
        'description': ('取得本轮领域材料与权威任务事实，由宿主组装上下文并写代码；不调用模型、不执行候选。'
                        '修复/优化需选择完成的验证轮次。repair 的 feedback.repair_evidence 可含编译位置或数值失败分组。'
                        '仅 phase=profile_detail 可传 offset 和 limit。'),
        'inputSchema': {'type': 'object', 'additionalProperties': False,
            'required': ['run_dir', 'backend'],
            'properties': {
                'run_dir': {'type': 'string'},
                'backend': {'type': 'string', 'enum': ['mock', 'local', 'ssh', 'fake']},
                'phase': {'type': 'string', 'enum': ['generate', 'repair', 'optimize', 'profile_detail', 'profile_compare'], 'default': 'generate'},
                'metric_prediction': {'type': 'object', 'additionalProperties': False,
                    'description': 'optimize 时预登记硬件指标方向，例如 warps_pct 或 dram_read_bytes。须同时提供 hypothesis 和 expected_metric_change。',
                    'required': ['metric', 'direction'], 'properties': {
                        'metric': {'type': 'string'}, 'direction': {'type': 'string', 'enum': ['increase', 'decrease']}}},
                'experiment_id': {'type': 'string', 'description': 'profile_compare 用已验证实验 id，verification_round 选子代轮次，profile_id 选子代报告'},
                'parent_profile_id': {'type': 'integer', 'minimum': 1, 'description': 'profile_compare 必填的父代报告 id'},
                'profile_id': {'type': 'integer', 'minimum': 1,
                    'description': 'phase=profile_detail 时必填，按 verification_round 和 profile_id 只读已采集的 NCU 明细，不消耗采集额度'},
                'offset': {'type': 'integer', 'minimum': 0},
                'limit': {'type': 'integer', 'minimum': 1, 'maximum': 16},
                'verification_round': {'type': 'integer', 'minimum': 1},
                'hypothesis': {'type': 'string', 'maxLength': 1000,
                    'description': 'phase=optimize：本轮可证伪的瓶颈假设；与 expected_metric_change 同时提供'},
                'expected_metric_change': {'type': 'string', 'maxLength': 1000,
                    'description': 'phase=optimize：预期指标变化；用于下一轮独立 L3 检验'},
                'change_description': {'type': 'string', 'maxLength': 1000,
                    'description': 'phase=optimize：这一轮**打算怎么改**（进实验记录，供事后对照"为什么选这次实验"）'},
            }},
    })
    verify_tool = next(tool for tool in definitions if tool['name'] == 'operator_verify')
    verify_tool['inputSchema']['properties']['candidate_origin']['description'] = _ORIGIN_DESCRIPTION
    if host_mode:
        verify_tool['inputSchema']['anyOf'].append({
            'required': ['verification_purpose'],
            'properties': {'verification_purpose': {'enum': ['final']}}})
        for name, (description, _) in _REPRO_TOOLS.items():
            definitions.append(dict(name=name, description=description, inputSchema=_repro_schema(name)))
        definitions.insert(0, {
            'name': 'operator_normalize',
            'description': (
                "把自然语言**起草**成一份它将要提交的声明，交给宿主核对。不冻结、不落盘、"
                "不跑 GPU、不调 LLM。返回 `proposed`（一份显式字段的声明）、`state`（缺什么 / "
                "不支持什么）、`next`。**提案不会自己变成契约**：必须由宿主核过、必要时改过，"
                "再以显式字段回填给 `operator_prepare`。拿不准某任务的 operator/precision 时用它。"),
            'inputSchema': {'type': 'object', 'additionalProperties': False,
                'required': ['request', 'shapes'],
                'properties': {
                    'request': {'type': 'string', 'description': '自然语言请求'},
                    'shapes': _SHAPES,
                    'hardware': {'type': 'string'},
                    'dsl': {'type': 'string'},
                    'framework': {'type': 'string'},
                    'min_speedup': {'type': 'number'},
                    'notes': {'type': 'string'},
                }},
        })
        definitions.append({
            'name': 'operator_profile',
            'description': ('对已完整通过 L2 且回包含 selected_gpu 的候选按需采集 NCU 指标或 NSYS 时间线。'
                            '绑定 verification_round 的源码/契约/用例与 GPU；不改判定、不占 L3 次数或独立终评。'
                            '单次 ≤300 秒，每任务 NCU 两次、NSYS 一次，与 L3 按 GPU 租约互斥。'),
            'inputSchema': {
                'type': 'object', 'additionalProperties': False,
                'required': ['run_dir', 'verification_round', 'host'],
                'properties': {
                    'run_dir': {'type': 'string'},
                    'verification_round': {'type': 'integer', 'minimum': 1},
                    'case_index': {'type': 'integer', 'minimum': 0, 'default': 0},
                    'backend': {'type': 'string', 'enum': ['ssh'], 'default': 'ssh'},
                    'host': {'type': 'string', 'description': 'backend=ssh 必需：主机名或 ~/.ssh/config 别名'},
                    'port': {'type': 'integer'},
                    'user': {'type': 'string'},
                    'key_path': {'type': 'string', 'description': '私钥路径（引用；值不落库）'},
                    'work_dir': {'type': 'string'},
                    'timeout': {'type': 'integer', 'minimum': 1, 'maximum': 300, 'default': 300},
                    'kind': {'type': 'string', 'enum': ['ncu', 'nsys'], 'default': 'ncu',
                             'description': 'nsys 每任务一次，CUDA/NVTX 时间线，profile_detail 查看范围。不可替代 L3。'},
                    'metric_group': {'type': 'string', 'enum': ['basic', 'extended'], 'default': 'basic',
                        'description': 'extended 增加 SM、DRAM、Tensor 活跃和 local 流量。父子使用同一组。'},
                    'ncu_path': {'type': 'string', 'description': '远端 ncu 路径，默认 /usr/local/cuda/bin/ncu'},
                    'wait': {'type': 'boolean', 'default': True,
                             'description': 'false = 异步提交：立即返回 invocation_id，operator_status 查终态，operator_cancel 取消'},
                },
            },
        })
        definitions.append({
            'name': 'operator_resume',
            'description': '恢复原 host 任务的身份、预算与候选引用；不重置截止/额度，不调用模型。根据 next_action/next_context 继续或报告停止。',
            'inputSchema': {'type': 'object', 'additionalProperties': False,
                'required': ['run_dir', 'backend'],
                'properties': {
                    'run_dir': {'type': 'string'},
                    'backend': {'type': 'string', 'enum': ['mock', 'local', 'ssh', 'fake']},
                    'verification_round': {'type': 'integer', 'minimum': 1},
                }},
        })
        definitions.append({
            'name': 'operator_framework_accept',
            'description': (
                '从**冻结证据**（run_dir + verification_round）取候选，做整层框架验收，'
                '给出「采用候选 / 保留参考 / 证据不足待重测」以及下一步。'
                '加载时三条必核：complete.json 的完整性、candidate.py 的哈希、'
                'result.json 的契约与 L2。不通过就以稳定 code 拒绝'
                '（evidence_drift / contract_drift / l2_not_passed / candidate_runtime_mismatch）。'
                '回执同时给两侧 kernel 与整层 p50/p95、实际调用次数、逐批质量与回退结果。'
                '测量驱动随包发行：backend=local 要本机有 torch，backend=ssh 把测量送到 '
                'host 上跑、只取回执（判据核对与入账都在本机）。完整回执与尝试状态落在 '
                'run_dir/framework-accept.json，operator_status / operator_resume 的 '
                'framework_receipt 可查回。'),
            'inputSchema': {
                'type': 'object', 'additionalProperties': False,
                'required': ['run_dir', 'verification_round', 'inputs'],
                'properties': {
                    'run_dir': {'type': 'string', 'description': '已 prepare 的任务目录'},
                    'verification_round': {'type': 'integer', 'minimum': 1,
                        'description': '读哪一轮的证据目录 verify-N'},
                    'inputs': {'type': 'string',
                        'description': '框架输入清单（batches + model 规格）的路径'},
                    'adapter': {'type': 'string',
                        'description': 'module:factory；缺省 operator_agent.framework.adapters.sdpa_mha:make'},
                    'warmup': {'type': 'integer', 'minimum': 0, 'default': 3},
                    'repeat': {'type': 'integer', 'minimum': 1, 'default': 20},
                    'backend': {'type': 'string', 'enum': ['local', 'ssh'], 'default': 'local',
                        'description': 'local = 在 MCP 进程里测（要求控制机有卡）；ssh = 把测量送到 host 上跑，只取回执'},
                    'host': {'type': 'string', 'description': 'backend=ssh：~/.ssh/config 别名或主机名'},
                    'user': {'type': 'string'}, 'port': {'type': 'integer'},
                    'key_path': {'type': 'string'}, 'work_dir': {'type': 'string',
                        'description': 'backend=ssh：远端工作目录（缺省在 /tmp 下建一个不可预测的 0700 私有目录，用完即拆）'},
                    'python': {'type': 'string', 'default': 'python3',
                        'description': 'backend=ssh：远端解释器（要与本地同版本 torch/triton）'},
                    'timeout': {'type': 'integer', 'minimum': 30, 'default': 600},
                    'cuda_visible_devices': {'type': 'string',
                        'description': 'backend=ssh：远端 CUDA_VISIBLE_DEVICES（共享卡上必须显式选卡，缺省会落到物理 0 号）'},
                    'min_forward_gain_pct': {'type': 'number', 'default': 1.0,
                        'description': '整层 p50 要达到的改善百分比，未达则保留参考'},
                },
            },
        })
        selected = [tool for tool in definitions if tool['name'] in HOST_TOOLS]
        prepared = next(tool for tool in selected if tool['name'] == 'operator_prepare')
        prepared['inputSchema']['properties']['stop_after'] = {
            'type': 'string', 'enum': ['L2', 'L3'],
            'description': '冻结验证上限。仅验正确性选 L2，探索与独立终评均不测性能。需测性能选 L3。'}
        prepared['inputSchema']['properties']['seed_source'] = {
            'type': 'string', 'description': '仅优化已有正确实现时传完整源码文本，须先通过 L2 并建立 L3 基线。'
            '从零实现或修错请省略，勿传 empty 或路径。'}
        prepared['inputSchema']['properties']['preflight_receipt'] = {
            'description': 'noise-preflight-v1 回执对象或普通文件路径；封存当前 GPU 窗口噪声带',
            'anyOf': [{'type': 'object'}, {'type': 'string'}]}
        prepared['inputSchema']['properties']['framework_inputs'] = {
            'type': 'string',
            'description': ('框架输入清单路径（batches + model 规格）。声明了 framework_accept 时'
                            '在准备阶段就按字节封进 run_dir，冻结了 inputs_sha256 则必须对得上；'
                            '终评后的 next_context 因此能给出可执行的 inputs，不必靠宿主记忆路径')}
        prepared['inputSchema']['properties']['search_policy'] = {
            'type': 'object', 'additionalProperties': False, 'required': ['mode'],
            'description': '单形状 Triton L3 搜索，需要 seed_source 和同源码五次预检，不能混用 candidate_plan。'
                           'improve_seed 争取超过起点的增益。coverage 另传 count，测满不同静态 MatMul 配置。'
                           '搜索默认墙钟 3600 秒。探索改动前在最佳轮次登记 optimize 实验，验证时传 experiment_id。',
            'properties': {'mode': {'type': 'string', 'enum': ['improve_seed', 'coverage']},
                           'count': {'type': 'integer', 'minimum': 1}}}
        prepared['inputSchema']['properties']['candidate_plan'] = {
            'type': 'object', 'additionalProperties': False, 'required': ['level', 'files'],
            'description': '仅显式要求测完整清单时设置。按序冻结文件哈希，完成全部 L2 或有效 L3 后才允许终评。',
            'properties': {'level': {'enum': ['L2', 'L3'], 'type': 'string'},
                           'files': {'type': 'array', 'items': {'type': 'string'}, 'minItems': 1,
                                     'description': '不同源码的 .py 绝对路径，起点另计。'}}}
        prepared['inputSchema']['properties']['host_budget'] = {
            'type': 'object', 'additionalProperties': False,
            'properties': {
                'wall_clock_s': {'type': 'number', 'exclusiveMinimum': 0, 'default': 600},
                'attention_experiments': {'type': 'boolean', 'default': False,
                    'description': 'Attention 专项，需 max_verifications=3..5，预留一次终评，在未达到性能目标时允许越过参考停止阈值。'},
                'max_verifications': {'type': 'integer', 'minimum': 2, 'maximum': 1000, 'default': 6},
                'max_model_calls': {'type': 'integer', 'minimum': 1, 'maximum': 1000, 'default': 12},
                'max_output_tokens_per_call': {'type': 'integer', 'minimum': 1, 'maximum': 40960, 'default': 8192},
                'total_output_token_reservations': {'type': 'integer', 'minimum': 1, 'maximum': 40960000, 'default': 98304},
            },
            'description': '冻结跨调用验证和宿主主模型预算；预留一次独立终评，模型额度在DSH绑定后发送前执行，不是精确账单/GPU秒数上限。'}
        return selected
    return definitions


def _jsonrpc_ok(msg_id: Any, result: Any) -> dict:
    return {"jsonrpc": "2.0", "id": msg_id, "result": result}


def _jsonrpc_err(msg_id: Any, code: int, message: str, data: Any = None) -> dict:
    err: dict = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": "2.0", "id": msg_id, "error": err}


def _text_result(payload: dict, *, is_error: bool = False, compact=False) -> dict:
    """`tools/call` 的结果：正文是 JSON 文本，模型与宿主都能直接读。"""
    body = json.dumps(payload, ensure_ascii=False, indent=None if compact else 2, sort_keys=True)
    from .host_workflow import CONTEXT_REPLY_LIMIT, reply_size
    if compact and reply_size(payload) > CONTEXT_REPLY_LIMIT:
        raise ToolError('context_too_large', 'Domain materials exceed the supported inline host result size.')
    out = {"content": [{"type": "text", "text": body}]}
    if is_error:
        out["isError"] = True
    return out


def _check_verify_arguments(arguments):
    """Check the wire format before launch, including detached submissions and worker replays."""
    if not isinstance(arguments, dict):
        raise ToolError('invalid_tool_arguments', 'Tool arguments must be an object.')
    options = dict(arguments)
    run = options.pop('run_dir', None)
    if not isinstance(run, str) or not run.strip():
        raise ToolError('run_dir_required', 'operator_verify 需要 run_dir。')
    if type(options.pop('wait', True)) is not bool:
        raise ToolError('invalid_verify_arguments', 'wait 必须是布尔值。未占用验证额度。')
    sources = [options.pop(k) for k in ('code', 'code_file') if k in options]
    check_verify_options(options)
    if not sources and options.get('verification_purpose') == 'final':
        if options.get('override_reason') is not None:
            raise ToolError('code_required', 'An explicit override needs code or code_file.')
        return
    if len(sources) != 1 or not isinstance(sources[0], str) or not sources[0].strip():
        raise ToolError('code_source_ambiguous', '探索需提供 code 或 code_file 之一。终评复用推荐版可同时省略。')


def _call_tool(name: str, arguments: dict) -> dict:
    _guard_host_tool(name)
    if name == 'operator_verify':
        _check_verify_arguments(arguments)
    if name == 'operator_resume':
        from .host_workflow import resume, resume_preview
        return _text_result(resume_preview(resume(**dict(arguments or {}))), compact=True)
    if _host_mode() and name in ('operator_context', 'operator_verify', 'operator_profile'):
        from ..execute.host_task_budget import host_task_enabled
        if not arguments.get('run_dir') or not host_task_enabled(arguments['run_dir']):
            raise ToolError('host_task_required', 'Use operator_prepare to start a bounded host task first.')
    if name == 'operator_context':
        from .host_workflow import context
        return _text_result(context(**dict(arguments or {})), compact=True)
    if name == 'operator_framework_accept':
        from .framework_accept import accept
        args = dict(arguments or {})
        return _text_result(accept(**args))
    if name in _REPRO_TOOLS:
        _check_repro_arguments(name, arguments)
        args = dict(arguments)
        args.pop('wait', None)
        if name in (TRAINING_REPRO_TOOL, TRAINING_REPRO_SELECT_TOOL, TRAINING_REPRO_VERIFY_TOOL):
            # 额度是**监督者**那边的事：它在 prepare 时就把额度冻结好了，
            # 这里的 worker 不再重新算一遍。
            args.pop('task_timeout', None)
            args.pop('max_candidates', None)
        if name == TRAINING_REPRO_TOOL:
            from . import training_repro_tools

            for field in ('snapshot', 'defect_file', 'device'):
                args.pop(field, None)
            return _text_result(training_repro_tools.export(**args), compact=True)
        if name == TRAINING_REPRO_SELECT_TOOL:
            from . import training_repro_tools

            capture_dir = args.pop('capture_dir')
            defect_file = args.pop('defect_file')
            device = args.pop('device', 'cpu')
            return _text_result(training_repro_tools.select(
                args.pop('run_dir'), capture_dir=capture_dir, defect_file=defect_file,
                device=device, **args), compact=True)
        if name == TRAINING_REPRO_VERIFY_TOOL:
            from . import training_repro_tools

            code = args.pop('code')
            return _text_result(training_repro_tools.verify(
                args.pop('run_dir'), code=code, **args), compact=True)
        from . import repro_tools
        handler = repro_tools.observe if name == 'operator_repro_observe' else repro_tools.export
        return _text_result(handler(**args), compact=True)
    if name == "operator_capabilities":
        payload = capabilities()
        if _host_mode():
            payload.update(workflow='host', context_owner='host', model_owner='host',
                           available_tools=sorted(HOST_TOOLS))
        return _text_result(payload)
    if name == "operator_normalize":
        return _text_result(normalize_declaration(dict(arguments or {})))
    if name == "operator_status":
        return _text_result(autonomous_status(**dict(arguments or {})))
    if name == "operator_cancel":
        args = dict(arguments or {})
        if not args.get('run_dir') or not args.get('invocation_id'):
            raise ToolError('cancellation_refused', 'run_dir and invocation_id are required')
        return _text_result(cancel_task(**args))
    if name == "operator_prepare":
        args = dict(arguments or {})
        run_dir = args.pop("run_dir", None)
        if not run_dir:
            raise ToolError("run_dir_required", "prepare 需要 run_dir")
        host_budget = args.pop('host_budget', {} if _host_mode() else None)
        search_policy = args.pop('search_policy', None)
        candidate_plan = args.pop('candidate_plan', None)
        stop_after = args.pop('stop_after', None)
        seed_source = args.pop('seed_source', None)
        preflight_receipt = args.pop('preflight_receipt', None)
        framework_inputs = args.pop('framework_inputs', None)
        if _host_mode() and type(host_budget) is not dict:
            raise ToolError('invalid_host_budget', 'host_budget must be an object in host workflow.')
        return _text_result(prepare(args, run_dir, host_budget=host_budget, candidate_plan=candidate_plan,
                                    search_policy=search_policy,
                                    stop_after=stop_after,
                                    seed_source=seed_source, preflight_receipt=preflight_receipt,
                                    framework_inputs=framework_inputs))
    if name == "operator_verify":
        args = dict(arguments or {})
        # wait 只由 stdio server 的长工具提交层兑现；同步路径（worker/CLI）永远等待。
        args.pop("wait", None)
        run_dir = args.pop("run_dir", None)
        code = args.pop("code", None)
        code_file = args.pop("code_file", None)
        if code_file:
            code = Path(code_file).read_bytes().decode("utf-8")
        return _text_result(verify(run_dir, code, **args))
    if name == "operator_profile":
        args = dict(arguments or {})
        args.pop("wait", None)
        run_dir = args.pop("run_dir", None)
        if not run_dir:
            raise ToolError("run_dir_required", "profile 需要 run_dir")
        from .host_workflow import profile_summary, _context_budget
        receipt = profile(run_dir, **args)
        # Keep the Python capture API intact. MCP sends a bounded preview only.
        receipt['receipt_sha256'] = receipt['hashes']['receipt.json']
        preview = profile_summary(receipt)
        for key in ('ok', 'workflow', 'run_dir', 'contract_hash', 'receipt', 'profiles',
                    'model_calls', 'context_owner', 'backend_resolution'):
            preview[key] = receipt[key]
        preview['host_task'] = _context_budget(receipt['host_task'])
        preview['detail_hint'] = 'operator_context phase=profile_detail, verification_round, profile_id'
        return _text_result(preview, compact=True)
    raise ToolError("unknown_tool", f"没有这个工具: {name}")


def handle_message(message: dict) -> Optional[dict]:
    """一条请求 → 一条响应；通知返回 None（JSON-RPC 的通知不许有响应）。"""
    if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
        return _jsonrpc_err(None, -32600, "Invalid Request")
    method = message.get("method")
    msg_id = message.get("id")
    params = message.get("params") or {}

    if msg_id is None and isinstance(method, str):
        # 通知：initialized / cancelled / 别的 —— 一律不响应（也不假装处理了）。
        return None

    if method == "initialize":
        wanted = params.get("protocolVersion")
        version = wanted if wanted in SUPPORTED_PROTOCOLS else SUPPORTED_PROTOCOLS[0]
        return _jsonrpc_ok(msg_id, {
            "protocolVersion": version,
            "capabilities": {"tools": {}},
            "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
            # 使用说明跟着 server 走（见 HOST_INSTRUCTIONS 的注释）：客户端渲染进上下文，
            # 于是宿主的提示段与工具描述不会各说一套。
            # 2026-12-08：旧内层循环退役，只剩 host 一条路，说明只有一份。
            "instructions": HOST_INSTRUCTIONS,
        })
    if method == "ping":
        return _jsonrpc_ok(msg_id, {})
    if method == "tools/list":
        return _jsonrpc_ok(msg_id, {"tools": _tool_definitions()})
    if method == "tools/call":
        name = params.get("name")
        arguments = params.get("arguments") or {}
        try:
            return _jsonrpc_ok(msg_id, _call_tool(str(name), arguments))
        except ToolError as exc:
            # 工具层拒绝：**不是**协议错误 —— 让模型看见原因（isError），
            # 而不是把一个可归因的失败伪装成 server 崩了。
            return _jsonrpc_ok(msg_id, _text_result(exc.as_dict(), is_error=True))
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            return _jsonrpc_ok(msg_id, _text_result(
                {"ok": False, "error": "tool_failed", "detail": repr(exc)}, is_error=True))
    return _jsonrpc_err(msg_id, -32601, f"Method not found: {method}")


def serve(instream: TextIO, outstream: TextIO, *, log: Optional[TextIO] = None) -> None:
    """Read controls while foreground workers run; only this thread emits JSON."""
    from ..app.tool_calls import LONG_TOOLS, ToolCall
    from .host_workflow import refuse_retired_s5
    # 旧 S5 启动器在**启动**就收到退役错误，而不是等它去读工具面、拿到一套普通工具
    # 再把普通验证当成监督结果（2026-12-08）。
    refuse_retired_s5()
    log = log or sys.stderr
    inbox = queue.Queue()
    active = {}
    ended = False
    interrupted = False

    def read_lines():
        try:
            for raw in instream:
                inbox.put(raw)
        finally:
            inbox.put(None)

    def emit(reply):
        if reply is None:
            return
        outstream.write(json.dumps(reply, ensure_ascii=False) + '\n')
        outstream.flush()

    def key(value):
        return (type(value).__name__, json.dumps(value, sort_keys=True))

    def submit(message, done):
        if not isinstance(message, dict):
            done(handle_message(message))
            return
        params = message.get('params') or {}
        method, msg_id = message.get('method'), message.get('id')
        if (message.get('jsonrpc') == '2.0' and method == 'notifications/cancelled'
                and msg_id is None):
            job = active.get(key(params.get('requestId')))
            if job:
                job[0].cancel()
            done(None)
            return
        if (message.get('jsonrpc') == '2.0' and msg_id is not None
                and method == 'tools/call' and params.get('name') in LONG_TOOLS):
            identity = key(msg_id)
            if identity in active:
                done(_jsonrpc_err(msg_id, -32600, 'Request ID already active'))
                return
            arguments = params.get('arguments')
            if arguments is None:
                arguments = {}
            if not isinstance(arguments, dict):
                done(_jsonrpc_ok(msg_id, _text_result(dict(ok=False, error='invalid_tool_arguments',
                    detail='Tool arguments must be an object.'), is_error=True)))
                return
            arguments = dict(arguments)
            detach = arguments.get('wait', True) is False
            if params['name'] != 'operator_verify':
                arguments.pop('wait', None)
            try:
                call = ToolCall(params['name'], arguments)
            except (ToolError, OSError, ValueError) as exc:
                body = exc.as_dict() if isinstance(exc, ToolError) else dict(
                    ok=False, error='tool_failed', detail=repr(exc))
                done(_jsonrpc_ok(msg_id, _text_result(body, is_error=True)))
                return
            # 分离式调用：请求立即应答 invocation_id；worker 继续跑，终态落
            # tool-calls/<id>/result.json，由 operator_status 取回。done=None
            # 保证完成时不会向同一个请求 id 发第二条响应。
            active[identity] = (call, msg_id, None if detach else done)
            if detach:
                done(_jsonrpc_ok(msg_id, _text_result(dict(
                    ok=True, phase='running', submitted=True,
                    invocation_id=call.invocation_id,
                    tool_call_dir=str(call.directory),
                    poll_with='operator_status', cancel_with='operator_cancel'))))
            return
        done(handle_message(message))

    def dispatch(message):
        if not isinstance(message, list):
            submit(message, emit)
            return
        if not message:
            emit(_jsonrpc_err(None, -32600, 'Invalid Request'))
            return
        batch = dict(remaining=len(message), replies={})
        def collect(index, reply):
            if reply is not None:
                batch['replies'][index] = reply
            batch['remaining'] -= 1
            if batch['remaining'] == 0 and batch['replies']:
                emit([batch['replies'][i] for i in sorted(batch['replies'])])
        for index, entry in enumerate(message):
            submit(entry, lambda reply, index=index: collect(index, reply))

    def on_signal(signum, frame):
        nonlocal interrupted
        interrupted = True
    previous = {}
    try:
        for sig in (signal.SIGINT, signal.SIGTERM):
            previous[sig] = signal.signal(sig, on_signal)
    except ValueError:
        pass
    threading.Thread(target=read_lines, daemon=True).start()
    try:
        while (not ended or active) and not interrupted:
            try:
                raw = inbox.get(timeout=.05)
                if raw is None:
                    ended = True
                elif raw.strip():
                    try:
                        dispatch(json.loads(raw))
                    except json.JSONDecodeError as exc:
                        log.write(f'[mcp] 坏行（不是 JSON）: {exc}\n')
            except queue.Empty:
                pass
            for identity, (call, msg_id, done) in list(active.items()):
                response = call.poll()
                if response is not None:
                    del active[identity]
                    if done is not None:
                        done(_jsonrpc_ok(msg_id, response))
    finally:
        try:
            for call, _, _ in active.values():
                call.close()
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)
    return interrupted


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--selftest" in argv:
        return _selftest()
    if "--emit-manifest" in argv:
        # 构建期生成，写到 JS 包目录。stdout 只印路径，方便脚本接着用。
        target = MANIFEST_PATH
        if "--out" in argv:
            target = Path(argv[argv.index("--out") + 1])
        manifest = build_manifest()
        problems = manifest_problems(manifest)
        if problems:
            for problem in problems:
                print(f"manifest problem: {problem}", file=sys.stderr)
            return 1
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                          encoding="utf-8")
        print(str(target))
        return 0
    # stdout 只许走协议行：所有库的 print 都改道 stderr（与 runner_server 同源）。
    real_out = sys.stdout
    sys.stdout = sys.stderr
    try:
        interrupted = serve(sys.stdin, real_out)
    finally:
        sys.stdout = real_out
    return 130 if interrupted else 0


def _selftest() -> int:
    """不依赖宿主，自己走一遍握手 —— 给人看「装了它之后会发生什么」。"""
    requests = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize",
         "params": {"protocolVersion": "2025-11-25", "capabilities": {},
                    "clientInfo": {"name": "selftest", "version": "0"}}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
         "params": {"name": "operator_capabilities", "arguments": {}}},
    ]
    instream = io.StringIO("".join(json.dumps(r) + "\n" for r in requests))
    outstream = io.StringIO()
    serve(instream, outstream)
    lines = [json.loads(l) for l in outstream.getvalue().splitlines() if l.strip()]
    print(f"协议对话: 发出 {len(requests)} 条，收到 {len(lines)} 条响应"
          f"（通知不响应）")
    for reply in lines:
        if "error" in reply:
            print(f"  id={reply['id']} error={reply['error']['message']}")
            continue
        result = reply["result"]
        if "tools" in result:
            print(f"  id={reply['id']} tools={[t['name'] for t in result['tools']]}")
        elif "content" in result:
            body = json.loads(result["content"][0]["text"])
            print(f"  id={reply['id']} capabilities.ok={body.get('ok')}")
        else:
            print(f"  id={reply['id']} protocolVersion={result.get('protocolVersion')}"
                  f" server={result.get('serverInfo')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
