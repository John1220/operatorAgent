"""任务的**唯一权威状态**：一条只追加的事件流。

为什么要有它。此前一次 run 的状态散在多个文件里，各由不同模块更新：

    declaration.json / contract.json / run.json   ← prepare
    host-task.json / host-task-policy.json        ← host_task_budget
    host-model-budget.json                        ← JS 侧账本
    那个「相位文件」                                ← tool_calls 或 autonomous

于是「终态变化时谁先写」这个问题，**每个写者按自己的理解回答**；`resume` 要同时看
几个文件才能拼出「现在到底是什么状态」；而父进程若在写之前崩掉，那个相位文件
就永远停在 `running` —— 既不能说它还在跑，也不能说它跑完了。

（最后一个已经在切流里拆掉了：2026-11-24 起 tool-call 与 autonomous 两条路都写这条
事件流，仓库里不再有任何代码提到它的文件名 —— 剩下的是历史，不是接口。）

现在的形状：**`journal.jsonl` 是唯一权威，其余全部是它的投影**。

## 两层，不是一层

一个 run 里会做**多次** verify（首轮 L2 失败 → 修复后通过 → 再跑一次独立 final）。
所以「任务」与「单次调用」必须是两层：

    task  一次 prepare 建立的整段工作        task_prepared → active → closed
    job   一次 verify / bench / profile      job_queued → started → finished

任务的终止只有一个出口 `task_closed`；单个 Job 的终态**只约束它自己**，不封整条流。
把这两层压成一根相位，会出现「第一个 Job 成功就锁死整条流」——这个错误实测过：
Job A 写 `completed` 之后，Job B 的 `job_queued` 被拒，`rev` 停在 4。

## 身份

`task_id` 由 prepare 建立，写在每条事件上；`invocation_id` 跟着**单次调用**走，写在
该 Job 的事件上。两者不是一回事：一个任务有多个 invocation。

## 三条纪律

1. **只追加**。改状态 = 追加一条新事件。没有「更新某条事件」这种操作。
2. **`rev` 连续**。断号即视为损坏（不是「跳过」）—— 断号意味着有人绕过这个模块写过。
3. **写入与回放共用同一套校验**。拼错的 `kind`、缺 `job_id`、越界的结果枚举，在
   `append` 与 `fold` 里都要被拒；拒绝时 `rev` 保持不变。

投影**不缓存**：`fold` 每次从事件流现算。事件是「一次任务的转移」，量级在数十条。

## 谁在写（切流进度）

    prepare            → task_prepared      （一次准备建立起这条流）
    ToolCall 监督者     → task_activated + job_*   （verify / bench / repair 共用这一处）

`task_closed` 还没有写入方：把它交给「谁有权断言整段工作结束了」这个问题，
在那之前任务保持打开是正确的默认。autonomous 那条路写出同样的一条任务流
（`task_prepared → task_activated → task_closed`），它的 `phase` 由封账事件折出来，
不再有第二个相位文件。
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Iterable

JOURNAL = 'journal.jsonl'

#: 事件 schema。两层形状 + 事件词表都变了，所以换号。
#: 无法归属的旧流（v1 的 job 事件没有 `job_id`）**明确拒绝**，不做静默兼容。
SCHEMA = 'operator-task-journal-v2'

#: 任务相位。`closed` 是**唯一**的任务级终止。
TASK_PHASES = ('absent', 'prepared', 'active', 'closed')

#: 任务事件。
TASK_EVENTS = frozenset({'task_prepared', 'task_activated', 'task_closed'})

#: 单次调用的事件。`job_finished` 携带 `outcome` 与 `result`。
JOB_EVENTS = frozenset({'job_queued', 'job_started', 'job_finished'})

#: 预算的三种转移。`budget_opened` 是「这张账开出来了」——它必须是一条**自己的**事件：
#: 把开局写成一次 `budget_reserved` 会让「有人预占了一个验证名额」这件事凭空出现一次，
#: 而那张账开局时一个名额都没占。词的闭合只为挡住拼错，不为省一条词汇。
BUDGET_EVENTS = frozenset({'budget_opened', 'budget_reserved', 'budget_settled'})

KINDS = TASK_EVENTS | JOB_EVENTS | BUDGET_EVENTS

#: 任务与 Job 共用的终态词表。
OUTCOMES = ('completed', 'failed', 'cancelled')

#: 结果回来了没有。与 `outcome` **正交**：
#: 「执行可能发生了、但结果没到账本」和「执行失败了」是两个事实。
RESULT_STATES = ('none', 'received', 'unknown')

#: `unknown` 的细分。diagnosis 用，不进相位。
RESULT_REASONS = ('receipt_absent', 'invocation_mismatch', 'invalid_timestamp',
                  # 执行被外部停掉（取消或截止），回执**在停之前没落地**。
                  # 与 `receipt_absent` 的区别只是「为什么没等到」：一个是 worker 自己
                  # 没了，一个是我们把它停了。两者都不等于「执行失败」。
                  'stopped_before_receipt')

#: 一次调用做的是什么。将来 profile 也走这套事件，只是这里不同。
#: `repair` 也是 Job：它同样是一次监督者拥有的、有始有终的执行。
#: `framework_accept` 也是 Job：框架验收是一次有始有终的执行，它的决定（采用/保留/
#: 证据不足）连同源码哈希、契约、输入清单哈希、实际调用一起记进 `framework` 字段，
#: 使维护者能从结论一路查回源码（不再只留在工具回包里）。
OPERATIONS = ('verify', 'bench', 'profile', 'repair', 'framework_accept',
              'repro_observe', 'repro_export', 'training_repro',
              'training_repro_select', 'training_repro_verify')

#: 只有这些 Kind 需要 `job_id`。
NEEDS_JOB = JOB_EVENTS


class JournalError(ValueError):
    """事件流不可用。带稳定 code，便于调用方分支。"""

    def __init__(self, code: str, detail: str = ""):
        self.code = code
        self.detail = detail or code
        super().__init__(f"{code}: {self.detail}")


def path_for(run) -> Path:
    return Path(run) / JOURNAL


def _line(event: dict) -> bytes:
    return (json.dumps(event, ensure_ascii=False, sort_keys=True, allow_nan=False)
            + '\n').encode('utf-8')


def validate(event: dict) -> None:
    """一条事件是否合规。**append 与 fold 共用这一份**，所以写入侧挡不住的东西，
    回放侧也挡得住 —— 两侧规则不一致时，手写进文件的坏事件就成了唯一真相。"""
    if not isinstance(event, dict):
        raise JournalError('journal_bad_event', '事件必须是对象')
    kind = event.get('kind')
    if kind not in KINDS:
        raise JournalError(
            'journal_unknown_kind',
            f"kind={kind!r} 不在闭合词表里；已知的是 {sorted(KINDS)}")
    if kind in NEEDS_JOB:
        job_id = event.get('job_id')
        if not isinstance(job_id, str) or not job_id.strip():
            raise JournalError('journal_missing_job',
                               f"{kind} 必须带非空的 job_id（一次调用一个 Job）")
    if kind in JOB_EVENTS:
        operation = event.get('operation')
        if operation not in OPERATIONS:
            raise JournalError(
                'journal_unknown_operation',
                f"operation={operation!r} 不在闭合词表里；已知的是 {list(OPERATIONS)}")
    if kind == 'job_finished':
        if event.get('outcome') not in OUTCOMES:
            raise JournalError(
                'journal_unknown_outcome',
                f"outcome={event.get('outcome')!r} 必须是 {list(OUTCOMES)} 之一")
        result = event.get('result')
        if result not in RESULT_STATES:
            raise JournalError(
                'journal_unknown_result',
                f"result={result!r} 必须是 {list(RESULT_STATES)} 之一")
        if result == 'unknown' and event.get('result_reason') not in RESULT_REASONS:
            # 「未知」必须说清是怎么未知的，否则诊断入口就断了。
            raise JournalError(
                'journal_missing_result_reason',
                f"result=unknown 必须带 result_reason，选 {list(RESULT_REASONS)}")
    if kind == 'task_closed':
        if event.get('outcome') not in OUTCOMES:
            raise JournalError(
                'journal_unknown_outcome',
                f"task_closed 的 outcome={event.get('outcome')!r} 必须是 {list(OUTCOMES)} 之一")


_JOB_TERMINAL = frozenset({'completed', 'failed', 'cancelled'})


def admit(task_phase: str, jobs: dict, event: dict) -> None:
    """这条事件在**当前状态**下允许吗。`append` 与 `fold` 共用同一份。

    为什么必须共用：只用 `validate()` 校验单条事件的形状是不够的 —— 形状合法的
    「迟到的 `job_started`」会把一个已经完成的 Job 拉回 running，而投影里还留着
    `outcome=completed, result=received`，于是同一条记录自相矛盾。这类错误
    **不在单条事件里**，只在序列里，所以判据必须看当前状态。
    """
    kind = event['kind']
    if task_phase == 'closed':
        raise JournalError(
            'journal_closed',
            "任务已显式关闭（task_closed），不再接受新事件；"
            "要开始新的工作请新建任务目录")
    if kind == 'task_prepared' and task_phase != 'absent':
        raise JournalError('journal_already_prepared',
                           f"任务已经是 {task_phase!r}，不能重复 prepare")
    if kind == 'task_activated' and task_phase not in ('prepared', 'active'):
        raise JournalError('journal_not_prepared',
                           'task_activated 之前必须先 task_prepared')
    if kind in JOB_EVENTS:
        if task_phase != 'active':
            # absent 也不行：没有 prepare 就没有契约，凭空开 Job 是无主调用。
            raise JournalError(
                'journal_not_activated',
                f"任务相位是 {task_phase!r}，Job 事件只允许在 'active' 之后到达")
        job_id = event['job_id']
        row = jobs.get(job_id)
        if row is not None and row['phase'] in _JOB_TERMINAL:
            # 终态不许回退。这条正是「已结束的 Job 被迟到事件拉回 running」的门。
            raise JournalError(
                'journal_job_closed',
                f"Job {job_id!r} 已经是 {row['phase']!r}，终态不可回退")
        if kind == 'job_queued':
            if row is not None:
                raise JournalError('journal_job_exists',
                                   f"Job {job_id!r} 已经存在，不能重复排队")
        elif row is None:
            raise JournalError('journal_job_unknown',
                               f"Job {job_id!r} 从未排队，不能直接 {kind}")
        elif kind == 'job_started' and row['phase'] != 'queued':
            raise JournalError(
                'journal_bad_transition',
                f"Job {job_id!r} 现在是 {row['phase']!r}，job_started 只接 queued")
        elif kind == 'job_finished' and row['phase'] != 'running':
            raise JournalError(
                'journal_bad_transition',
                f"Job {job_id!r} 现在是 {row['phase']!r}，job_finished 只接 running")


def read_events(run) -> list:
    """读出全部事件。文件不存在 ⇒ 空流（不是错误：还没开始也是合法状态）。"""
    target = path_for(run)
    if not target.is_file():
        return []
    events = []
    with open(target, 'r', encoding='utf-8') as handle:
        for number, line in enumerate(handle, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                event = json.loads(text)
            except json.JSONDecodeError as error:
                # 半行意味着有人没走 `append`，或者写到一半掉电。两种都不许猜。
                raise JournalError('journal_corrupt',
                                   f'第 {number} 行不是合法 JSON: {error}') from error
            if not isinstance(event, dict):
                raise JournalError('journal_corrupt', f'第 {number} 行不是对象')
            if event.get('schema') != SCHEMA:
                raise JournalError(
                    'journal_schema_mismatch',
                    f"第 {number} 行 schema={event.get('schema')!r}，本层只认 {SCHEMA!r}；"
                    "旧流（没有 job_id 的 job 事件）无法归属，拒绝而不猜")
            validate(event)
            events.append(event)
    return events


def last_rev(events: Iterable) -> int:
    return max((event.get('rev', 0) for event in events), default=0)


def _final_binding(events, contract_hash) -> dict | None:
    """账本里最后一次预算快照中的**终评身份**（轮次 / 源码 / 契约）；认不出就 None。

    只读账本自己的事件，不去 import 预算层 —— 这一格是封账时的记录，层的方向不许倒过来。
    """
    state = None
    for event in events:
        budget = event.get('budget')
        if isinstance(budget, dict) and isinstance(budget.get('host_task'), dict):
            state = budget['host_task']
    if not isinstance(state, dict):
        return None
    for row in state.get('records') or []:
        if (isinstance(row, dict) and row.get('purpose') == 'final'
                and row.get('status') == 'completed'):
            evidence = row.get('evidence')
            name = Path(evidence).parent.name if isinstance(evidence, str) else ''
            number = int(name[7:]) if name.startswith('verify-') and name[7:].isdigit() else None
            source_hash = row.get('source_hash')
            if (type(number) is not int or not isinstance(source_hash, str)
                    or not isinstance(contract_hash, str)):
                return None
            return dict(verification_round=number, source_hash=source_hash,
                        contract_hash=contract_hash)
    return None


def closure_facts(run) -> dict:
    """封账那一格：契约**声明过的**框架验收，到底走完了没有。

    为什么要在这里算：宿主（插件）在**终评完成**时就封账，而框架验收按设计排在终评
    **之后**。所以最后一步的决定能不能进账本，实际取决于「它是不是和终评同一轮调用的」——
    那个条件没写在任何地方，断连、重启、轮次上限都能把它跨过去。跨过去的结果是：
    回执存在，账本里**没有**它，`latest_framework_decision` 读回 `None`，resume 那一格
    空着，而没有任何一处会响。

    这一格不替谁补决定，只如实回答两件事：这条流**该不该**有框架决定，以及**实际有没有**。
    于是缺口从一个静默的不一致，变成账本里可查的一行。

    2026-12-08 起「实际有没有」按**终评身份**认：决定必须同时对上终评轮次、源码哈希与
    契约哈希才算数。绑不上时 `framework_bound=False` 并把终评身份与未绑定的决定数记下来
    —— 那正是「第 1 轮探索的 keep_reference 顶替了第 2 轮终评」这类封账留下的痕迹。

    没声明 `framework_accept` 的契约（以及目录里根本没有契约的）返回 `{}` —— 不伪造判据，
    与「空声明不进 hash」同一条纪律。
    """
    try:
        recorded = json.loads((Path(run) / 'contract.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}
    if not isinstance(recorded, dict):
        return {}
    frozen = (recorded.get('contract') or {}).get('framework_accept')
    if not frozen:
        return {}
    events = read_events(run)
    decisions = _framework_rows(events)
    binding = _final_binding(events, recorded.get('hash'))
    facts = dict(framework_expected=True)
    if binding is not None:
        bound = None
        for row in reversed(decisions):
            if all(row.get(key) == value for key, value in binding.items()):
                bound = row
                break
        facts.update(framework_final_round=binding['verification_round'],
                     framework_final_source_hash=binding['source_hash'],
                     framework_final_contract_hash=binding['contract_hash'])
        if bound is not None:
            facts.update(framework_decision=bound.get('decision'),
                         framework_verification_round=bound.get('verification_round'),
                         framework_source_hash=bound.get('source_hash'),
                         framework_contract_hash=bound.get('contract_hash'),
                         framework_bound=True)
        else:
            # 终评身份可判、却没有一条决定绑在它上面：这是缺口，不是「未声明」。
            facts.update(framework_decision=None, framework_bound=False,
                         framework_unbound_decisions=len(decisions))
        return facts
    # 认不出终评身份（账本里没有预算快照 / 没有完成的终评）：不替它判绑定，只如实带上
    # 最近那条决定，并标明「绑定未判定」—— 读的人不会把它当成已核过的终评结论。
    latest = decisions[-1] if decisions else None
    facts.update(framework_decision=(latest or {}).get('decision'), framework_bound=None)
    if latest is not None:
        facts.update(framework_verification_round=latest.get('verification_round'),
                     framework_source_hash=latest.get('source_hash'))
    return facts


def append(run, kind: str, *, task_id: str = '', job_id: str = '',
           invocation: str = '', **fields) -> dict:
    """追加一条事件，返回写下去的那条（含分配到的 `rev`）。

    加锁的理由不是防止两个人同时追加（`O_APPEND` 已经保证不撕裂半行），而是保证
    `rev` **连续且不重复** —— 两者都读「当前最大值」再 +1，没有锁就会撞号。

    拒绝时**不写任何东西**，`rev` 保持原值。
    """
    target = path_for(run)
    target.parent.mkdir(parents=True, exist_ok=True)
    lock_path = target.with_suffix('.lock')
    descriptor = os.open(lock_path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        import fcntl
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        events = read_events(run)
        projection = fold(events) if events else None
        current = projection['task']['phase'] if projection else 'absent'
        if kind == 'task_closed':
            # 封账这一格由账本自己补：每个封账的写者（插件、autonomous、监督进程失败）
            # 各自去算一遍「链走完了吗」既会漂，也会漏。写者显式给了就以写者为准。
            for key, value in closure_facts(run).items():
                fields.setdefault(key, value)
        event = dict(schema=SCHEMA, rev=last_rev(events) + 1, kind=kind,
                     # 任务身份由 prepare 建立；后面的写者不必各自去读一遍 `run.json`，
                     # 缺省就从事件流里继承 —— 它本来就写在这条流的每一条上。
                     at=time.time(),
                     task_id=task_id or (projection['task']['task_id'] if projection else ''),
                     job_id=job_id or '', invocation=invocation or '', **fields)
        validate(event)
        # 形状过了还不够：**序列**是否成立由 admit 判，`fold` 用的是同一份。
        admit(current, (projection['jobs'] if projection else {}), event)
        handle = os.open(target, os.O_CREAT | os.O_WRONLY | os.O_APPEND, 0o600)
        try:
            os.write(handle, _line(event))
        finally:
            os.close(handle)
        return event
    finally:
        os.close(descriptor)


def _job_row(event: dict) -> dict:
    kind = event['kind']
    if kind == 'job_queued':
        row = dict(phase='queued')
    elif kind == 'job_started':
        row = dict(phase='running')
    else:
        row = dict(phase=event['outcome'], outcome=event['outcome'],
                   result=event['result'], result_reason=event.get('result_reason', ''))
    # 终态之外的事实**按需**带出来：事件里没有的键就不出现在投影里。
    # 这样旧事件（只写了最小字段的）投影形状不变，新事件多带的现场也不丢。
    for key in ('stopped_reason', 'tool', 'pid', 'pid_identity', 'worker_pid',
                'stage', 'started_at', 'finished_at', 'candidate'):
        if key in event:
            row[key] = event[key]
    if isinstance(event.get('cleanup'), dict):
        row['cleanup'] = dict(event['cleanup'])
    if isinstance(event.get('framework'), dict):
        row['framework'] = dict(event['framework'])
    return row


#: 任务事件上携带的现场字段。与 `_job_row` 同一条规则：事件里有才进投影。
#: 它们回答的是「这次运行在哪儿跑的、跑完留下了什么」，不是第二个相位。
TASK_FACTS = ('invocation', 'pid', 'pid_identity', 'worker_pid', 'stage', 'started_at',
              'started_epoch', 'started_monotonic', 'finished_at', 'duration_s', 'backend',
              'max_rounds', 'task_budget', 'budget', 'corpus', 'execution_context',
              'cleanup', 'error', 'detail', 'summary', 'generation_evidence')


def fold(events: Iterable) -> dict:
    """事件流 → 现在是什么状态。**唯一**的投影函数。

    返回的每个键都是「问题 → 答案」，而不是某个文件的镜像：

        task   {phase, task_id, outcome, reason, …}   任务走到哪、怎么结束的
        jobs   {job_id: {phase, outcome, result, ...}} 单次调用各自的账
        budget {…}                                     预算
        rev                                           最后一条的编号
    """
    events = list(events)
    if not events:
        return dict(task=dict(phase='absent', task_id='', outcome='', reason=''),
                    jobs={}, budget={}, rev=0, last=None, history=[])

    revs = [event.get('rev') for event in events]
    if revs != list(range(1, len(events) + 1)):
        # 断号不是「跳过」，是「有人绕过这个模块写过」—— 那种流的顺序不可信。
        raise JournalError('journal_gap', f'rev 不连续: {revs}')

    task = dict(phase='absent', task_id='', outcome='', reason='')
    jobs: dict = {}
    budget: dict = {}
    for event in events:
        validate(event)
        # 回放也走同一份序列校验：手写进文件的乱序事件不能因为「形状合法」就被接受。
        admit(task['phase'], jobs, event)
        kind = event['kind']
        task['task_id'] = event.get('task_id') or task['task_id']
        if kind in TASK_EVENTS:
            for key in TASK_FACTS:
                if key in event:
                    task[key] = dict(event[key]) if isinstance(event[key], dict) else event[key]
        if kind == 'task_prepared':
            task['phase'] = 'prepared'
        elif kind == 'task_activated':
            task['phase'] = 'active'
        elif kind == 'task_closed':
            task['phase'] = 'closed'
            task['outcome'] = event['outcome']
            task['reason'] = event.get('reason', '')
        elif kind in JOB_EVENTS:
            job_id = event['job_id']
            row = jobs.setdefault(job_id, dict(phase='queued', operation=event['operation'],
                                               invocation='', outcome='', result='none',
                                               result_reason=''))
            row.update(_job_row(event))
            row['operation'] = event['operation']
            row['invocation'] = event.get('invocation') or row['invocation']
            # 刻意**不**在这里把任务推进到 active：激活只有 `task_activated` 一条路。
            # 让 fold 也「顺手」推进的话，同一个状态就有两条到达路径 ——
            # 而那正是这次要消灭的那种东西。
        elif kind in BUDGET_EVENTS:
            if isinstance(event.get('budget'), dict):
                budget.update(event['budget'])
    return dict(task=task, jobs=jobs, budget=budget, rev=last_rev(events),
                last=events[-1], history=[event['kind'] for event in events])


def is_open(projection: dict) -> bool:
    """任务还没封账吗。**只回答任务相位**，不回答任何 Job 的进展。

    一个 Job 的结果仍为 `unknown` 并不让任务变「未结束」；反过来，任务 `closed`
    之后即使某个 Job 的回执还缺，这里也必须返回 False。

    自动恢复**不能**只靠这个函数：它还要与该 invocation 匹配的 worker / supervisor
    存活证据。见 `docs` 里「相位停在非终止处」那条。
    """
    return projection.get('task', {}).get('phase') in ('prepared', 'active')


#: Job 相位 → 监督者状态词表。**这是给读者用的旧词**，不是第二种权威：
#: 它由上面的投影算出来，读者不再各自解析一个文件。旧文件把「排队」和「执行中」
#: 都叫 `running`（靠 `stage` 区分），这里保持同一个口径。
CALL_PHASES = {'queued': 'running', 'running': 'running',
               'completed': 'done', 'failed': 'failed', 'cancelled': 'cancelled'}


def task_root(directory) -> Path:
    """一次调用的目录属于哪个任务目录。

    `tool-calls/<invocation>/` 是 prepare 目录的子目录；其余情况（autonomous 的
    运行根）自己就是任务目录。认的是**布局**，不是目录名里猜出来的东西。
    """
    directory = Path(directory)
    return directory.parent.parent if directory.parent.name == 'tool-calls' else directory


#: 任务相位 → 监督者状态词表。同一个问题在任务层与 Job 层的回答口径必须一致。
TASK_STATES = {'prepared': ('running', 'starting'), 'active': ('running', 'executing'),
               'closed': (None, None)}


def task_view(directory) -> dict | None:
    """整段运行（autonomous）在账本里的样子；账本里没有它就返回 None。

    `phase` 同样用监督者的旧词：prepared/active 都是 `running`（靠 `stage` 分
    `starting` / `executing`），closed 折成 `done` / `failed` / `cancelled`。
    """
    events = read_events(Path(directory))
    if not events:
        return None
    projection = fold(events)
    task = dict(projection['task'])
    phase, stage = TASK_STATES[task['phase']]
    task.update(phase=phase or {'completed': 'done'}.get(task['outcome'], task['outcome']),
                stage=stage, journal_phase=projection['task']['phase'],
                terminal=projection['task']['phase'] == 'closed', rev=projection['rev'])
    return task


def invocation_view(directory, invocation: str = '') -> dict | None:
    """一次调用在账本里的样子；账本里没有它就返回 None。

    读者（status / cancel）用这个，而不是去拼一个由写入方维护的状态文件：
    同一个问题的答案只能有一个来源。

    返回的 `phase` 用监督者的旧词（running / done / failed / cancelled），`stage`
    再区分排队与执行中；`journal_phase` 保留账本自己的词。两套词并存是有意的 ——
    迁移期读者要能对上旧口径，但它不给任何人第二个可以写的地方。
    """
    directory = Path(directory)
    invocation = invocation or directory.name
    events = read_events(task_root(directory))
    if not events:
        return None
    projection = fold(events)
    for job_id, row in projection['jobs'].items():
        if row.get('invocation') != invocation:
            continue
        phase = row['phase']
        view = dict(row, job_id=job_id, journal_phase=phase,
                    phase=CALL_PHASES.get(phase, phase),
                    stage={'queued': 'starting', 'running': 'executing'}.get(phase),
                    terminal=phase in _JOB_TERMINAL,
                    task=dict(projection['task']), rev=projection['rev'])
        return view
    return None


def _framework_rows(events) -> list:
    """事件流里的框架验收决定，按写入顺序（早 → 晚）。"""
    rows = []
    for event in events:
        if (event.get('kind') == 'job_finished'
                and event.get('operation') == 'framework_accept'
                and isinstance(event.get('framework'), dict)):
            rows.append(dict(event['framework'], job_id=event.get('job_id', ''),
                             outcome=event.get('outcome', '')))
    return rows


def framework_decisions(run) -> list:
    """账本里**全部**框架验收决定，按写入顺序（早 → 晚）。

    为什么要「全部」而不只是最近一条：封账要回答的是「**终评那一份**候选的框架决定
    到了没有」，而最近一条可能来自更早的探索轮 —— 只看最近一条，就会把第 1 轮的
    `keep_reference` 读成第 2 轮终评的结论（2026-12-08 实测复现）。
    """
    return _framework_rows(read_events(run))


def latest_framework_decision(run) -> dict | None:
    """最近一次框架验收的决定，没有则 None。

    返回 `framework` 字段（验证轮 / 源码哈希 / 契约哈希 / 输入清单哈希 / 实际调用 /
    决定 / 下一步）加上 job_id 与 outcome。维护者据此从结论查回源码；resume 把它
    带进回包，使框架结论回流到同一任务的下一步，而不是只留在一次工具回包里。

    ⚠️ 它**不认身份**：不比对终评轮次、源码或契约。要判断「这条流最后一步走完了没有」
    用 `bound_framework_decision`。
    """
    rows = framework_decisions(run)
    return rows[-1] if rows else None


def bound_framework_decision(run, *, verification_round, source_hash, contract_hash) -> dict | None:
    """绑定到**同一份终评身份**（轮次 + 源码 + 契约）的最新一条决定；没有就 None。

    三格一起比是刻意的：同源码的探索轮与终评轮结论不能互相顶替（轮次不同），
    换过判据的任务也不能拿旧决定封账（契约不同）。缺任何一格 ⇒ 绑不上（返回 None），
    失败方向是「还差最后一步」，不是「走完了」。
    """
    for row in reversed(framework_decisions(run)):
        if (row.get('verification_round') == verification_round
                and row.get('source_hash') == source_hash
                and row.get('contract_hash') == contract_hash):
            return row
    return None
