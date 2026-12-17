"""Host-owned generation: publish domain facts without making model requests."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import time
import uuid
from contextlib import contextmanager
from copy import deepcopy

from ..core.contract import freeze_from_task
from ..core.run_contract import code_hash, digest
from ..core.run_layout import write_once_artifact


#: 默认工作流。**v0.9 起是 `host`**。
#:
#: 2026-12-08：旧内层循环退役，`legacy` 工作流模式随之退役。默认值此前留在
#: `legacy`，理由是「独立 CLI 与裸跑保留原行为」—— **该依据已失效**：那条无人值守
#: 流程没有真实用户，于是留着它只是让两个互斥的编排路径长期并存、让 `hitl_tools`
#: 同时服务两代工具面。
#:
#: 正式路径本来就由捆包选定（`integrations/dsh-operator/cordis.patch.yml` 设
#: `OPERATOR_AGENT_WORKFLOW: host`），并由 `tests/hygiene/test_manifest.py` 钉住
#: 「捆包必须选 host」。这次是让**源码默认值**与之一致，而不是改变产品行为。
#:
#: 决策与影响面见 `docs/architecture/legacy-loop-retirement-20261208.md`。
DEFAULT_WORKFLOW = 'host'

WORKFLOWS = ('host',)

#: 2026-12-08 退役的 legacy 工作流模式。**环境里还指着它的旧启动器必须响**：
#: 静默降级到 host 会让旧启动器以为自己在跑无人值守内层循环，而那条路已经没有了 ——
#: 旧启动器会把普通验证读成整段运行的结果，而没有任何东西会红。
RETIRED_WORKFLOWS = ('legacy',)


def refuse_retired_workflow():
    """环境里还指着已退役的 legacy 工作流就明确拒绝（2026-12-08）。"""
    value = os.environ.get('OPERATOR_AGENT_WORKFLOW')
    if value in RETIRED_WORKFLOWS:
        from .hitl_tools import ToolError
        raise ToolError('legacy_workflow_retired',
                        'legacy 工作流模式已于 2026-12-08 随旧内层循环一并退役'
                        '（operator_run / operator_repair / operator_bench 已从工具面删除）。'
                        '清掉 OPERATOR_AGENT_WORKFLOW 或改成 host 后重启 —— '
                        '否则会静默进入 host 工作流，而旧启动器会把普通验证'
                        '当成无人值守整段运行的结果读走。')


#: 2026-12-07 退役的 S5 supervised 配置。**留着这些变量不清的旧启动器必须响**：
#: 提交前这套配置会得到「只开放受监督 SSH L2」的工具面；退役后它会**静默**进入普通
#: 工作流 —— 而旧启动器会把普通验证当成监督结果读走，且没有任何东西会红。
RETIRED_S5_KEYS = ('OPERATOR_AGENT_S5_DEV_URL', 'OPERATOR_AGENT_S5_DEV_TOKEN',
                   'OPERATOR_AGENT_S5_DEV_CONTRACT', 'OPERATOR_AGENT_S5_DEV_BACKEND',
                   'OPERATOR_AGENT_S5_DEV_TIMEOUT', 'OPERATOR_AGENT_S5_DEV_CONFIG')


def refuse_retired_s5():
    """环境里还留着已退役的 S5 supervised 配置就明确拒绝（2026-12-08）。"""
    hits = [key for key in RETIRED_S5_KEYS if key in os.environ]
    if hits:
        from .hitl_tools import ToolError
        raise ToolError('s5_supervised_retired',
                        'S5 supervised 模式已于 2026-12-07 退役，但环境里还留着它的配置：'
                        + ', '.join(hits)
                        + '。清掉这些变量后重启 —— 否则当前会静默进入普通工作流：'
                          '验证默认走 mock，旧启动器会把普通验证当成监督结果。')


def mode():
    """当前的 workflow 名。非法值当场拒绝，不静默降级。"""
    refuse_retired_s5()
    refuse_retired_workflow()
    value = os.environ.get('OPERATOR_AGENT_WORKFLOW', DEFAULT_WORKFLOW)
    if value not in WORKFLOWS:
        from .hitl_tools import ToolError
        raise ToolError('invalid_workflow',
                        f'OPERATOR_AGENT_WORKFLOW 只能是 {WORKFLOWS}，实际 {value!r}')
    return value


def enabled():
    return mode() == 'host'


@contextmanager
def workflow_mode(name):
    """在**限定作用域内**切到某个 workflow，退出时恢复。

    为什么不是直接改全局 env：pytest 是一个进程跑完的，`os.environ[...] = 'legacy'`
    会串到同一会话里后面所有用例上 —— 那正是本仓一直在防的「跨用例串味」。
    legacy 的 harness 只需要在**它自己那次分派期间**是 legacy。
    """
    if name not in WORKFLOWS:
        raise ValueError(f'workflow 只能是 {WORKFLOWS}，实际 {name!r}')
    previous = os.environ.get('OPERATOR_AGENT_WORKFLOW')
    os.environ['OPERATOR_AGENT_WORKFLOW'] = name
    try:
        yield name
    finally:
        if previous is None:
            os.environ.pop('OPERATOR_AGENT_WORKFLOW', None)
        else:
            os.environ['OPERATOR_AGENT_WORKFLOW'] = previous


@contextmanager
def prepare_lock(run):
    import fcntl
    run.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(run/'.host-prepare.lock', os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)


def observed_hardware(run) -> str:
    """机器上**探测到**的型号 (最新一轮验证的环境身份里的 `name`)。

    为什么: 声明常常给的是**族名** ("nvidia_gpu" / "ascend"), 而卡表按**具体型号**
    分行 ⇒ 族名在卡表里没有对应行, 生成侧于是只拿到声明里有的那两样 (warp / 向量宽),
    smem 上界、每 SM 最大线程数**全部缺席** —— 第三片 (约束前移) 要补的那个缺口在
    族名声明下原样还在: 生成侧看不见, 检查侧 (真机上按探测到的型号取 caps) 看得见。

    所以把**探测到的**型号给回生成侧, 让它认出该用卡表里哪一行 (只借**同族**的:
    声明 "ascend" 而机器是 H20 时, H20 的数不会顶替昇腾的目标)。

    读不到 ⇒ 空串 (「没有观测」是缺席, 不是空串冒充「观测到了但没名字」)。

    ⚠️ **每一格都要过类型这一关** (评审 P2): 较新且**无关**的一轮 `result.json`
    坏成 `null` (合法 JSON 但不是对象) 时, `payload.get(...)` 炸 AttributeError ——
    而这条读取在**上下文装配**的路上: 它一炸, 连「选中轮通过了完整性检查」这件事
    都白做了 (宿主拿不到上下文, 于是连改都无从改起)。所以: 不是对象 ⇒ **跳过
    这一轮**, 继续往旧轮找; 全部读不出 ⇒ 空串 (没有观测)。
    """
    try:
        candidates = sorted(run.glob('verify-*/result.json'),
                            key=lambda path: _round_of(path.parent.name))
    except OSError:
        return ""
    for path in reversed(candidates):
        try:
            payload = json.loads(path.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            continue
        if not isinstance(payload, dict):
            continue                   # 不是对象 ⇒ 当作这一轮没有观测 (不炸)
        binding = payload.get('binding')
        if not isinstance(binding, dict):
            continue
        environment = binding.get('environment')
        if not isinstance(environment, dict):
            continue
        name = environment.get('name')
        if isinstance(name, str) and name.strip():
            return name.strip()
    return ""


def _round_of(name):
    """`verify-12` → 12 (认不出 → -1)。按**轮号**排序, 不按字典序 (verify-10 < verify-2)。"""
    tail = str(name or '').rsplit('-', 1)[-1]
    return int(tail) if tail.isdigit() else -1


def prepared_task(run_dir):
    from .hitl_tools import ToolError, rebuild_prepared_task
    run = Path(run_dir).resolve()
    try:
        declaration = json.loads((run/'declaration.json').read_text())
        recorded = json.loads((run/'contract.json').read_text())
    except (OSError, ValueError) as error:
        raise ToolError('run_not_prepared', 'Prepare a valid task directory first.') from error
    task = rebuild_prepared_task(run, declaration, recorded)
    contract = freeze_from_task(task)
    if recorded.get('hash') != contract.hash or digest(recorded.get('contract')) != digest(contract.as_dict()):
        raise ToolError('contract_drift', 'The prepared task or frozen contract changed.')
    return run, task, contract


def _verification_materials(run, contract, backend, verification_round):
    from .hitl_tools import ToolError
    directory = run/f'verify-{verification_round}'
    try:
        if directory.is_symlink() or (directory/'complete.json').is_symlink():
            raise ValueError('verification directory or receipt is a symlink')
        complete = json.loads((directory/'complete.json').read_text())
        if (complete.get('schema') != 'operator-tool-evidence-complete-v1'
                or complete.get('evidence_complete') is not True):
            raise ValueError('complete verification receipt required')
        members = complete['files_sha256']
        checked = {}
        for name in ('result.json', 'candidate.py', 'report.md'):
            path = directory/name
            data = path.read_bytes()
            if path.is_symlink() or hashlib.sha256(data).hexdigest() != members[name]:
                raise ValueError('verification member drift')
            checked[name] = data
        verification = json.loads(checked['result.json'])
        source = checked['candidate.py'].decode('utf-8')
        if (verification.get('schema') != 'operator-tool-evidence-v1'
                or verification.get('evidence_complete') is not True
                or verification.get('round') != verification_round
                or (backend is not None and verification.get('backend') != backend)
                or verification['contract_hash'] != contract.hash
                or verification['source_hash'] != code_hash(source)
                or complete['binding'] != verification['binding']):
            raise ValueError('verification binding drift')
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise ToolError('verification_refused', 'Completed source-bound verification is required.') from error
    return source, verification, directory


def _checked_profile(run, entry, contract, verification):
    """Read only committed, task-owned members and check their producing identities."""
    from ..decide.bench_cases import profile_case_spec, profile_input_matches
    from ..execute.gpu_lease import full_uuid

    directory = run / f"profile-{entry['id']}"
    if directory.is_symlink() or Path(entry['receipt']) != directory/'receipt.json':
        raise ValueError('profile path mismatch')
    manifest = directory/'complete.json'
    if manifest.is_symlink():
        raise ValueError('unexpected manifest link')
    complete = json.loads(manifest.read_bytes())
    binding = complete['binding']
    hashes = complete['files_sha256']
    if (complete['schema'] != 'operator-profile-complete-v1'
            or complete['evidence_complete'] is not True
            or binding['profile_id'] != entry['id'] or 'receipt.json' not in hashes):
        raise ValueError('invalid profile envelope')
    checked = {}
    for name, expected in hashes.items():
        path = directory/name
        if Path(name).name != name or path.is_symlink() or not path.is_file():
            raise ValueError('invalid profile member')
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError('profile member drift')
        if name in ('receipt.json', 'result.json'):
            checked[name] = json.loads(data)
    receipt = checked['receipt.json']
    if (receipt['schema'] != ('operator-nsys-v1' if entry.get('kind') == 'nsys' else 'operator-profile-v1')
            or any(receipt[k] != binding[k] for k in
                   ('profile_id', 'verification_round', 'source_hash'))
            or type(receipt['verification_round']) is not int
            or type(receipt['profile_id']) is not int
            or not all(isinstance(receipt.get(k, {}), dict) for k in ('case', 'ncu', 'totals'))
            or not receipt['launches'] or not isinstance(receipt['launches'], list)
            or not all(isinstance(item, dict) for item in receipt['launches'])):
        raise ValueError('invalid profile receipt')
    if receipt['verification_round'] != verification['round']:
        return None
    if receipt['source_hash'] != verification['source_hash']:
        raise ValueError('source mismatch')
    if verification['backend'] == 'ssh':
        case = receipt['case']
        index = case['index']
        runner = checked['result.json']
        gpu = receipt['gpu']
        metrics, = [v['metrics'] for v in verification['verdicts'] if v['level'] == 'L3']
        runtime = metrics['timing_receipt']['calibration_identity']['runtime']
        device = full_uuid(runtime['gpu_uuid'])
        if (receipt['contract_hash'] != contract.hash or binding['contract_hash'] != contract.hash
                or type(index) is not int or not 0 <= index < len(contract.cases)
                or not case['digest'] or case['digest'] != binding['case_digest']
                or case['digest'] != profile_case_spec(contract.cases[index])['digest']
                or not profile_input_matches(contract.cases[index], runner)
                or not device or device != full_uuid(gpu['uuid'])
                or device != full_uuid(runner['gpu_uuid']) or gpu['index'] != metrics['selected_gpu']
                or runner['success'] is not True or receipt['hashes'] != {
                    k: v for k, v in hashes.items() if k != 'receipt.json'}):
            raise ValueError('profile binding mismatch')
    receipt['receipt_sha256'] = hashes['receipt.json']
    receipt['evidence'] = str(manifest)
    return receipt


def _profile_evidence(run, contract, verification, profile_id=None):
    from .hitl_tools import ToolError
    from ..execute.profile_budget import ProfileBudget, ProfileBudgetError
    try:
        ledger = ProfileBudget(run).snapshot()
    except ProfileBudgetError as error:
        raise ToolError(error.code, error.detail) from error
    evidence, refused = [], []
    for entry in ledger['entries']:
        if entry['status'] != 'completed' or (profile_id is not None and entry['id'] != profile_id):
            continue
        try:
            receipt = _checked_profile(run, entry, contract, verification)
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            refused.append(dict(profile_id=entry['id'], reason='profile_evidence_refused'))
            continue
        if receipt is not None:
            evidence.append(receipt)
    return evidence, refused


def _compatible_capture(origin, target):
    """A replayed source must still identify the same runtime and physical GPU."""
    if origin['source_hash'] != target['source_hash'] or origin['backend'] != target['backend']:
        return False
    if origin['round'] == target['round']:
        return True
    if origin['backend'] != 'ssh':
        return True
    pinned = origin['binding']['pinned_target']
    if not pinned.get('host') or pinned != target['binding']['pinned_target']:
        return False
    identities = []
    for verification in (origin, target):
        if verification['levels'].get('L2') is not True:
            return False
        metrics, = [v['metrics'] for v in verification['verdicts'] if v['level'] == 'L3']
        runtime = metrics['timing_receipt']['calibration_identity']['runtime']
        identity = [metrics['selected_gpu']] + [runtime[k] for k in
                    ('gpu_uuid', 'driver', 'cuda', 'torch', 'triton')]
        if any(value in (None, '') for value in identity):
            return False
        identities.append(identity)
    return identities[0] == identities[1]


def _source_profiles(run, contract, backend, source_hash, kind='ncu', target=None):
    """Validate the original sealed round before reusing its counters."""
    from ..execute.profile_budget import ProfileBudget, ProfileBudgetError
    if not isinstance(source_hash, str) or not source_hash:
        return []
    rows = []
    try:
        entries = ProfileBudget(run).snapshot()['entries']
    except ProfileBudgetError:
        return []
    for entry in entries:
        if entry['status'] != 'completed' or entry.get('kind', 'ncu') != kind:
            continue
        try:
            manifest = run/f"profile-{entry['id']}"/'complete.json'
            if manifest.is_symlink() or manifest.parent.is_symlink():
                continue
            binding = json.loads(manifest.read_bytes())['binding']
            number = binding['verification_round']
            if type(number) is not int or number < 1 or binding['source_hash'] != source_hash:
                continue
            _, origin, _ = _verification_materials(run, contract, backend, number)
            if origin['round'] != number or (target and not _compatible_capture(origin, target)):
                continue
            row = _checked_profile(run, entry, contract, origin)
            if row is not None and row['source_hash'] == source_hash:
                rows.append(row)
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue
    return rows


def _profile_refs_by_source(run, contract, backend, source_hash, kind='ncu', target=None):
    refs = []
    for row in _source_profiles(run, contract, backend, source_hash, kind, target):
        case = row.get('case') or {}
        refs.append(dict(profile_id=row['profile_id'], source_hash=row['source_hash'],
                         verification_round=row['verification_round'], kind=kind,
                         metric_group=(row.get('ncu') or {}).get('metric_group', 'basic'),
                         case_index=case.get('index', 0), case_digest=case.get('digest'),
                         receipt_sha256=row['receipt_sha256']))
    return refs


def comparison_review(run, record, contract=None, backend='ssh'):
    """Recompute existing comparisons without publishing or repairing any files."""
    directory = run/'profile-comparisons'
    eid = record['id']
    try:
        if directory.is_symlink() or (directory.exists() and not directory.is_dir()):
            raise ValueError('invalid comparison directory')
        paths = [p for p in directory.glob('*.json') if p.name.startswith(eid + '-')]
        if not paths:
            return 'not_observed', None
        path, = paths
        if path.is_symlink() or not path.is_file():
            raise ValueError('invalid comparison path')
        parent, child = path.stem[len(eid)+1:].split('-')
        if contract is None:
            _, _, contract = prepared_task(run)
        result = _profile_comparison(run, contract, backend, eid, int(parent), int(child),
                                     record['child_verification_round'], read_only=True)
        if result['evidence'] != str(path):
            raise ValueError('comparison path drift')
        report = result['context']['comparison']
        return report['counters']['hypothesis'], report
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return 'comparison_unreadable', None


def _select_capture(refs, number, excluded=None):
    """Prefer the requested round and never use one receipt for both observations."""
    eligible = (ref for ref in refs if ref != excluded)
    return min(eligible, key=lambda ref: ref['verification_round'] != number, default=None)


def _counter_plan(run, contract, backend, experiments):
    """Return the cheapest pending comparison and checked pairs, newest first."""
    from .hitl_tools import ToolError
    links, reviews = [], []
    for record in reversed(experiments):
        if not isinstance(record, dict) or record.get('status') != 'verified':
            continue
        if not record.get('metric_prediction'):
            continue
        experiment_id = record.get('id')
        if not isinstance(experiment_id, str):
            continue
        status, report = comparison_review(run, record, contract, backend)
        if report is not None:
            reviews.append((record, report))
            continue
        if status == 'comparison_unreadable':
            links.append(dict(experiment_id=experiment_id, error=status))
            continue
        child_round = record.get('child_verification_round')
        parent_round = record.get('parent_verification_round')
        if type(child_round) is not int or type(parent_round) is not int:
            continue
        if (record.get('levels') or {}).get('L2') is False:
            continue
        try:
            _, parent_v, _ = _verification_materials(run, contract, backend, parent_round)
            _, verification, _ = _verification_materials(run, contract, backend, child_round)
            if (parent_v['source_hash'] != record.get('parent_source_hash')
                    or verification['source_hash'] != record.get('child_source_hash')):
                continue
        except ToolError:
            continue
        levels = record.get('levels') or verification.get('levels') or {}
        if levels.get('L2') is not True:
            # 子代没过 L2：没有可采的子代源码，这个预测只能记成「未验证」。
            continue
        parents = _profile_refs_by_source(run, contract, backend, parent_v['source_hash'],
                                          target=parent_v)
        children = _profile_refs_by_source(run, contract, backend, verification['source_hash'],
                                           target=verification)
        parent = _select_capture(parents, parent_round)
        child = _select_capture(children, child_round, parent)
        if parent and child and any(parent[k] != child[k] for k in
                                    ('metric_group', 'case_index', 'case_digest')):
            links.append(dict(experiment_id=experiment_id, error='capture_identity_mismatch'))
            continue
        config = parent or child or {}
        steps = []
        for role, ref, number in [('parent', parent, parent_round), ('child', child, child_round)]:
            if ref is None:
                steps.append(dict(call='operator_profile', verification_round=number, role=role,
                                  metric_group=config.get('metric_group', 'extended'),
                                  case_index=config.get('case_index', 0)))
        links.append(dict(experiment_id=experiment_id, parent_round=parent_round,
                          child_round=child_round,
                          parent_profile_id=(parent or {}).get('profile_id'),
                          child_profile_id=(child or {}).get('profile_id'),
                          captures_needed=len(steps), capture_steps=steps))
    def priority(link):
        return link.get('captures_needed', 3), -link.get('child_round', 0)

    return min(links, key=priority, default=None), reviews


def profile_summary(receipt, verification=None):
    if receipt.get('schema') == 'operator-nsys-v1':
        return dict(kind='nsys', nsys=receipt['nsys'], candidate=receipt['totals'],
                    range_count=len(receipt['launches']), **{key: receipt[key] for key in
                    ('profile_id', 'verification_round', 'source_hash', 'receipt_sha256', 'evidence')})
    keys = ('profile_id', 'verification_round', 'source_hash', 'receipt_sha256', 'gpu',
            'totals', 'range_ok', 'decoy_seen', 'wall_s', 'evidence')
    from ..generate.optimize_diagnoser import hardware_diagnosis
    from ..execute.profiling.ncu_profile import capture_capability
    summary = {key: receipt.get(key) for key in keys}
    summary['capability'] = capture_capability(receipt)
    capacity = next(((v.get('metrics') or {}).get('shared_mem_per_sm_kb')
                     for v in (verification or {}).get('verdicts', []) if v.get('level') == 'L3'), None)
    summary['hardware'] = hardware_diagnosis(receipt['launches'], shared_mem_per_sm_kb=capacity)
    summary['metric_group'] = (receipt.get('ncu') or {}).get('metric_group', 'basic')
    case = receipt.get('case') or {}
    summary.update(case_index=case.get('index'), case_digest=case.get('digest'),
                   ncu_version=(receipt.get('ncu') or {}).get('version'),
                   launch_count=len(receipt['launches']))
    fields = ('kernel', 'grid_blocks', 'sm_count', 'block_threads', 'sm_throughput_pct',
              'dram_throughput_pct', 'tensor_active_pct', 'local_load_sectors', 'local_store_sectors',
              'registers_per_thread', 'shared_memory_bytes_per_block',
              'warps_pct', 'long_scoreboard_pct', 'l2_hit_pct', 'occupancy_limit_blocks_per_sm')
    summary['launches'] = [{k: row[k] for k in fields if k in row}
                           for row in receipt['launches'][:1]]
    return summary


def _profile_detail(run, contract, verification, profile_id, offset, limit):
    from .hitl_tools import ToolError
    if (type(profile_id) is not int or profile_id < 1 or type(offset) is not int
            or offset < 0 or type(limit) is not int or not 1 <= limit <= 16):
        raise ToolError('profile_page_invalid', 'Require profile_id >= 1, offset >= 0, limit 1..16')
    rows, refused = _profile_evidence(run, contract, verification, profile_id)
    if refused or len(rows) != 1:
        raise ToolError('profile_evidence_refused', 'No unique verified profile for this round and id')
    receipt = rows[0]
    launches = receipt['launches']
    if offset >= len(launches):
        raise ToolError('profile_page_invalid', 'Offset outside captured launches')
    detail = profile_summary(receipt, verification)
    detail.update(ncu=receipt.get('ncu'), cache_conditions=receipt.get('cache_conditions'),
                  reexport=receipt.get('reexport'), offset=offset)
    payload = dict(ok=True, workflow='host', run_dir=str(run), contract_hash=contract.hash,
                   context=dict(phase='profile_detail', profile=detail), model_calls=0)
    for end in range(min(offset + limit, len(launches)), offset, -1):
        detail.update(launches=launches[offset:end], next_offset=end if end < len(launches) else None)
        if reply_size(payload) <= CONTEXT_REPLY_LIMIT:
            return payload
    raise ToolError('context_too_large', 'A single profile launch exceeds the inline result size')


#: 实验记录的 schema。一条记录回答「为什么会做这次实验、它到底改了什么、结果如何」——
#: 这是「维护者能从 run 目录查回 Agent 为什么选这次实验」那条标志的载体。
EXPERIMENT_SCHEMA = 'operator-experiment-v1'

#: 上下文回包的上界（字符）。超了就不落地、给一个可归因的拒绝 —— 一份大到被截断的
#: 上下文比没有更坏：模型会照着半截材料做决定，而没人看得见它缺了什么。
CONTEXT_REPLY_LIMIT = 48000


def reply_size(payload):
    """Measure compact MCP JSON in the same UTF-16 units as the JS host."""
    return len(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode('utf-16-le')) // 2


def _optimization_budget(budget):
    """Project the journal fields needed for the next edit, keeping the evidence links."""
    def subset(row, keys):
        return {key: row[key] for key in keys if key in row} if row else row

    view = dict(budget)
    for key in ('baseline', 'best_candidate'):
        candidate = subset(view.get(key), ('round', 'source_hash', 'source', 'evidence', 'role', 'scope'))
        if candidate:
            candidate['performance'] = subset(view[key].get('performance'), (
                'median_time_ms', 'speedup_vs_baseline', 'l3_passed', 'measurement_validity',
                'measurement_can_persist', 'benchmark_contaminated'))
            view[key] = candidate
    for key, fields in (
        ('noise_band', ('pct', 'source', 'created_epoch', 'channel')),
        ('last_correct_candidate', ('source_hash', 'verification_id', 'evidence', 'scope')),
        ('model_budget', ('enforcement', 'receipt_verified', 'limits', 'calls', 'tokens')),
    ):
        if key in view:
            view[key] = subset(view[key], fields)
    return view


def _fit_optimization(payload):
    # Narrow only the inline view. Keep complete parent evidence and history on disk.
    context = payload['context']
    payload['context'] = dict(context, optimization=deepcopy(context['optimization']))
    opt = payload['context']['optimization']
    history = opt['experiment_history']
    omitted = opt['omitted'] = {}
    if payload.get('host_task'):
        payload['host_task'] = _optimization_budget(payload['host_task'])
        omitted['budget_details'] = 'journal.jsonl'
    # Prefer a little headroom for longer paths, counters and timestamps. The
    # hard limit remains unchanged when only required evidence is left.
    target = CONTEXT_REPLY_LIMIT - 3000
    if reply_size(payload) <= target:
        return
    if history:
        for row in history:
            for key in list(row):
                if key not in ('id', 'status', 'child_source_hash', 'child_verification_round'):
                    del row[key]
        omitted['history_details'] = len(history)
    while history and reply_size(payload) > target:
        history.pop(0)
        omitted['older_experiments'] = omitted.get('older_experiments', 0) + 1
    if reply_size(payload) > target:
        for row in opt['profile_evidence']:
            row.pop('launches', None)
        omitted['launches'] = True
    if reply_size(payload) > target:
        opt['profile_evidence'] = opt['experiment']['observed_result']
        omitted['profile_summary'] = True


def _required_reply_too_large(payload):
    # A long model-authored hypothesis is recoverable by shortening it. It must
    # not let the caller bypass exploration with a manufactured size failure.
    minimum = deepcopy(payload)
    experiment = minimum['context']['optimization']['experiment']
    for key in ('bottleneck_hypothesis', 'expected_metric_change', 'change_description'):
        experiment[key] = ''
    experiment['metric_prediction'] = None
    return reply_size(minimum) > CONTEXT_REPLY_LIMIT


#: 判「两次读数可比」时要求一致的身份项。少一项都得判不可比：换了卡、换了计时身份、
#: 或换了 L2 冲刷，两个数字之间就没有共同指称对象。
_COMPARABLE_FIELDS = ('timing_identity_hash', 'timing_protocol', 'timing_channel',
                      'selected_gpu', 'gpu_uuid', 'torch_version', 'triton_version',
                      'cuda_version', 'l2_flush_bytes', 'pair_repeat')

#: 实验记录里 `independent_l3` 只收这几个键（闭合集合）：它是**投影**，不是判决原文。
_INDEPENDENT_L3_KEYS = ('level', 'passed', 'message', 'median_time_ms', 'speedup_vs_baseline',
                        'objective_speedup', 'measurement_validity', 'performance_verdict',
                        'evidence')


def _experiments_dir(run):
    return Path(run) / 'experiments'


def _write_experiment_event(run, experiment_id, parent_hash, event):
    """把一条实验事件写进 `experiments/<id>.json`（同 id 覆盖，先写临时名再替换）。

    为什么不是只追加：一条实验有「计划」和「验证完成」两个时刻，而**读的人要的是一条
    完整的记录**（计划时的假设 + 验证后的对着）。分两个文件就得让每个读者自己拼，
    拼错一次就多一种「为什么选这次实验」的答案。
    """
    directory = _experiments_dir(run)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f'{experiment_id}.json'
    record = {}
    if path.is_file() and not path.is_symlink():
        try:
            current = json.loads(path.read_text(encoding='utf-8'))
            if isinstance(current, dict) and current.get('schema') == EXPERIMENT_SCHEMA:
                record = current
        except (OSError, ValueError, UnicodeError):
            record = {}
    merged = dict(record, **event)
    merged.setdefault('schema', EXPERIMENT_SCHEMA)
    merged.setdefault('id', experiment_id)
    merged.setdefault('created_at', time.time())
    if parent_hash:
        merged.setdefault('parent_source_hash', parent_hash)
    staging = directory / f'.{experiment_id}.{os.getpid()}.tmp'
    staging.write_text(json.dumps(merged, ensure_ascii=False, sort_keys=True), encoding='utf-8')
    os.replace(staging, path)
    return merged


def _performance_comparable(left, right):
    """两次 L3 读数是否可比：身份项**都在**且逐项相等。缺项按不可比（失败关闭）。

    2026-12-07 修：以前只比 `!=`，于是两边都缺身份项时 `None == None` 也算「可比」，
    两条只有延迟的裸记录就能算出一个 50% 的「改善」。缺证据不是证据。
    """
    if not isinstance(left, dict) or not isinstance(right, dict):
        return False, ['performance_missing']
    missing = [name for name in _COMPARABLE_FIELDS
               if left.get(name) is None or right.get(name) is None]
    if missing:
        return False, ['performance_identity_missing']
    from ..execute.host_task_budget import _eligible_performance
    if not all(_eligible_performance(row) for row in (left, right)):
        return False, ['measurement_ineligible']
    reasons = [f'{name}_mismatch' for name in _COMPARABLE_FIELDS
               if left.get(name) != right.get(name)]
    return (not reasons), reasons


def _l3_comparison(planned, records, result):
    """这次实验相对**父代**与**子代之前的最好**各改善了多少。

    为什么父代要按**精确轮次**取：同一份源码可以被验多次（探索、终评、追认），拿「同
    source_hash 的最后一条」会取到子代之后的那次，于是「这次实验带来了什么」永远算不准。
    """
    child_round = result.get('round')
    parent_round = planned.get('parent_verification_round')
    parent_hash = planned.get('parent_source_hash')
    by_round = {row.get('id'): row for row in records if isinstance(row, dict)}
    child = by_round.get(child_round) or {}
    parent = by_round.get(parent_round) if by_round.get(parent_round, {}).get(
        'source_hash') == parent_hash else None
    # 子代**之前**最好的那个：同一父源码、有性能读数、轮次早于子代。
    from ..execute.host_task_budget import _eligible_performance
    before = [row for row in records
              if isinstance(row, dict) and row.get('source_hash') == parent_hash
              and row.get('id') != child_round and (row.get('id') or 0) < (child_round or 0)
              and _eligible_performance(row.get('performance'))]
    best = min(before, key=lambda row: row['performance']['median_time_ms']) if before else None
    child_median = (child.get('performance') or {}).get('median_time_ms')

    def compare(reference):
        if not reference:
            return dict(round=None, comparable=False, reasons=['reference_round_missing'],
                        delta_pct=None, median_time_ms=None)
        reference_median = (reference.get('performance') or {}).get('median_time_ms')
        comparable, reasons = _performance_comparable(reference.get('performance'), child.get('performance'))
        delta = None
        if comparable and reference_median and child_median:
            delta = round((reference_median - child_median) / reference_median * 100.0, 6)
        return dict(round=reference.get('id'), comparable=comparable, reasons=reasons,
                    delta_pct=delta, median_time_ms=reference_median)

    parent_view, best_view = compare(parent), compare(best)
    # 「当前最好」也必须建立在一对**可比**的读数上：比较失败时只说「不知道」，
    # 不许凭耗时单独置真 —— 这个字段会回流给 Agent。
    is_best = (child_median is not None and best_view['comparable']
               and (best_view['median_time_ms'] is None or child_median < best_view['median_time_ms']))
    return dict(child_verification_round=child_round, child_median_time_ms=child_median,
                parent_verification_round=parent_view['round'],
                parent_comparable=parent_view['comparable'],
                parent_reasons=parent_view['reasons'],
                parent_delta_pct=parent_view['delta_pct'],
                best_verification_round=best_view['round'],
                best_comparable=best_view['comparable'],
                best_reasons=best_view['reasons'],
                best_delta_pct=best_view['delta_pct'],
                best_median_time_ms=best_view['median_time_ms'],
                is_current_best=is_best)


def _record_experiment_verification(run, experiment_id, child_source, result, records=None,
                                    contract=None, backend=None):
    """把「这次实验被验证了」写回记录：子代源码、独立 L3 投影、与父/最好的对照。"""
    directory = _experiments_dir(run)
    path = directory / f'{experiment_id}.json'
    try:
        planned = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError, UnicodeError):
        return None
    # `records` 由调用方显式给（verify 的回包只带**预算视图**，账本快照不进对外 JSON）；
    # 传 None 时退回从 result 里读 —— 兼容直接构造 result 的调用方。
    if records is None:
        records = list(((result.get('host_task') or {}).get('records')) or [])
    records = list(records)
    verdicts = [row for row in result.get('verdicts') or []
                if isinstance(row, dict) and row.get('level') == 'L3']
    verdict = verdicts[0] if verdicts else {}
    metrics = verdict.get('metrics') or {}
    levels = {row.get('level'): bool(row.get('passed'))
              for row in result.get('verdicts') or []
              if isinstance(row, dict) and row.get('level')}
    independent = {key: value for key, value in dict(
        level=verdict.get('level'), passed=verdict.get('passed'), message=verdict.get('message'),
        median_time_ms=metrics.get('median_time_ms'),
        speedup_vs_baseline=metrics.get('speedup_vs_baseline'),
        objective_speedup=(metrics.get('objective') or {}).get('speedup'),
        measurement_validity=metrics.get('measurement_validity'),
        performance_verdict=metrics.get('performance_verdict'),
        evidence=result.get('evidence')).items() if key in _INDEPENDENT_L3_KEYS and value is not None}
    change = _actual_source_change(_read_round_source(run, planned.get('parent_verification_round')),
                                   child_source)
    # Enrich only verified NCU refs. Never replace a pre-registered receipt hash.
    observed = [row for row in (planned.get('observed_result') or []) if isinstance(row, dict)]
    capture = None
    if contract is not None and planned.get('parent_source_hash'):
        from .hitl_tools import ToolError
        try:
            _, target, _ = _verification_materials(run, contract, backend,
                                                    planned['parent_verification_round'])
            refs = _profile_refs_by_source(run, contract, backend, planned['parent_source_hash'],
                                            target=target)
        except (ToolError, KeyError):
            refs = []
        known = {row.get('profile_id'): row for row in observed}
        eligible = []
        for ref in refs:
            original = known.get(ref['profile_id'])
            if original is None:
                observed.append(ref)
            elif original.get('receipt_sha256') != ref['receipt_sha256']:
                continue
            eligible.append(ref)
        capture = _select_capture(eligible, planned.get('parent_verification_round'))
    return _write_experiment_event(run, experiment_id, '', dict(
        status='verified', child_source_hash=code_hash(child_source),
        child_verification_round=result.get('round'),
        change=change, independent_l3=independent, levels=levels,
        observed_result=observed, parent_capture=capture,
        l3_comparison=_l3_comparison(planned, records, result),
        next_action='host_review_then_independent_l3'))


def _read_round_source(run, verification_round):
    """某一轮封存的候选源码；读不出来返回空串（差异那一段留空，而不是猜）。"""
    if not isinstance(verification_round, int):
        return ''
    try:
        return (Path(run) / f'verify-{verification_round}' / 'candidate.py').read_text(encoding='utf-8')
    except (OSError, UnicodeError):
        return ''


_ASSIGNMENT = None


def _actual_source_change(parent_source, child_source):
    """父/子源码里**真的改了**的配置项，以及文本差异。

    为什么从代码里抽而不是从模型的描述里取：模型说「我调大了 BLOCK_SIZE_K」与代码里
    真的改了是两件事，而下游（报告、对照）要的是后者。只认 `NAME = VALUE` 赋值行，
    值按**字符串**比较 —— 这一步不解释语义，只回答「这一行是不是变了」。
    """
    import re
    global _ASSIGNMENT
    if _ASSIGNMENT is None:
        _ASSIGNMENT = re.compile(r'^(\s*)([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.+?)\s*$')

    def assignments(text):
        found = {}
        for line in (text or '').splitlines():
            match = _ASSIGNMENT.match(line)
            if match:
                found[match.group(2)] = match.group(3)
        return found

    before, after = assignments(parent_source), assignments(child_source)
    changes = {name: dict(before=before.get(name), after=after.get(name))
               for name in sorted(set(before) | set(after))
               if before.get(name) != after.get(name)}
    import difflib
    diff = list(difflib.unified_diff((parent_source or '').splitlines(),
                                     (child_source or '').splitlines(),
                                     fromfile='parent', tofile='child', lineterm=''))
    return dict(configuration_changes=changes, text_diff='\n'.join(diff))


def _bind_parent_observation(record, parent):
    """把父子对比里的父代观测绑到实验登记的那一份上。

    登记过就逐项对齐：回执哈希和源码都要一样，不一样就是拿错了观测。
    没登记过（父代是在**验证之后**才采的）就按源码对齐 —— 上面已经确认这份报告
    绑在该实验的父代源码与父代轮次上，所以它不可能是别的东西。
    """
    refs = [row for row in record.get('observed_result') or []
            if isinstance(row, dict) and row.get('profile_id') == parent['profile_id']]
    if refs:
        ref = refs[0]
        if (ref.get('receipt_sha256') != parent['receipt_sha256']
                or ref.get('source_hash') != parent['source_hash']):
            raise ValueError('parent observation drift')
        return
    if parent['source_hash'] != record['parent_source_hash']:
        raise ValueError('parent observation drift')


def _profile_comparison(run, contract, backend, experiment_id, parent_id, child_id, child_round, *, read_only=False):
    """Resolve an explicit pair through its experiment and both sealed verifications."""
    from ..decide.profile_comparison import compare_profiles, independent_outcome
    from .hitl_tools import ToolError

    if (not isinstance(experiment_id, str) or len(experiment_id) != 32
            or any(c not in '0123456789abcdef' for c in experiment_id)
            or any(type(k) is not int or k < 1 for k in (parent_id, child_id, child_round))
            or parent_id == child_id or backend != 'ssh'):
        raise ToolError('profile_pair_invalid', 'Require SSH, experiment id, child round and two distinct profile ids')
    path = _experiments_dir(run) / (experiment_id + '.json')
    try:
        if path.is_symlink() or path.parent.is_symlink():
            raise ValueError('unowned experiment')
        record = json.loads(path.read_bytes())
        if (record['schema'] != EXPERIMENT_SCHEMA or record['id'] != experiment_id
                or record['status'] != 'verified' or record['child_verification_round'] != child_round
                or not 0 < record['parent_verification_round'] < child_round):
            raise ValueError('experiment not verified for child')
        observations, timings = [], []
        for role, pid in (('parent', parent_id), ('child', child_id)):
            number = record[role + '_verification_round']
            _, verification, _ = _verification_materials(run, contract, backend, number)
            if (verification['source_hash'] != record[role + '_source_hash']
                    or verification['round'] != number):
                raise ValueError('experiment source or round differs')
            rows, refused = _profile_evidence(run, contract, verification, pid)
            if not rows and not refused:
                rows = [r for r in _source_profiles(run, contract, backend, verification['source_hash'],
                                                    target=verification) if r['profile_id'] == pid]
            if refused or len(rows) != 1:
                raise ValueError('missing or ambiguous report')
            observations.append(rows[0])
            metrics, = [v['metrics'] for v in verification['verdicts'] if v['level'] == 'L3']
            timings.append(metrics)
        parent, child = observations
        if any(row.get('schema') == 'operator-nsys-v1' for row in observations):
            raise ValueError('NCU comparisons require two NCU profiles')
        _bind_parent_observation(record, parent)
        report = compare_profiles(parent, child, record.get('metric_prediction'))
        result = dict(schema='operator-profile-comparison-v1', experiment_id=experiment_id,
                      observations=[{k: obs[k] for k in ('profile_id', 'verification_round',
                                    'receipt_sha256', 'source_hash')} for obs in observations],
                      counters=report, l3=independent_outcome(record['l3_comparison'], *timings))
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        raise ToolError('profile_pair_refused', 'Cannot bind both reports to the verified experiment') from error
    # Keep the full comparison next to the experiment, outside the inline history.
    target = run/'profile-comparisons'/f'{experiment_id}-{parent_id}-{child_id}.json'
    body = json.dumps(result, ensure_ascii=False, sort_keys=True).encode()
    if not read_only:
        target.parent.mkdir(exist_ok=True)
    if target.parent.is_symlink() or target.is_symlink():
        raise ToolError('profile_pair_refused', 'Invalid comparison directory')
    if not read_only:
        try:
            write_once_artifact(target, body)
        except FileExistsError:
            pass  # Re-read immutable evidence below, including concurrent publication.
    if target.read_bytes() != body:
        raise ToolError('profile_pair_refused', 'Comparison drift')
    return dict(ok=True, workflow='host', run_dir=str(run), evidence=str(target),
                context=dict(phase='profile_compare', comparison=result), model_calls=0)


def resume_preview(result):
    """Keep a short trajectory on the MCP wire. Full snapshots stay available to Python."""
    if not result.get('resumed') or not isinstance(result.get('candidates'), list):
        return result
    rows = result['candidates']
    keys = ('id', 'round', 'purpose', 'source_hash', 'status', 'median_time_ms',
            'measurement_validity', 'eligible', 'promoted', 'reason', 'delta_vs_best_pct')
    recent = [{k: row.get(k) for k in keys} for row in rows[-20:]]
    return dict(result, candidates=recent, candidates_total=len(rows),
                candidates_truncated=len(rows)>len(recent))


def _context_budget(budget):
    """上下文里带的是**预算视图**，不是账本快照。

    `records` 每轮长一条（一条 ≈1.8 KB），八轮之后光它就吃掉小半个窗口；而上下文要回答的是
    「现在能不能再验、下一步做什么、交付哪份源码」，不是逐条回执 —— 回执在 `verify-N/`，
    账本在 `journal.jsonl`，两边都可查。`candidates` 同理（它是选择池，不是结论）。
    """
    if not isinstance(budget, dict):
        return budget
    view = {key: value for key, value in budget.items() if key not in ('records', 'candidates')}
    view['records_count'] = len(budget.get('records') or [])
    view['records_evidence'] = str(Path(budget.get('run_dir') or '') / 'journal.jsonl')
    view['unfinished_records'] = [dict(id=row.get('id'), purpose=row.get('purpose'),
                                       source_hash=row.get('source_hash'))
                                  for row in budget.get('records') or []
                                  if row.get('status') == 'reserved']
    return view


def _experiment_history(run):
    """这条流做过的实验，按时间序（最多 32 条）。

    读的是 `experiments/`，不是 `contexts/`：上下文是**一次调用**的材料，实验是**一件事**。
    混在一起的话，同一件事会因为被两次 context 引用而出现两遍。
    """
    directory = _experiments_dir(run)
    if not directory.is_dir():
        return []
    records = []
    for path in sorted(directory.glob('*.json')):
        try:
            if path.is_symlink() or path.stat().st_size > 4 * 1024 * 1024:
                continue
            payload = json.loads(path.read_text(encoding='utf-8'))
        except (OSError, ValueError, UnicodeError):
            continue
        if isinstance(payload, dict) and payload.get('schema') == EXPERIMENT_SCHEMA:
            records.append(payload)
    records.sort(key=lambda row: (row.get('created_at') or 0, row.get('id') or ''))
    return records[-32:]


def context(run_dir, *, phase='generate', backend='ssh', verification_round=None,
            hypothesis=None, expected_metric_change=None, change_description=None,
            profile_id=None, offset=None, limit=None, parent_profile_id=None,
            experiment_id=None, metric_prediction=None):
    from .hitl_tools import ToolError
    from ..generate.host_context import build_host_context, ContextSizeError
    from ..execute.host_task_budget import HostTaskBudget, host_task_enabled
    run, task, contract = prepared_task(run_dir)
    if phase == 'profile_compare':
        if any(v is not None for v in (offset, limit, hypothesis, expected_metric_change,
                                       change_description, metric_prediction)):
            raise ToolError('profile_pair_invalid', 'Comparison uses the prediction registered before verification')
        return _profile_comparison(run, contract, backend, experiment_id, parent_profile_id,
                                   profile_id, verification_round)
    if experiment_id is not None or parent_profile_id is not None:
        raise ToolError('profile_pair_invalid', 'Comparison ids require profile_compare')
    if metric_prediction is not None:
        from ..decide.profile_comparison import RANGE_FIELDS, LAUNCH_FIELDS
        if (phase != 'optimize' or not hypothesis or not isinstance(metric_prediction, dict)
                or set(metric_prediction) != {'metric', 'direction'}
                or metric_prediction['metric'] not in RANGE_FIELDS + LAUNCH_FIELDS
                or metric_prediction['direction'] not in ('increase', 'decrease')):
            metrics = list(RANGE_FIELDS + LAUNCH_FIELDS)
            raise ToolError('metric_prediction_invalid',
                            'Use phase=optimize with a hypothesis. Supply only direction '
                            '(increase/decrease) and one NCU metric from ' + ', '.join(metrics),
                            extra=dict(supported_metrics=metrics))
    if phase == 'profile_detail':
        if (type(verification_round) is not int or verification_round < 1
                or any(v is not None for v in (hypothesis, expected_metric_change, change_description))):
            raise ToolError('profile_page_invalid', 'Read-only profile detail requires a verification round')
        _, verification, _ = _verification_materials(run, contract, backend, verification_round)
        return _profile_detail(run, contract, verification, profile_id,
                               0 if offset is None else offset, 4 if limit is None else limit)
    if any(v is not None for v in (profile_id, offset, limit)):
        raise ToolError('profile_page_invalid', 'Paging only applies to profile_detail')
    if phase != 'optimize' and (hypothesis is not None or expected_metric_change is not None):
        raise ToolError('unexpected_experiment', 'experiment hypotheses are only valid for optimize context')
    if phase == 'optimize':
        if (hypothesis is None) != (expected_metric_change is None):
            raise ToolError('experiment_incomplete', 'provide both hypothesis and expected_metric_change')
        for name, value in (('hypothesis', hypothesis), ('expected_metric_change', expected_metric_change),
                            ('change_description', change_description)):
            if value is not None and (not isinstance(value, str) or not value.strip() or len(value) > 1000):
                raise ToolError('experiment_invalid', name+' must be non-empty text up to 1000 characters')
    elif change_description is not None:
        raise ToolError('unexpected_experiment',
                        'change_description is only valid for optimize context')
    source = verification = None
    if phase in ('repair', 'optimize'):
        if type(verification_round) is not int or verification_round < 1:
            raise ToolError('verification_required', 'Select a completed verification_round.')
        source, verification, _ = _verification_materials(run, contract, backend, verification_round)
    elif verification_round is not None:
        raise ToolError('unexpected_verification', 'generate does not take verification_round.')
    previous = None
    if phase == 'repair' and verification_round > 1 and (verification.get('route') or {}).get('kind') == 'numeric':
        try:
            _, previous, _ = _verification_materials(run, contract, backend, verification_round - 1)
        except ToolError:
            # A missing or unsealed predecessor cannot support a comparison.
            # The selected round is still independently usable.
            pass
    ledger = HostTaskBudget(run, contract.hash) if host_task_enabled(run) else None
    initial = ledger.snapshot() if ledger and phase == 'optimize' else {}
    compact = (initial.get('search') or {}).get('version') == 3

    def size_refusal(code, detail):
        if compact and backend == 'ssh':
            final = ledger.context_exhausted(verification_round, code_hash(source), initial['reserved'])
            if final:
                return ToolError(code, detail + '. Independently verify the recommended source with '
                    'verification_purpose=final. Omit code, code_file and experiment_id.',
                    extra=dict(next_action='final_verify', verification_reserved=False,
                               host_task=_optimization_budget(_context_budget(final))))
        return ToolError(code, detail)

    def assemble(mode):
        # 近失资产的默认范围是**同任务**, 而「同任务」只能靠 **run.json 里那个稳定
        # 任务 ID** 判 (`task.task_id` 是每次重建 TaskSchema 时现生成的 uuid, 拿它
        # 去比, 同任务的记录一条都认不出来)。读不到 ⇒ 读侧 fail-closed, 一条都不给。
        from ..core.run_contract import stable_task_id
        allow_trials = False
        if initial and contract.kernel_type == 'attention':
            allow_trials = (initial['limits'].get('attention_experiments') is True
                            and initial['can_reserve_exploration'] and not initial['unfinished']
                            and not initial['final_recommended'])
        try:
            return build_host_context(task, contract, backend=backend, phase=phase,
                                      attention_experiments=allow_trials, optimization_materials=mode,
                                      source=source, verification=verification, previous_verification=previous,
                                      task_id=stable_task_id(run), observed_hardware=observed_hardware(run))
        except ContextSizeError as error:
            raise size_refusal('context_refused', str(error)) from error
        except ValueError as error:
            raise ToolError('context_refused', str(error)) from error

    materials = assemble('compact' if compact else 'default')
    if phase == 'repair' and host_task_enabled(run):
        from .repro_tools import repro_materials

        repro = repro_materials(task, contract, verification, backend)
        if repro is not None:
            materials['repro'] = repro
    if phase == 'optimize':
        receipts, refused = _profile_evidence(run, contract, verification)
        profiles = [profile_summary(row, verification) for row in receipts]
        if materials['optimization'].get('status') in ('hold_for_measurement', 'stop_at_ceiling'):
            for summary in profiles:
                if 'hardware' in summary:
                    summary['hardware']['experiments'] = []
        refs = [{key: row[key] for key in ('profile_id', 'source_hash', 'receipt_sha256', 'kind')
                 if key in row} for row in profiles]
        materials['optimization'].update(
            refused_profiles=refused,
            detail_hint='operator_context phase=profile_detail, same verification_round, profile_id, offset, limit')

        record_id = uuid.uuid4().hex
        materials['optimization']['profile_evidence'] = profiles
        materials['optimization']['experiment_history'] = _experiment_history(run)
        materials['optimization']['experiment'] = dict(
            schema=EXPERIMENT_SCHEMA, id=record_id, created_at=time.time(),
            source_hash=code_hash(source), verification_round=verification_round,
            # 父代按**精确轮次**记：同一份源码可以被验多次（探索/终评/追认），只记
            # source_hash 会让「这次实验相对谁」在事后变得不可解析。
            parent_source_hash=code_hash(source),
            parent_verification_round=verification_round,
            bottleneck_hypothesis=hypothesis, expected_metric_change=expected_metric_change,
            change_description=change_description, metric_prediction=metric_prediction, observed_result=refs,
            status='observed' if profiles else 'planned',
            next_action='host_review_then_independent_l3')
        materials['optimization']['experiment_protocol'] = dict(
            required_fields=['source_hash', 'bottleneck_hypothesis', 'expected_metric_change',
                             'observed_result', 'next_action'],
            rule='Use the bound NCU facts as observations, not verdicts; state a falsifiable '
                 'next hypothesis and confirm it with independent L3.')
    else:
        record_id = uuid.uuid4().hex
    directory = run/'contexts'
    directory.mkdir(exist_ok=True)
    evidence = directory/(record_id+'.json')
    budget = ledger.snapshot() if ledger else None
    payload = dict(ok=True, workflow='host', run_dir=str(run), contract_hash=contract.hash,
                   context=materials, evidence=str(evidence), host_task=_context_budget(budget),
                   model_calls=0, context_owner='host')
    # 上界检查放在**落盘之前**：一份大到被截断的上下文比没有更坏 —— 模型照着半截材料
    # 做决定，而没人看得见它缺了什么。拒绝也不许留下痕迹（否则下一次 context 会把这条
    # 从没被看过的「计划」读进历史，等于凭空造了一次实验）。
    if phase == 'optimize':
        if budget:
            from ..generate.optimize_diagnoser import optimization_decision
            from ..execute.profile_budget import ProfileBudget
            opt = materials['optimization']
            search = budget.get('search')
            if search:
                if (verification_round != search['best']
                        or code_hash(source) != search.get('parent_source_hash')):
                    raise ToolError('search_parent', 'Use the current best verification_round for optimize.')
                opt['experiment'].update(search_task_id=budget['task_id'],
                                         after_reservation=budget['reserved'])
                opt['experiment_protocol'].update(
                    required_fields=['hypothesis', 'expected_metric_change', 'change_description'],
                    rule='Register one falsifiable change against the best. Pass this experiment id to explore.')
            link, reviews = _counter_plan(run, contract, backend, opt['experiment_history'])
            parent_on_disk = any(row.get('kind', 'ncu') == 'ncu' for row in profiles)
            if not link and not parent_on_disk:
                parent_on_disk = bool(_profile_refs_by_source(
                    run, contract, backend, verification['source_hash'], target=verification))
            quota = ProfileBudget(run).snapshot()
            if os.environ.get('OPERATOR_AGENT_EXPERIMENT_NO_PROFILE') == '1':
                quota.update(remaining=0, nsys_remaining=0)
            opt['decision'] = optimization_decision(opt, budget, quota, profiles, link,
                                                     parent_on_disk=parent_on_disk)
            if opt['decision']['action'] == 'design_experiment':
                from ..generate.optimize_diagnoser import counter_revision
                revision = counter_revision(reviews, verification['source_hash'])
                if revision:
                    opt['decision']['revision'] = revision
        _fit_optimization(payload)
        if compact and reply_size(payload) > CONTEXT_REPLY_LIMIT:
            # The UTF-8 base may fit even though the final MCP reply does not.
            # Rebuild optional guidance only. Keep the same plan, parent and full disk evidence.
            reduced = assemble('minimal')
            reduced['optimization'] = materials['optimization']
            materials = reduced
            payload['context'] = dict(materials, optimization=payload['context']['optimization'])
    if reply_size(payload) > CONTEXT_REPLY_LIMIT:
        if compact and _required_reply_too_large(payload):
            raise size_refusal('context_too_large', 'Required optimization reply exceeds the inline limit')
        raise ToolError('context_too_large',
                        f'context exceeds {CONTEXT_REPLY_LIMIT} characters; '
                        'narrow the phase or the verification round'
                        '（本轮没有落盘，也没有留下实验记录）')
    write_once_artifact(evidence, json.dumps(materials, ensure_ascii=False, sort_keys=True).encode())
    if phase == 'optimize':
        _write_experiment_event(run, record_id, code_hash(source),
                                materials['optimization']['experiment'])
    return payload


def legacy_task_view(run_dir):
    """旧版本任务的**只读**恢复：把已经发生过的事实读出来，不重建任何东西。

    为什么不能重建：v0.9 的 `build_task` 要求显式 `operator` / `precision`（判据层
    不再从自然语言推关键词），而旧任务的 `declaration.json` 里没有这两个字段。用新
    规则去解释旧声明，得到的不是「这个任务」，而是「按今天的规则它应该是什么」——
    那会把一个已有冻结契约、已花预算、已交付源码的任务判成非法。

    所以这里只读，且只读三样东西：**它当初评的是什么（契约）**、**花了多少（两本账）**、
    **交付了哪份源码**。三者各自按自己的身份对齐，不能要求它们一致：

      * 契约按 `contract_hash` 对齐；
      * 两本预算账按**预算自己的** `task_id` 对齐 —— 它与 `run.json.task_id` 是两个
        不同的 ID（A4 实测：`56362c1f` vs `1ed2cb08e5c74b6cbe3ced1550e56b0f`）。
        要求三个 ID 全相等会把这份真实产物误判成损坏。
    """
    from ..core.contract import load_dict
    from ..core.run_contract import digest
    run = Path(run_dir).resolve()
    try:
        recorded_run = json.loads((run/'run.json').read_text(encoding='utf-8'))
        recorded_contract = json.loads((run/'contract.json').read_text(encoding='utf-8'))
    except (OSError, ValueError) as error:
        raise ValueError(f'not a readable run directory: {error}') from error

    # 契约：用既有读取器重算，并与运行记录比对。重算不出来就说重算不出来。
    recomputed = None
    try:
        recomputed = load_dict(recorded_contract['contract']).hash
    except (KeyError, TypeError, ValueError):
        recomputed = None
    claimed = recorded_run.get('contract_hash')
    # 旧任务的账本在**它当年那个状态文件**里（账本之前没有 journal）。这是一次只读的
    # 历史回读，不是第二个权威：新任务的记录不在这里。
    ledger = json.loads((run/'host-task.json').read_text(encoding='utf-8')) if (run/'host-task.json').is_file() else {}
    records = ledger.get('records') or []
    purposes = [row.get('purpose') for row in records]
    exploration = purposes.count('explore')
    final = purposes.count('final')
    model = (json.loads((run/'host-model-budget.json').read_text(encoding='utf-8'))
             if (run/'host-model-budget.json').is_file() else {})
    selection = (json.loads((run/'final-selection.json').read_text(encoding='utf-8'))
                 if (run/'final-selection.json').is_file() else {})
    return {
        'ok': True,
        'read_only': True,
        'run_dir': str(run),
        'why_read_only': ('这个任务是在要求显式声明的版本之前冻结的（声明里没有 operator / '
                          'precision）。本层不按新规则重新解释旧声明，只读出已发生的事实。'),
        'tool_version_recorded': recorded_run.get('tool_version'),
        'contract': {
            'recorded_hash': claimed,
            'recomputed_hash': recomputed,
            'matches_run_record': bool(claimed) and recomputed == claimed,
        },
        'verification_budget': {
            'ledger_task_id': ledger.get('task_id'),
            'exploration_completed': exploration,
            'final_completed': final,
            'records': len(records),
        },
        'model_ledger': {
            'calls': len(model.get('calls') or model.get('records') or []),
            'failed': len([row for row in (model.get('calls') or model.get('records') or [])
                           if isinstance(row, dict)
                           and str(row.get('status') or row.get('outcome') or '').lower()
                           in ('failed', 'error')]),
        },
        'delivery': {
            'source_hash': selection.get('actual_source'),
            'recommended_round': selection.get('recommended_round'),
            'override': selection.get('override'),
            'policy': selection.get('policy'),
        },
        'next': ('这是只读视图：可以查回「当初评了什么、花了多少、交付了哪份源码」。'
                 '要继续推进这个任务，请用产生它的那个版本的 operator-agent；'
                 '不要修改原 declaration.json —— 它是这份冻结契约的记录，改了就没有对照物了。'),
    }


def _seed_attempt_is_infra_hold(record):
    """True when a seed attempt ended in an infra hold, not a numeric L2 failure.

    The remote reference-identity handshake can end with a transport outcome of
    ``unknown`` (cold environment, SSH hiccup). The host task still records
    ``full_l2_passed=False``; retrying the seed once within the same budget is
    safe, and must not be reported as ``seed_not_correct_for_contract``.
    """
    evidence = record.get('evidence')
    if not evidence:
        return False
    try:
        payload = json.loads(Path(evidence).read_text(encoding='utf-8'))
    except (OSError, ValueError, TypeError):
        return False
    if not isinstance(payload, dict):
        return False
    route = payload.get('route')
    if isinstance(route, dict) and route.get('route') == 'hold' and (
            route.get('kind') == 'infra' or route.get('counts_as_iteration') is False):
        return True
    for verdict in payload.get('verdicts') or ():
        metrics = verdict.get('metrics') if isinstance(verdict, dict) else None
        if not isinstance(metrics, dict):
            continue
        if (metrics.get('reference_identity_unknown') is True
                or metrics.get('transport_outcome') == 'outcome_unknown'):
            return True
    return False


def _latest_framework_decision(run):
    """最近一次框架验收决定（账本读不到则 None，不阻断 resume）。"""
    from ..core import task_journal
    try:
        return task_journal.latest_framework_decision(run)
    except task_journal.JournalError:
        return None


def _final_binding(budget, contract_hash):
    """预算快照里那份**完成的终评**的身份（轮次 / 源码 / 契约）；没有就 None。"""
    from ..execute.host_task_budget import _verification_round
    for record in budget.get('records') or []:
        if record.get('purpose') == 'final' and record.get('status') == 'completed':
            number = _verification_round(record)
            source_hash = record.get('source_hash')
            if type(number) is not int or not isinstance(source_hash, str):
                return None
            return dict(verification_round=number, source_hash=source_hash,
                        contract_hash=contract_hash)
    return None


def framework_readback(run, contract_hash, budget):
    """`status` 与 `resume` 共用的框架那一格：绑定到终评的决定 + 完整回执的摘要。

    2026-12-08：读回必须**按终评身份认**。实测复现过 —— 第 1 轮探索先得到
    `keep_reference`，第 2 轮用同一份源码做独立终评，任务随即封账，而读回的框架决定
    来自第 1 轮（`latest_framework_decision` 不认身份）。有完成的终评时只返回绑在
    （轮次 / 源码 / 契约）三格上的那条；没有终评的任务退回最近一条，结论仍读得到，
    但它不会被当成封账依据。
    """
    from ..core import task_journal
    from .framework_accept import receipt_summary
    binding = _final_binding(budget, contract_hash)
    if binding is not None:
        try:
            decision = task_journal.bound_framework_decision(run, **binding)
        except task_journal.JournalError:
            decision = None
    else:
        decision = _latest_framework_decision(run)
    # 回执按**同一条绑定**取：封账之后再验收一次，最后那份回执不属于已封账的决定。
    # 三格之外还要带上账本决定的 `job_id` —— 同一终评轮上重测过（三格全同）时，
    # 只有它能把「已入账那条」和「后来那条」分开（见 `receipt_for`）。
    readback = dict(binding or {})
    job_id = (decision or {}).get('job_id')
    if isinstance(job_id, str) and job_id:
        readback['job_id'] = job_id
    try:
        receipt = receipt_summary(run, binding=readback or None)
    except Exception:                                    # noqa: BLE001 — 读不回回执不阻断读回
        receipt = None
    return decision, receipt


def _framework_step(run):
    """恢复时那一步：与终评回包**同一份**可执行参数（缺什么列在 `missing`）。"""
    try:
        from .framework_accept import plan
        return plan(run)
    except Exception:                                    # noqa: BLE001 — 不阻断 resume
        return None


def resume(run_dir, *, backend='ssh', verification_round=None):
    """Read the existing task without resetting policy, time or reservations.

    Conversation/user instructions remain host-owned. This tool only returns
    frozen domain facts and source-bound observations for the host to combine
    with its current conversation. It never reaps an unknown owner or opens a
    new task, and model-session attachment is left to the DSH adapter.
    """
    from .hitl_tools import ToolError
    from ..execute.host_task_budget import (HostTaskBudget, _verification_round,
                                            host_task_enabled)
    if Path(run_dir).is_symlink():
        raise ToolError('host_task_required', 'Resume an ordinary prepared host task directory.')
    try:
        run, task, contract = prepared_task(run_dir)
    except ToolError as error:
        # 旧版本的声明没有 `operator` / `precision`。用它本来就没有的字段去重建，
        # 得到的是「按今天的规则它应该是什么」，不是它。改走只读视图。
        if error.code in ('explicit_declaration_required', 'unknown_parameter'):
            return legacy_task_view(run_dir)
        raise
    if not host_task_enabled(run):
        raise ToolError('host_task_required', 'Resume requires the existing bounded host task.')
    budget = HostTaskBudget(run, contract.hash).snapshot(readonly=True)
    selected = None
    completed = []
    incomplete = []
    for directory in run.glob('verify-*'):
        if not directory.is_dir() or not directory.name[7:].isdigit():
            continue
        number = int(directory.name[7:])
        (completed if (directory/'complete.json').exists() else incomplete).append(number)
    completed.sort()
    best = budget.get('best_candidate')
    final_record = next((record for record in budget['records']
                         if record.get('purpose') == 'final'
                         and record.get('status') == 'completed'), None)
    if verification_round is not None:
        if type(verification_round) is not int or verification_round not in completed:
            raise ToolError('verification_required', 'Resume needs a completed verification_round.')
        selected = verification_round
    elif final_record is not None and type(_verification_round(final_record)) is int:
        selected = _verification_round(final_record)
    elif best is not None and type(best.get('round')) is int:
        selected = best['round']
    elif budget['can_reserve_final'] and not budget['can_reserve_exploration']:
        recommended = budget.get('best_candidate') or budget['last_correct_candidate']
        evidence = Path(recommended['evidence'])
        if evidence.parent.parent == run and evidence.parent.name.startswith('verify-'):
            selected = int(evidence.parent.name[7:])
    if selected is None and completed:
        selected = completed[-1]

    source = verification = directory = None
    if selected is not None:
        source, verification, directory = _verification_materials(run, contract, backend, selected)
    candidate = (dict(source=str(directory/'candidate.py'), source_hash=code_hash(source),
        evidence=str(directory/'result.json'), report=str(directory/'report.md'), round=selected)
        if source is not None else None)
    accepted = [record for record in budget['records']
        if record['status']=='completed' and record.get('full_l2_passed') is True
        and record.get('finished_after_deadline') is False
        and record.get('accepted_by_supervisor') is not False]
    accepted_source = source is not None and any(record['source_hash']==code_hash(source) for record in accepted)
    model_calls = budget['model_budget'].get('calls')
    model_unfinished = model_calls.get('unfinished') if isinstance(model_calls,dict) else None
    seed = budget.get('seed')
    baseline = budget.get('baseline')
    baseline_attempts = [r for r in budget['records'] if r.get('role') == 'baseline']
    stop_reason = None
    next_context = None
    if budget['terminal']:
        next_action = 'report_final' if budget['phase']=='final_complete' else 'report_stopped'
        stop_reason = budget.get('stop_reason')
    elif budget.get('terminal_deferred') == 'framework_accept_pending':
        # 终评做完了，但契约声明的那次框架验收还没入账 —— 下一步是**去做它**，
        # 不是「报告停止」。以前这里会落到下面的 `report_stopped`，把「还差最后一步」
        # 说成了「结束了」，宿主据此收尾，那条链就永远不闭合。
        # 2026-12-08：这一步的参数与终评回包是**同一份**（`plan`），带齐冻结的输入清单、
        # 适配器、测量参数与执行目标；`missing` 里是宿主必须补的那几格。
        next_action = 'run_framework_accept'
        next_context = _framework_step(run) or dict(
            run_dir=str(run), backend=backend, phase='final_complete',
            verification_round=selected)
    elif budget['unfinished']:
        next_action = 'inspect_in_flight'
    elif model_unfinished:
        next_action = 'inspect_model_in_flight'
    elif budget.get('search'):
        search = budget['search']
        action = search['action']
        if action == 'verify_seed':
            next_action = 'verify_seed'
            next_context = dict(run_dir=str(run), backend=backend, phase='verify_seed',
                                seed_source=seed['source'])
        elif action == 'retest':
            next_action = 'verify_candidate'
            next_context = dict(run_dir=str(run), backend=backend, verification_purpose='explore',
                                stop_after='L3', code_file=search['retest_source'])
        elif action == 'finalize':
            next_action = 'final_verify'
        elif action == 'repair':
            next_action = 'repair'
            next_context = dict(run_dir=str(run), backend=backend, phase='repair',
                                verification_round=search['latest_round'])
        elif action == 'check_arguments':
            next_action = 'check_arguments'
        else:
            next_action = 'optimize'
            next_context = dict(run_dir=str(run), backend=backend, phase='optimize',
                                verification_round=search['best'])
    elif seed is not None and baseline is None:
        last_attempt = baseline_attempts[-1] if baseline_attempts else None
        infra_holds = sum(
            1 for record in baseline_attempts
            if record.get('status') == 'completed'
            and record.get('full_l2_passed') is not True
            and _seed_attempt_is_infra_hold(record))
        if last_attempt is None:
            next_action = 'verify_seed'
        elif (last_attempt.get('status') == 'completed'
              and last_attempt.get('full_l2_passed') is not True
              and _seed_attempt_is_infra_hold(last_attempt)
              and infra_holds <= 1
              and budget.get('can_reserve_exploration')
              and budget.get('remaining_verifications', 0) > 0
              and not budget.get('expired')):
            next_action = 'verify_seed'
        elif last_attempt.get('status') == 'completed' and last_attempt.get('full_l2_passed') is not True:
            next_action = 'report_stopped'
            stop_reason = 'seed_not_correct_for_contract'
        elif last_attempt.get('status') == 'completed':
            if budget['can_reserve_exploration']:
                next_action = 'verify_seed'
            else:
                next_action = 'report_stopped'
                stop_reason = 'baseline_unavailable'
        else:
            next_action = 'verify_seed'
        if next_action == 'verify_seed':
            next_context = dict(run_dir=str(run), backend=backend, phase='verify_seed',
                                seed_source=(seed.get('source') or ''))
    elif (budget.get('candidate_progress') or {}).get('remaining'):
        progress = budget['candidate_progress']
        next_action = 'verify_candidate'
        next_context = dict(run_dir=str(run), backend=backend, verification_purpose='explore',
                            code_file=progress['next_candidate']['code_file'], stop_after=progress['level'])
    elif seed is not None and baseline is not None and budget['can_reserve_exploration']:
        next_action = 'optimize'
    elif accepted_source and budget['can_reserve_final']:
        next_action = 'final_verify'
    elif not budget['can_reserve_exploration']:
        next_action = 'select_accepted_candidate' if budget['can_reserve_final'] else 'report_stopped'
        stop_reason = stop_reason or budget.get('stop_reason')
    else:
        next_action = ('verify_candidate' if verification is not None and verification.get('levels',{}).get('L2') is True
                       else 'repair' if verification is not None else 'generate')
    if next_context is None and next_action in ('generate','repair','optimize'):
        next_context = dict(run_dir=str(run),backend=backend,
                            phase=('optimize' if next_action=='optimize' else 'repair' if next_action=='repair' else 'generate'))
        if next_action in ('repair','optimize'):
            next_context['verification_round']=selected
    compact_budget = _context_budget(budget)
    unfinished = [dict(id=record['id'],owner_invocation_id=record.get('owner_invocation_id'),
                       source_hash=record['source_hash'],purpose=record['purpose'])
                  for record in budget['records'] if record['status']=='reserved']
    framework_decision, framework_receipt = framework_readback(run, contract.hash, budget)
    return dict(ok=True, workflow='host', resumed=True, run_dir=str(run),
        task_id=budget['task_id'], contract_hash=contract.hash, phase=budget['phase'],
        stop_reason=stop_reason or budget['stop_reason'], host_task=compact_budget,
        latest_completed_verification=completed[-1] if completed else None,
        selected_verification=selected, incomplete_verifications=sorted(incomplete),
        candidate=candidate, last_correct_candidate=budget['last_correct_candidate'],
        seed=seed, baseline=baseline, best_candidate=budget.get('best_candidate'),
        final_selection=budget.get('final_selection'),
        framework_decision=framework_decision, framework_receipt=framework_receipt,
        candidates=budget.get('candidates'), noise_band=budget.get('noise_band'),
        selection=budget.get('selection'), formal_delivery=budget.get('formal_delivery'),
        next_context=next_context, next_action=next_action, model_calls=0, context_owner='host',
        unfinished_model_calls=model_unfinished,
        unfinished_owners=unfinished[:16],unfinished_owners_truncated=len(unfinished)>16,
        resume_scope='Read existing task only; bind the DSH model session separately. '
                     'Preserve frozen contract, limits, deadline and all reservations.',
        user_instruction_owner='host_conversation_not_frozen_task_mutation')
