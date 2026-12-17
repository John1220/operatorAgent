"""Owned workers for interruptible foreground tools; stdout stays protocol-only.

The CLI/MCP parent supervises a *trusted* dispatcher, not candidate execution.
Candidate guards and judgement rules remain in the existing tool implementations.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import signal
import sys
import time
from ..execute.task_clock import monotonic
import uuid

from ..execute import worker_supervision as exec_guard
from ..execute.fake_backend.config import tool_context
from ..execute.task_cancellation import (cancellation, launch_identity, partial_artifacts,
                                publish_json, read_json, request_cancel, stop_event)

#: 长工具各自的 Job 类型。词表在 `core.task_journal`，这里只做名字映射。
TRAINING_REPRO_TOOL = 'operator_training_repro_export'
TRAINING_REPRO_SELECT_TOOL = 'operator_training_repro_select'
TRAINING_REPRO_VERIFY_TOOL = 'operator_training_repro_verify'
REPRO_OPERATIONS = {'operator_repro_observe': 'repro_observe',
                    'operator_repro_export': 'repro_export',
                    TRAINING_REPRO_TOOL: 'training_repro',
                    TRAINING_REPRO_SELECT_TOOL: 'training_repro_select',
                    TRAINING_REPRO_VERIFY_TOOL: 'training_repro_verify'}
JOB_OPERATION = {'operator_verify': 'verify', 'operator_profile': 'profile',
                 **REPRO_OPERATIONS}
LONG_TOOLS = frozenset(JOB_OPERATION)
# Expire a lease left by a dead supervisor after the worker teardown window.
REPRO_LEASE_CLEANUP_S = 20
REPRO_SSH_GRACE_S = 3
_HOST_CONTEXT = None
_PROFILE_CONTEXT = None
_REPRO_CONTEXT = None


def host_context(run):
    """Supervisor-owned binding, never accepted as a public tool argument."""
    if _HOST_CONTEXT and Path(run).resolve() == Path(_HOST_CONTEXT['run_dir']):
        return dict(_HOST_CONTEXT)
    return None


def profile_context(run):
    """Supervisor-owned profile identity/deadline; never accepted as a public argument."""
    if _PROFILE_CONTEXT and Path(run).resolve() == Path(_PROFILE_CONTEXT['run_dir']):
        return dict(_PROFILE_CONTEXT)
    return None


def repro_context(run):
    """Supervisor-owned repro job identity and monotonic deadline."""
    if _REPRO_CONTEXT and Path(run).resolve() == Path(_REPRO_CONTEXT['run_dir']):
        return dict(_REPRO_CONTEXT)
    return None


def _check_repro_timeout(timeout):
    from .hitl_tools import ToolError

    if type(timeout) not in (int, float) or not 1 <= timeout <= 300 or not math.isfinite(timeout):
        raise ToolError('invalid_repro_arguments', 'Repro timeout must be between 1 and 300 seconds.')


def _repro_deadline(run, timeout, started):
    from .hitl_tools import ToolError
    from .host_workflow import prepared_task
    from ..core import task_journal
    from ..execute.host_task_budget import HostTaskBudget, HostTaskBudgetError, host_task_enabled

    if not host_task_enabled(run):
        raise ToolError('host_task_required', 'Repro requires an existing bounded host task.')
    _check_repro_timeout(timeout)
    _, _, contract = prepared_task(run)
    try:
        snapshot = HostTaskBudget(run, contract.hash).snapshot(readonly=True)
        journal = task_journal.fold(task_journal.read_events(run))
    except (HostTaskBudgetError, task_journal.JournalError) as error:
        raise ToolError(error.code, error.detail) from error
    if snapshot['expired']:
        raise ToolError('host_task_deadline', 'Host task deadline expired.')
    if snapshot['development_closed'] or not task_journal.is_open(journal):
        raise ToolError('repro_task_closed', 'Repro requires a host task still open for development.')
    if snapshot['unfinished']:
        raise ToolError('repro_task_busy', 'Settle the in-flight verification before observing or exporting.')
    remaining = snapshot['remaining_s']
    return started + min(timeout, remaining), timeout < remaining


def _error(error, detail, **fields):
    from ..app.mcp_server import _text_result
    return _text_result(dict(ok=False, error=error, detail=detail, **fields), is_error=True)


def _start_call_worker(directory):
    return exec_guard.start_task_worker([sys.executable, '-m', 'operator_agent.app.tool_calls',
        str(directory)], cwd=str(Path(__file__).resolve().parents[2]),
        log_path=directory/'execution.log')


class _JobJournal:
    """这一次 invocation 的 Job 事件：queued → started → finished。

    两条边界是刻意的：

    * **账本不存在就不写**。缺账本时补一条 `task_prepared`，等于替一个没有契约记录的
      目录伪造「已准备」——那是这套东西里最贵的一种谎。旧目录照旧跑，只是没有账。
    * **账本拒绝时不抛给调用方**。任务封账、账本损坏时，调用仍然执行（拒绝执行是另一件
      事，得有另一个决定），但拒绝的理由如实挂在 `status['journal']` 与响应体上，
      不静默变成空操作。
    """

    def __init__(self, run, invocation, operation, status):
        from ..core import task_journal
        self.run = Path(run)
        self.invocation = invocation
        self.operation = operation
        self.status = status
        self.mode = 'journal'
        self.error = None
        try:
            events = task_journal.read_events(self.run)
        except task_journal.JournalError as exc:
            self.mode, self.error = 'refused', f'{exc.code}: {exc.detail}'
            self._publish()
            return
        if not events:
            self.mode = 'absent'
            self._publish()
            return
        try:
            if task_journal.fold(events)['task']['phase'] == 'prepared':
                # 第一个 Job 的发起方把任务从「已准备」推到「进行中」。
                task_journal.append(self.run, 'task_activated')
        except task_journal.JournalError as exc:
            self.mode, self.error = 'refused', f'{exc.code}: {exc.detail}'
        self._publish()

    def _publish(self):
        self.status['journal'] = dict(mode=self.mode, **({'error': self.error} if self.error else {}))

    def _append(self, kind, **fields):
        from ..core import task_journal
        if self.mode != 'journal':
            return
        try:
            task_journal.append(self.run, kind, job_id=self.invocation,
                                invocation=self.invocation,
                                operation=self.operation, **fields)
        except task_journal.JournalError as exc:
            # 一条写不进去，后面的也不必再试 —— 账本在这里已经不可用。
            self.mode, self.error = 'refused', f'{exc.code}: {exc.detail}'
            self._publish()

    def queued(self):
        self._append('job_queued', tool=self.status['tool'], stage='starting',
                     pid=self.status['pid'], pid_identity=self.status['pid_identity'],
                     started_at=self.status['started_at'])

    def started(self):
        """派发开始。**在起 worker 之前**写：起不来也是一次「开始了、没成」，
        而不是一条从来没有下文的排队记录 —— 后者会让读者永远等一个不会结束的 Job。"""
        self._append('job_started')

    def finished(self, receipt, *, cleanup=None, stopped_reason='', finished_at=None,
                 candidate=None):
        """终态事件。**在 cleanup 之后**写：这条事件的意思是「这次调用结束了」，
        所以它落地时 worker 必须已经收完 —— 读者按它判断能不能再发下一次。"""
        fields = dict(outcome=receipt['outcome'], result=receipt['result'],
                      stopped_reason=stopped_reason or '',
                      finished_at=finished_at or time.time())
        if receipt.get('result_reason'):
            fields['result_reason'] = receipt['result_reason']
        if isinstance(cleanup, dict):
            fields['cleanup'] = dict(cleanup)
        if self.status.get('worker_pid'):
            fields['worker_pid'] = self.status['worker_pid']
        if isinstance(candidate, dict):
            # 「候选已提交」是**这一条 Job** 的事实：有一份修复版过了可见的回归包。
            # 它不是任务终态 —— 任务封不封，由独立终评说了算。
            fields['candidate'] = dict(candidate)
        self._append('job_finished', **fields)

    def close_task(self, outcome, reason, finished_at):
        self._append('task_closed', outcome=outcome, reason=reason, finished_at=finished_at)


def _repro_placement(arguments):
    """Only narrow the lease when the worker will receive the same full CUDA UUID."""
    from ..execute.gpu_lease import UNPINNED, full_uuid
    from .hitl_tools import ToolError

    requested = arguments.get('gpu')
    required = os.environ.get('OPERATOR_AGENT_REQUIRED_GPU_UUID', '').strip()
    if required:
        gpu = full_uuid(required)
        if not gpu or (requested and requested != os.environ.get('OPERATOR_AGENT_REQUIRED_GPU')
                       and full_uuid(requested) != gpu):
            raise ToolError('repro_gpu_mismatch', 'Use the pinned verification GPU. Omit gpu.')
    else:
        gpu = full_uuid(requested)
    if not gpu:
        return arguments, UNPINNED
    return dict(arguments, gpu=gpu), gpu


class ToolCall:
    """One parent-owned Popen, immutable identity, cancel marker and final receipt."""
    def __init__(self, name, arguments):
        from ..app.hitl_tools import ToolError
        from ..app.mcp_server import _check_repro_arguments, _check_verify_arguments, _guard_host_tool
        _guard_host_tool(name)
        if name not in LONG_TOOLS:
            raise ToolError('unknown_tool', str(name))
        if name in REPRO_OPERATIONS:
            _check_repro_arguments(name, arguments)
        if (not isinstance(arguments, dict)
                or not isinstance(arguments.get('run_dir'), (str, Path))
                or not arguments['run_dir']):
            raise ToolError('run_dir_required', f'{name} requires run_dir')
        if name == 'operator_verify':
            arguments = dict(arguments, run_dir=str(arguments['run_dir']))
            if isinstance(arguments.get('code_file'), Path):
                arguments['code_file'] = str(arguments['code_file'])
            _check_verify_arguments(arguments)
            arguments.pop('wait', None)
        self.run = Path(arguments['run_dir']).resolve()
        self.context = tool_context(arguments.get('backend'), model_mode='not_used')
        from ..execute.backend_ownership import owned_persistent_ssh
        self.graceful_remote = owned_persistent_ssh(arguments, persistent_default=False)
        self.training_repro = name == TRAINING_REPRO_TOOL
        # 训练复现这条链上的另外两步：选样（自己开一个新目录）与复验（用导出那个目录）。
        # 它们与导出一样是**独立的一次性任务**，不挂在算子任务上 —— 所以也不要求
        # 那个目录里有算子任务的 declaration.json。
        self.training_repro_step = name in (TRAINING_REPRO_SELECT_TOOL, TRAINING_REPRO_VERIFY_TOOL)
        self.repro_ssh = name in REPRO_OPERATIONS and arguments.get('backend') == 'ssh'
        self.host_budget = None
        self.shared_h20 = False
        self.profile_context = None
        self.repro_context = None
        self.repro_lease = False
        self.repro_timeout_first = False
        self.deadline = None
        if not (self.training_repro or self.training_repro_step) and not (self.run/'declaration.json').is_file():
            raise ToolError('run_not_prepared', 'Prepare the run directory first.')
        if name == 'operator_verify':
            from ..execute.host_task_budget import HostTaskBudget, HostTaskBudgetError, host_task_enabled
            if host_task_enabled(self.run):
                from .host_workflow import prepared_task
                _, _, contract = prepared_task(self.run)
                try:
                    self.host_budget = HostTaskBudget(self.run, contract.hash)
                    task_snapshot = self.host_budget.snapshot()
                    remaining = task_snapshot['remaining_s']
                    from ..execute.search_policy import shared_gpu
                    self.shared_h20 = shared_gpu.enabled(task_snapshot, arguments.get('backend'))
                    final = arguments.get('verification_purpose') == 'final'
                    if self.shared_h20:
                        remaining = shared_gpu.remaining(task_snapshot, final)
                    if task_snapshot.get('search'):
                        search = task_snapshot['search']
                        from ..execute.search_policy import REPORT_SECONDS, VERIFY_SECONDS
                        reserve = REPORT_SECONDS if final else search['final_seconds']
                        remaining = min(remaining, VERIFY_SECONDS, search['seconds_left'] - reserve)
                except HostTaskBudgetError as error:
                    raise ToolError(error.code, error.detail) from error
                if remaining <= 0:
                    raise ToolError('host_task_deadline', 'Host verification task deadline expired.')
        self.invocation_id = uuid.uuid4().hex
        self.started_monotonic = monotonic()
        if self.host_budget:
            self.deadline = self.started_monotonic + remaining
        if name in REPRO_OPERATIONS:
            timeout = arguments.get('timeout', 60)
            task_timeout = arguments.get('task_timeout')
            max_candidates = arguments.get('max_candidates')
            if self.training_repro:
                from .training_repro_tools import (DEFAULT_MAX_CANDIDATES, DEFAULT_TASK_TIMEOUT,
                                                   prepare)

                _check_repro_timeout(timeout)
                case_sha = prepare(self.run, snapshot=arguments['snapshot'], defect_file=arguments['defect_file'],
                                   device=arguments.get('device', 'cpu'),
                                   task_timeout=task_timeout or DEFAULT_TASK_TIMEOUT,
                                   max_candidates=max_candidates or DEFAULT_MAX_CANDIDATES)
                self.deadline = self.started_monotonic + timeout
                self.repro_timeout_first = True
                self.repro_context = {'case_sha256': case_sha}
            elif name == TRAINING_REPRO_SELECT_TOOL:
                from .training_repro_tools import (DEFAULT_MAX_CANDIDATES, DEFAULT_TASK_TIMEOUT,
                                                   prepare_selection)

                _check_repro_timeout(timeout)
                selection_sha = prepare_selection(self.run, capture_dir=arguments['capture_dir'],
                                                 defect_file=arguments['defect_file'],
                                                 task_timeout=task_timeout or DEFAULT_TASK_TIMEOUT,
                                                 max_candidates=max_candidates or DEFAULT_MAX_CANDIDATES)
                self.deadline = self.started_monotonic + timeout
                self.repro_timeout_first = True
                self.repro_context = {'selection_sha256': selection_sha}
            elif name == TRAINING_REPRO_VERIFY_TOOL:
                # 复验用导出那个目录：它必须已经存在，且里面有一份导出的回归包。
                from .training_repro_tools import require_export

                _check_repro_timeout(timeout)
                require_export(self.run)
                self.deadline = self.started_monotonic + timeout
                self.repro_timeout_first = True
                self.repro_context = {}
            else:
                self.deadline, self.repro_timeout_first = _repro_deadline(
                    self.run, timeout, self.started_monotonic)
                self.repro_context = {}
            if self.training_repro or self.training_repro_step:
                # **额度是这次任务的，不是这次调用的。** 开局冻结的那一份由各步骤共同
                # 消耗：复验不再每次拿一份新的完整超时，失败的候选也不能无限次地试。
                from .training_repro_tools import allowance, check_candidate_room
                left = allowance(self.run)
                if left is not None:
                    timeout = min(timeout, left)
                    self.deadline = self.started_monotonic + timeout
                if name == TRAINING_REPRO_VERIFY_TOOL:
                    check_candidate_room(self.run)
            self.repro_context.update(run_dir=str(self.run), invocation_id=self.invocation_id,
                                      deadline=self.deadline)
        if name == 'operator_profile':
            from ..execute.host_task_budget import (HostTaskBudget, HostTaskBudgetError,
                                                    host_task_enabled)
            from ..execute.profile_budget import ProfileBudget, ProfileBudgetError
            if not host_task_enabled(self.run):
                raise ToolError('host_task_required',
                                'operator_profile requires a bounded host task')
            from .host_workflow import prepared_task
            _, _, contract = prepared_task(self.run)
            try:
                task_snapshot = HostTaskBudget(self.run, contract.hash).snapshot()
                profile_snapshot = ProfileBudget(self.run).snapshot()
            except (HostTaskBudgetError, ProfileBudgetError) as error:
                raise ToolError(error.code, error.detail) from error
            remaining = task_snapshot['remaining_s']
            if task_snapshot['terminal'] or task_snapshot['expired'] or remaining < 60:
                raise ToolError('profile_deadline',
                                'the host task has less than 60 seconds available for a profile')
            if task_snapshot['unfinished']:
                raise ToolError('profile_task_busy',
                                'settle the in-flight verification before profiling')
            if profile_snapshot['in_flight']:
                raise ToolError('profile_in_flight', 'another profile is still in flight')
            quota = 'nsys_remaining' if arguments.get('kind') == 'nsys' else 'remaining'
            if profile_snapshot[quota] <= 0:
                raise ToolError('profile_budget', 'profile budget exhausted')
            if task_snapshot.get('search'):
                search = task_snapshot['search']
                remaining = min(remaining, search['seconds_left'] - search['final_seconds'] - 20)
                if not task_snapshot['can_reserve_exploration'] or remaining < 1:
                    raise ToolError('search_profile_budget', 'Protect the independent final reserve.')
            requested = arguments.get('timeout', 300)
            requested = (float(requested) if type(requested) in (int, float)
                         and requested > 0 else 300.0)
            cap = min(300.0, requested, float(remaining))
            self.profile_context = dict(
                run_dir=str(self.run), invocation_id=self.invocation_id,
                deadline=self.started_monotonic + cap + 20.0)
            self.deadline = self.profile_context['deadline']
        self.directory = self.run/'tool-calls'/self.invocation_id
        self.status = dict(phase='running', stage='starting', kind='tool_call', tool=name,
            pid=os.getpid(), invocation_id=self.invocation_id, started_at=time.time(),
            pid_identity=exec_guard.process_identity(os.getpid()),
            run_dir=str(self.run), tool_call_dir=str(self.directory), **self.context)
        self.response = None
        self.process = None
        self.groups = exec_guard.OwnedGroups()
        self._last_discovery = 0.
        self.operation = JOB_OPERATION[name]
        try:
            if self.repro_context and (not self.training_repro or arguments.get('device') == 'cuda'):
                from ..execute.gpu_lease import GpuLeaseBusy, UNPINNED, acquire

                lease_gpu = UNPINNED if self.repro_ssh else None
                if self.repro_ssh and not (self.training_repro or self.training_repro_step):
                    arguments, lease_gpu = _repro_placement(arguments)
                try:
                    acquire(self.run, owner=self.invocation_id, tool=self.operation,
                            deadline=(time.time() + max(0.0, self.deadline - monotonic())
                                      + REPRO_LEASE_CLEANUP_S),
                            host=arguments.get('host') if self.repro_ssh else None,
                            gpu_uuid=lease_gpu)
                except GpuLeaseBusy as error:
                    raise ToolError('host_gpu_busy', f'{error}. Wait for release before retrying. '
                                    'Keep backend=ssh for SSH tasks. Do not resubmit unchanged code.') from error
                self.repro_lease = True
            self._launch(name, arguments)
        except BaseException as exc:
            if self.process is None:
                if self.repro_lease:
                    self._release_repro_lease()
                if self.training_repro:
                    from ..core import task_journal

                    task_journal.append(self.run, 'task_closed', outcome='failed',
                                        reason=getattr(exc, 'code', 'tool_failed'), finished_at=time.time())
            raise

    def _launch(self, name, arguments):
        from .hitl_tools import ToolError

        self.directory.mkdir(parents=True)
        launch_identity(self.directory, self.invocation_id, kind='tool_call', tool=name,
                        **self.context)
        args = dict(arguments, run_dir=str(self.run))
        # File references must survive the worker's fixed repository cwd.
        if args.get('code_file'):
            args['code_file'] = str(Path(args['code_file']).resolve())
        if self.repro_context and isinstance(args.get('key_path'), str) and args['key_path']:
            args['key_path'] = str(Path(args['key_path']).expanduser().resolve())
        request = dict(name=name, arguments=args)
        if self.host_budget:
            request['host_budget_context'] = dict(run_dir=str(self.run),
                invocation_id=self.invocation_id, deadline=self.deadline)
        if self.profile_context:
            request['profile_context'] = dict(self.profile_context)
        if self.repro_context:
            request['repro_context'] = self.repro_context
        publish_json(self.directory/'request.json', request)
        if self.host_budget:
            self.status['host_task'] = self.host_budget.snapshot()
        self.journal = _JobJournal(self.run, self.invocation_id, self.operation, self.status)
        self.journal.queued()
        self.journal.started()
        if self.repro_context and self.journal.mode != 'journal':
            # 没启动 worker，也没有可依赖的任务账本调用。不要留下会阻塞宿主恢复的调用目录。
            (self.directory/'request.json').unlink()
            (self.directory/'launch.json').unlink()
            self.directory.rmdir()
            raise ToolError('repro_journal_refused',
                            self.journal.error or 'Repro requires a writable task journal.')
        try:
            self.process = _start_call_worker(self.directory)
            self.groups.add(self.process.pid)
            self.status.update(stage='executing', worker_pid=self.process.pid)
        except OSError as exc:
            self.status.update(phase='failed', error='worker_start_failed', detail=str(exc),
                               finished_at=time.time(),
                               # 没有 worker 起过：没有东西要被回收，也不该被读成「清理状态未知」
                               # （那会让「这次调用结束了没有」永远没有答案）。
                               cleanup=dict(worker_reaped=False, status='worker_not_started',
                                            remote_execution='unknown', provider_call='unknown'))
            self.response = _error('worker_start_failed', str(exc))
            self.receipt = dict(outcome='failed', result='none',
                                result_reason='', stopped_reason='worker_start_failed')
            if self.repro_lease:
                self._release_repro_lease()
            self._finish()

    def cancel(self):
        return request_cancel(self.directory, self.invocation_id)

    def poll(self):
        if self.response is not None:
            return self.response
        reason, event_at = stop_event(self.directory, self.invocation_id, self.deadline)
        if self.process.poll() is None and not reason:
            if monotonic()-self._last_discovery >= .1:
                groups, discovered = exec_guard.task_process_groups(self.process.pid)
                self.groups.update(groups)
                self.groups.discovery_complete &= discovered
                self._last_discovery = monotonic()
            return None
        grace = 0
        if reason and self.graceful_remote:
            grace = 12
        elif reason and self.repro_ssh:
            grace = REPRO_SSH_GRACE_S
        cleanup = exec_guard.stop_task_worker(self.process, self.groups, graceful_s=grace)
        reason, event_at = stop_event(self.directory, self.invocation_id, self.deadline)
        from ..execute.backend_ownership import cleanup_state
        cleanup.update(remote_execution=(cleanup_state(self.directory, self.invocation_id)
                                         if self.graceful_remote else 'unknown'),
                       provider_call='unknown')
        result = read_json(self.directory/'worker-result.json') or {}
        finished = result.get('finished_monotonic')
        fault = self._receipt_fault(result)
        accepted = fault is None and (event_at is None or finished <= event_at)
        if accepted:
            self.response = result['response']
            # Tool refusal is a completed call, not a cancelled/abandoned result.
            self.status.update(phase='done', stopped_reason='tool_returned')
        elif reason == 'budget_wall_clock':
            error, detail = 'task_budget_exhausted', 'The task wall-clock budget expired.'
            if self.repro_timeout_first:
                reason = error = 'repro_timeout'
                detail = 'The repro invocation timed out before returning a result.'
            self.status.update(phase='done', stopped_reason=reason)
            self.response = _error(error, detail, passed=False, phase='done', stopped_reason=reason,
                                   **self._result_facts(fault, 'stopped_before_receipt'))
        elif reason:
            self.status.update(phase='cancelled', stopped_reason='user_cancelled')
            self.response = _error('task_cancelled', 'The owning supervisor stopped this call.',
                                   phase='cancelled', stopped_reason='user_cancelled',
                                   **self._result_facts(fault, 'stopped_before_receipt'))
        else:
            self.status.update(phase='failed', stopped_reason='worker_failed')
            # 这里以前只报一句 failed。worker 退出了、回执读不到，**不等于它会话失败** ——
            # 远端那次执行很可能已经跑完。说清楚「结果未知」比猜一个结论诚实。
            self.response = _error('worker_failed', 'Worker exited without a terminal result.',
                                   execution_may_have_completed=True,
                                   **self._result_facts(fault, 'receipt_absent'))
        self.receipt = self._classify(fault=fault, accepted=accepted)
        if self.host_budget and cleanup.get('worker_reaped') is True:
            if not accepted:
                # `reject_completed` 只在**读到并否掉**一个回执时用（它确实迟到了）。
                # 读不到回执时账不动：worker 可能已经把证据落完，是我们没看见。
                self.host_budget.settle_owner(self.invocation_id,
                    outcome='cancelled' if self.receipt['outcome']=='cancelled' else 'failed',
                    reject_completed=fault is None)
        if self.profile_context and cleanup.get('worker_reaped') is True:
            self._settle_profile()
        if self.repro_lease and cleanup.get('worker_reaped') is True:
            self._release_repro_lease()
        self.status.update(cleanup=cleanup, cancellation=cancellation(self.directory, self.invocation_id),
            finished_at=time.time(), partial_artifacts=partial_artifacts(self.run))
        self._finish()
        return self.response

    def _receipt_fault(self, result):
        """worker 的终态回执哪里不合格；合格返回 None。**只判回执，不判结果好坏。**"""
        if not result:
            return 'receipt_absent'
        if result.get('invocation_id') != self.invocation_id:
            return 'invocation_mismatch'
        finished = result.get('finished_monotonic')
        if (type(finished) not in (float, int) or finished > monotonic()
                or finished < self.started_monotonic):
            return 'invalid_timestamp'
        if not isinstance(result.get('response'), dict):
            return 'receipt_absent'
        return None

    @staticmethod
    def _result_facts(fault, stopped):
        """`result` 说的是「回执到账了没有」，与 `outcome` 正交。"""
        if fault is None:
            return dict(result_state='received')
        return dict(result_state='unknown', result_reason=stopped)

    def _classify(self, *, fault, accepted):
        """这次调用怎么记账。账不变，记录变诚实：分类只影响写下来的两个词。"""
        if accepted:
            return dict(outcome='completed', result='received', result_reason='')
        if self.status['phase'] == 'cancelled':
            outcome = 'cancelled'
        else:
            outcome = 'failed'          # 截止时间停的也按 failed 结：账不退款
        if fault is None:
            # 回执读到了，只是落在停止之后：执行确实产出了结果，只是没赶上这次调用。
            return dict(outcome=outcome, result='received', result_reason='')
        if self.status.get('error') == 'worker_start_failed':
            # 没有任何 worker 起过：这不是「未知」，是「没有」。
            return dict(outcome='failed', result='none', result_reason='')
        if self.status['phase'] == 'failed':
            return dict(outcome='failed', result='unknown', result_reason=fault)
        return dict(outcome=outcome, result='unknown', result_reason='stopped_before_receipt')

    def _settle_profile(self):
        """Settle an abandoned profile only after its worker was reaped."""
        from ..execute.profile_budget import ProfileBudget, ProfileBudgetError
        try:
            ledger = ProfileBudget(self.run)
            entry = next((row for row in ledger.snapshot()['entries']
                          if row.get('owner_invocation_id') == self.invocation_id
                          and row['status'] == 'reserved'), None)
            if entry is None:
                return
            from ..execute.remote_executor import cleanup_profile_transport
            transport = self.run / f'profile-{entry["id"]}' / 'transport.json'
            remote_cleanup = (cleanup_profile_transport(transport)
                              if transport.is_file() else 'not_started')
            phase = self.status.get('phase')
            ledger.settle_owner(
                self.invocation_id,
                outcome='cancelled' if phase == 'cancelled' else 'failed',
                error=f'supervisor settled an abandoned profile worker ({phase})',
                cleanup=remote_cleanup)
        except (ProfileBudgetError, OSError, ValueError) as error:
            self.status['profile_settlement_error'] = f'{type(error).__name__}: {error}'

    def _release_repro_lease(self):
        from ..execute.gpu_lease import release

        try:
            release(self.run, self.invocation_id)
        except OSError as error:
            self.status['repro_settlement_error'] = str(error)

    def _finish(self):
        body = json.loads(self.response['content'][0]['text'])
        body.update(invocation_id=self.invocation_id, tool_call_dir=str(self.directory),
                    **self.context)
        if self.host_budget:
            self.status['host_task'] = self.host_budget.snapshot()
            if self.shared_h20:
                from ..execute.backend_ownership import cleanup_state
                from ..execute.search_policy.shared_gpu import diagnostic
                records = self.status['host_task']['records']
                if any(r.get('owner_invocation_id') == self.invocation_id for r in records):
                    execution = cleanup_state(self.directory, self.invocation_id)
                    if execution == 'not_started' and any(self.directory.glob('owned-session-ready-*')):
                        execution = 'unknown'
                    body['verification_reserved'] = True
                    reason = diagnostic(body, execution)
                    if reason == 'execution_unknown':
                        body['device_event'] = dict(stage='verification', reason=reason)
                    elif reason:
                        body.setdefault('device_event', dict(stage='verification', reason=reason))
                    if body.get('device_event'):
                        event = body['device_event']
                        event['execution'] = execution
                        if (execution == 'not_started' and event.get('stage') == 'launch'
                                and self.status.get('stopped_reason') == 'tool_returned'
                                and self.status.get('cleanup', {}).get('worker_reaped') is True
                                and body.get('error') == event.get('reason')):
                            self.status['host_task'] = self.host_budget.confirm_unstarted(
                                self.invocation_id, event['reason'])
            # 对外只给**预算视图**：账本每轮长一条，整本塞进回包会让回包随轮次线性长大
            # （外层模型是直接读它的）。逐条回执在 `verify-N/`，账本在 `journal.jsonl`。
            from .host_workflow import _context_budget
            body['host_task'] = _context_budget(self.status['host_task'])
        if self.profile_context:
            from ..execute.profile_budget import ProfileBudget, ProfileBudgetError
            try:
                self.status['profiles'] = ProfileBudget(self.run).snapshot()
                body['profiles'] = self.status['profiles']
            except ProfileBudgetError as error:
                self.status['profiles_error'] = f'{error.code}: {error.detail}'
        if self.status['phase'] in ('cancelled', 'failed'):
            body.update(cleanup=self.status.get('cleanup'))
            body.setdefault('partial_artifacts', partial_artifacts(self.run))
        if self.status.get('repro_settlement_error'):
            body['repro_settlement_error'] = self.status['repro_settlement_error']
        self.status['partial_artifacts'] = dict(body.get('partial_artifacts') or {})
        if self.journal.mode == 'refused':
            # 账本写不进去是**这一条调用**的异常，不静默：调用方要能看出事后查不到它。
            body['task_journal'] = dict(mode='refused', error=self.journal.error)
        self.response['content'][0]['text'] = json.dumps(body, ensure_ascii=False, sort_keys=True)
        publish_json(self.directory/'result.json', self.response)
        tool = self.status.get('tool')
        candidate = None
        if tool == TRAINING_REPRO_VERIFY_TOOL and body.get('verdict') == 'reproduced':
            # 一次**通过**的可见复验**不是**任务结束 —— 它只说明「有一份候选过了
            # Agent 手里那份回归包」。真正的判据是**预留的额外输入**：那组材料在会话
            # 期间不在盘上，Agent 读不到，所以它判不了自己的修复是不是真的成立。
            # 所以这里只记「候选已提交」，**不封账**；封账与最终交付由独立终评决定
            # （`operator_agent/repro/finalize.py`）。
            candidate = dict(patch=body.get('patch'), sha256=body.get('patch_sha256'),
                             verdict=body.get('verdict'), case_id=body.get('case_id'),
                             artifact_dir=body.get('artifact_dir'))
        self.journal.finished(self.receipt, cleanup=self.status.get('cleanup'),
                              stopped_reason=self.status.get('stopped_reason') or '',
                              finished_at=self.status.get('finished_at'),
                              candidate=candidate)
        if tool == TRAINING_REPRO_VERIFY_TOOL:
            # 封账不在这里。复验通过（或失败）都只更新「候选」这一格。
            pass
        elif self.training_repro and not body.get('ok'):
            # 导出失败没有可迭代的东西，账就此封上；成功则**保持开启** ——
            # Agent 还要改候选、按证据复验，导出即封账会让迭代无从发生。
            outcome = ('cancelled' if self.receipt['outcome'] == 'cancelled' else 'failed')
            self.journal.close_task(outcome, body.get('error', 'training_repro_export_failed'),
                                    self.status.get('finished_at'))

    def close(self):
        """Shutdown path: request first, then acknowledge with the same owner."""
        if self.response is None:
            self.cancel()
            self.poll()


def run_tool_call(name, arguments):
    """CLI adapter: Ctrl-C/SIGTERM request cancellation and wait for local cleanup."""
    interrupted = False
    def on_signal(signum, frame):
        nonlocal interrupted
        interrupted = True
    previous = {}
    try:
        for sig in (signal.SIGINT, signal.SIGTERM):
            previous[sig] = signal.signal(sig, on_signal)
    except ValueError:  # library call from a non-main thread
        pass
    call = None
    try:
        call = ToolCall(name, arguments)
        while True:
            try:
                if interrupted:
                    call.cancel()
                    interrupted = False
                response = call.poll()
                if response is not None:
                    return json.loads(response['content'][0]['text'])
                time.sleep(.05)
            except KeyboardInterrupt:
                call.cancel()
    finally:
        try:
            if call is not None:
                call.close()
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)


def main(argv=None):
    import operator_agent.app.tool_calls as canonical

    directory = Path((sys.argv[1:] if argv is None else argv)[0]).resolve()
    launch = read_json(directory/'launch.json') or {}
    request = read_json(directory/'request.json') or {}
    if request.get('name') == 'operator_verify':
        context = request.get('host_budget_context')
        canonical._HOST_CONTEXT = dict(context) if isinstance(context, dict) else None
    if request.get('name') == 'operator_profile':
        context = request.get('profile_context')
        canonical._PROFILE_CONTEXT = dict(context) if isinstance(context, dict) else None
    if request.get('name') in REPRO_OPERATIONS:
        context = request.get('repro_context')
        canonical._REPRO_CONTEXT = dict(context) if isinstance(context, dict) else None
    from ..app.mcp_server import handle_message
    # Any noisy library output belongs to execution.log, never the protocol pipe.
    sys.stdout = sys.stderr
    from contextlib import nullcontext
    from ..execute.backend_ownership import owned_persistent_ssh, owned_worker_scope
    arguments = request.get('arguments') or {}
    graceful = owned_persistent_ssh(arguments, persistent_default=False)
    if request.get('name') in REPRO_OPERATIONS and arguments.get('backend') == 'ssh':
        # Unwind the one-shot SSH transport so its finally block can remove scratch.
        # The supervisor still reports remote execution cleanup as unknown.
        signal.signal(signal.SIGTERM, lambda signum, _: sys.exit(128 + signum))
    with (owned_worker_scope(directory, launch['invocation_id']) if graceful else nullcontext()):
        response = handle_message(dict(jsonrpc='2.0', id=1, method='tools/call', params=request))
        context = tool_context(arguments.get('backend'), model_mode='not_used')
        if context:
            content = response['result']['content'][0]
            content['text'] = json.dumps(dict(json.loads(content['text']), **context),
                                         ensure_ascii=False, sort_keys=True)
        publish_json(directory/'worker-result.json', dict(invocation_id=launch['invocation_id'],
            finished_monotonic=monotonic(), response=response['result']))
        return 0


if __name__ == '__main__':
    sys.exit(main())
