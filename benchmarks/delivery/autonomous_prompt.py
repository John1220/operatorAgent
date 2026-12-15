"""Blind optimization prompt. No operator-specific tactics or prior measurements."""


def prompt(run, host, work_dir):
    return f"""在 H20 自主优化已通过正确性验证的第 1 轮算子。全程 run_dir={run}。
只用 operator 工具，每次显式 backend="ssh"，profile/verify 另传 host="{host}",work_dir="{work_dir}"。
先 resume，再 context(phase="optimize",verification_round=1)，读源码、测量、decision。
自主判断瓶颈，决定是否值得采集和采什么，说明依据。NCU 可用 metric_group="extended"，NSYS 用 kind="nsys"。
有可验证余量时做一次单变量实验。修改前再次 context optimize 登记 hypothesis、expected_metric_change、
metric_prediction 和 change_description。verify 提交完整代码，带 experiment_id，candidate_origin="outer",
persistent=true,timeout=480,stop_after="L3"。若有父代 NCU 且子代正确，终评前采同组子代并 profile_compare。
独立 L3 决定保留或回退，禁止用 profiler 时间判收益。保留一次 verification_purpose="final"
给账本推荐的正确源码，可用 code_file 指向对应 verify-N/candidate.py。最后 resume 核对封账。
不要重复无效尝试。报告证据、反证、耗时和未决问题。"""


def prompt_context_first(run, host, work_dir):
    """Same blind task, but the optimize context is the routing point for the next action.

    为什么要有这个变体：标准提示词自己就把「采子代 → profile_compare」写明了，模型
    不读 decision 也能把环关上 —— 那样测到的是提示词的效力，不是上下文分支的效力。
    这个变体去掉那句话，改成「每次动手前先取一次 optimize 上下文，按其中的 decision
    与 steps 决定下一步」。模型于是必然会在上一个环还开着的时候读一次决策，
    上下文分支才有被验证的机会。
    """
    return f"""在 H20 自主优化已通过正确性验证的第 1 轮算子。全程 run_dir={run}。
只用 operator 工具，每次显式 backend="ssh"，profile/verify 另传 host="{host}",work_dir="{work_dir}"。
先 resume，再 context(phase="optimize",verification_round=1)，读源码、测量、decision。
自主判断瓶颈，决定是否值得采集和采什么，说明依据。NCU 可用 metric_group="extended"，NSYS 用 kind="nsys"。
有可验证余量时做一次单变量实验。修改前再次 context optimize 登记 hypothesis、expected_metric_change、
metric_prediction 和 change_description。verify 提交完整代码，带 experiment_id，candidate_origin="outer",
persistent=true,timeout=480,stop_after="L3"。
每次验证之后、下一次动手之前，先取一次 context(phase="optimize",verification_round=当前轮次)，
按其中的 decision 与 steps 决定下一步；计数器预测是否已被证实，以 decision 里的 link 为准。
独立 L3 决定保留或回退，禁止用 profiler 时间判收益。保留一次 verification_purpose="final"
给账本推荐的正确源码，可用 code_file 指向对应 verify-N/candidate.py。最后 resume 核对封账。
不要重复无效尝试。报告证据、反证、耗时和未决问题。"""


def prompt_revision(run, host, work_dir):
    """Controlled first intervention, autonomous second experiment."""
    return f"""H20 MatMul 两轮实验。只用 operator 工具。全程 run_dir={run}，backend="ssh"，
profile 和 verify 传 host="{host}",work_dir="{work_dir}"。先 resume，取第 1 轮 context optimize。
第一项指定实验只把二维调度换成一维 GROUP_SIZE_M=8 分组调度，预测 dram_read_bytes decrease。
先采第 1 轮 NCU extended，验证后采正确子代同组 NCU，做 profile_compare。
每项实验修改前用 context(phase="optimize",verification_round=父轮次) 登记 hypothesis、
expected_metric_change、metric_prediction 和 change_description，带 experiment_id 提交完整代码。
比较后读取第 2 轮 context optimize 的 decision，结合结果自主设计第二项单变量实验。
在第二项 hypothesis 说明依据和所引用的实验 ID。无采集额度时预测标未验证。
verify 均用 persistent=true,timeout=480,stop_after="L3",candidate_origin="outer"。
以独立 L3 和账本推荐选择终评，用 code_file 指向所选源码，verification_purpose="final"。
最后 resume 核对封账，报告每次的证据和局限。"""


PROMPTS = {'blind': prompt, 'context_first': prompt_context_first, 'revision': prompt_revision}


def paired_prompt(run, host, work_dir, arm):
    policy = ('可按需采集父代 NCU extended，采过则子代通过 L2 后复采同组并 profile_compare。'
              if arm == 'on' else '本组关闭 profiler，使用已有计时与 Roofline，不调用 operator_profile。')
    return f"""自主优化 H20 上第 1 轮正确算子。只用 operator 工具。全程 run_dir={run}，backend="ssh"。
profile 和每次 verify 指定 host="{host}",work_dir="{work_dir}"。{policy}
先 resume，再 context(phase="optimize",verification_round=1) 取源码和诊断，自选一项单变量改动。
修改前再次 context optimize 登记 hypothesis、expected_metric_change、metric_prediction 和 change_description。
每次 verify 必须 persistent=true,timeout=480,stop_after="L3",candidate_origin="outer"。
仅有一次探索，带 experiment_id 提交完整代码。通过后用 context optimize 复核 decision。
根据独立 L3 选择账本推荐候选，必须以相同源码 code_file 和 verification_purpose="final" 终评。
最后 resume 核对封账。简报实际观察和未验证预测。"""


def prepare_seed(run, args, env):
    """Use the same pinned GPU and isolated databases as the DSH plugin."""
    import json
    import os
    import uuid
    from pathlib import Path
    from unittest.mock import patch
    from operator_agent.app import hitl_tools
    from operator_agent.execute.backend_ownership import owned_worker_scope

    pins = {k: v for k, v in env.items() if k.startswith('OPERATOR_AGENT_')}
    with patch.dict(os.environ, **pins, OPERATOR_AGENT_WORKFLOW='host'):
        hitl_tools.prepare(json.loads(args.declaration.read_text()), run, host_budget=dict(
            max_verifications=3 if args.counter_arm else (4 if args.prompt_variant == 'revision' else 6),
            wall_clock_s=3000, max_model_calls=20,
            max_output_tokens_per_call=8192, total_output_token_reservations=163840))
        owner = uuid.uuid4().hex
        directory = run/'owned-worker'/owner
        directory.mkdir(parents=True)
        with owned_worker_scope(directory, owner):
            receipt = hitl_tools.verify(run, args.optimize_seed.read_text(), backend='ssh',
                                        host=args.host, work_dir=args.work_dir, timeout=480,
                                        persistent=True, stop_after='L3', candidate_origin='outer')
    result = json.loads(Path(receipt['evidence']).read_text())
    if not result['levels']['L2']:
        raise ValueError('Seed did not pass correctness')
    return run/'verify-1'/'candidate.py'


def experiment_summary(run, final, *, include_reviews=False):
    """Separate recorded experiments, counter follow-up and final source selection."""
    import json
    import hashlib

    def read(path):
        return json.loads(path.read_bytes())

    def verified(number, digest):
        if type(number) is not int or number < 1:
            raise ValueError('invalid round')
        directory = run/f'verify-{number}'
        complete = read(directory/'complete.json')
        result = read(directory/'result.json')
        for name in ('result.json', 'candidate.py'):
            actual = hashlib.sha256((directory/name).read_bytes()).hexdigest()
            if not complete['evidence_complete'] or actual != complete['files_sha256'][name]:
                raise ValueError('verification drift')
        if result['source_hash'] != digest or complete['files_sha256']['candidate.py'] != digest:
            raise ValueError('source drift')
        return result

    from operator_agent.app.host_workflow import comparison_review

    selection = verified(final['round'], final['source_hash'])
    seed_hash = hashlib.sha256((run/'verify-1/candidate.py').read_bytes()).hexdigest()
    verified(1, seed_hash)
    trials = []
    for path in (run/'experiments').glob('*.json'):
        experiment = read(path)
        if experiment.get('status') != 'verified':
            continue
        if experiment['id'] != path.stem:
            raise ValueError('experiment drift')
        parent = experiment['parent_verification_round']
        child = experiment['child_verification_round']
        verified(parent, experiment['parent_source_hash'])
        result = verified(child, experiment['child_source_hash'])
        status, report = comparison_review(run, experiment)
        trial = dict(experiment_id=experiment['id'], parent=parent, child=child, levels=result['levels'],
                     prediction=experiment.get('metric_prediction'),
                     l3=experiment['l3_comparison'], counter_check=status)
        if include_reviews and report is not None:
            trial['review'] = (experiment, report)
        trials.append(trial)
    return dict(trials=sorted(trials, key=lambda t: t['child']),
                seed_retained=seed_hash == final['source_hash'], final_levels=selection['levels'])
