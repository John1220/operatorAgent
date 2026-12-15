"""框架验收判据冻结进契约：声明了 ⇒ **进 hash**（与容差相反），accept 运行时参数必须与它一致。

容差**不进 hash**（它是「声明 × 判据实现版本」的函数，进 hash 会让一次容差表升级改写
所有历史 run 的契约身份）。框架验收判据是**纯声明的尺子**（采用阈值 / 适配器 / 测量
次数），能改就等于框架验收的判据能改 ⇒ 必须进 hash。这个文件钉五件事：
① 声明了 ⇒ 契约带这一格且进 hash；② 改一个子键 ⇒ 改 hash；③ 未声明 ⇒ 不进 hash，
老契约身份一字不变；④ 老载荷（没有这一格）原 hash 仍可复盘，被改过的载荷拒绝复盘；
⑤ 子键闭合词表 + 类型校验（失败关闭）。

运行: python3 -m pytest tests/unit/test_contract_framework_accept_freeze.py -q
"""
import copy
import hashlib

import pytest

from operator_agent.app import hitl_tools as ht
from operator_agent.core import contract as contract_module
from operator_agent.core.contract import freeze_from_task, load_dict
from operator_agent.core.task_declaration import DeclarationError, parse_declaration

DECL = dict(operator='softmax', precision='fp32', request='softmax fp32',
            shapes=[[8, 5]], min_speedup=1.0)
SPEC = dict(adapter='benchmarks.drivers.adapters.softmax_head:make',
            min_forward_gain_pct=2.0, warmup=3, repeat=20)


def frozen(**over):
    return freeze_from_task(ht.build_task(dict(DECL, **over)))


def test_declaring_the_spec_freezes_it_into_the_contract_and_hash():
    c = frozen(framework_accept=SPEC)
    assert c.framework_accept == SPEC
    assert c.as_dict()['framework_accept'] == SPEC
    # 与容差相反：纯声明的判据**进 hash** —— 改一个字就是另一份判据。
    assert c.content_dict()['framework_accept'] == SPEC
    assert c.hash != frozen().hash


def test_changing_one_subkey_changes_the_hash():
    base = frozen(framework_accept=SPEC).hash
    changed = frozen(framework_accept=dict(SPEC, min_forward_gain_pct=3.0)).hash
    assert changed != base


def test_an_undeclared_spec_does_not_enter_the_hash():
    c = frozen()
    assert c.framework_accept is None
    assert 'framework_accept' not in c.content_dict()
    assert 'framework_accept' not in c.as_dict()


def test_an_old_payload_without_the_field_keeps_its_hash():
    """老载荷（本片之前冻结的）没有这一格 ⇒ 原 hash 必须原样算得出来。

    否则历史 run 目录里的 contract.json 会在复盘时被判成「契约漂移」，而我们只是
    **多冻结了一件事**，并没有改它们的判据内容。
    """
    legacy = contract_module.freeze(
        kernel_type='softmax',
        dtype_semantics=contract_module.DTypeSemantics(dtype='fp32'),
        baseline=contract_module.BaselineDef(name='pytorch_eager'),
        shapes=contract_module.ShapeDist(entries=(((8, 5), 1.0),)),
        max_error=1e-5, min_speedup=1.0)
    assert legacy.framework_accept is None
    payload = copy.deepcopy(legacy.as_dict())
    assert 'framework_accept' not in payload, "老载荷不该凭空长出这一格"
    assert load_dict(payload).hash == legacy.hash


def test_a_declared_payload_round_trips_and_a_tampered_one_is_refused():
    c = frozen(framework_accept=SPEC)
    payload = copy.deepcopy(c.as_dict())
    rebuilt = load_dict(payload)
    assert rebuilt.framework_accept == SPEC
    assert rebuilt.hash == c.hash
    # 载荷被改过一个子键 ⇒ 自带 hash 与内容重算不一致 ⇒ 拒绝复盘（判据被改写过）。
    tampered = copy.deepcopy(payload)
    tampered['framework_accept']['min_forward_gain_pct'] = 9.0
    with pytest.raises(contract_module.ContractError):
        load_dict(tampered)


def test_the_subkey_vocabulary_is_closed():
    with pytest.raises(DeclarationError) as caught:
        parse_declaration(dict(DECL, framework_accept=dict(SPEC, bogus=1)))
    assert caught.value.code == 'bad_framework_accept'
    assert 'bogus' in caught.value.unsupported_fields


@pytest.mark.parametrize('spec', [
    dict(adapter='no_colon'),
    dict(repeat=0),
    dict(warmup=-1),
    dict(warmup=True),
    dict(min_forward_gain_pct='not-a-number'),
    'not-an-object',
])
def test_bad_specs_are_refused_at_declaration(spec):
    with pytest.raises(DeclarationError) as caught:
        parse_declaration(dict(DECL, framework_accept=spec))
    assert caught.value.code == 'bad_framework_accept'


INPUTS_HASH = hashlib.sha256(b'{"batches": []}').hexdigest()
BASELINE = 'torch.nn.functional.scaled_dot_product_attention'
FULL_SPEC = dict(SPEC, inputs_sha256=INPUTS_HASH, baseline=BASELINE)


def test_inputs_hash_and_baseline_freeze_into_the_contract_and_hash():
    c = frozen(framework_accept=FULL_SPEC)
    assert c.framework_accept == FULL_SPEC
    assert c.content_dict()['framework_accept'] == FULL_SPEC
    # 多冻结这两项 ⇒ 与只冻四项的契约不是同一份判据。
    assert c.hash != frozen(framework_accept=SPEC).hash


def test_changing_inputs_hash_or_baseline_changes_the_hash():
    base = frozen(framework_accept=FULL_SPEC).hash
    assert frozen(framework_accept=dict(FULL_SPEC, inputs_sha256='b' * 64)).hash != base
    assert frozen(framework_accept=dict(FULL_SPEC, baseline='torch.nn.functional.softmax')).hash != base


@pytest.mark.parametrize('spec', [
    dict(inputs_sha256='not-a-hash'),
    dict(inputs_sha256='A' * 64),   # 大写十六进制不收
    dict(inputs_sha256='a' * 63),   # 长度不对
    dict(baseline=''),
    dict(baseline='   '),
    dict(baseline=123),
])
def test_bad_inputs_hash_or_baseline_is_refused(spec):
    with pytest.raises(DeclarationError) as caught:
        parse_declaration(dict(DECL, framework_accept=spec))
    assert caught.value.code == 'bad_framework_accept'