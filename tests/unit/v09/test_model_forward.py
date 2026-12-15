import json

import pytest

from benchmarks.drivers.v09_model_forward import run_acceptance


class Adapter:
    def __init__(self, implementation, manifest, offset=0):
        self.implementation = implementation
        self.manifest = manifest
        self.offset = offset
        self.closed = False
        self.fallback_checked = False
        self._calls = {'candidate': 0, 'reference': 0}

    def set_implementation(self, implementation):
        self.implementation = implementation
        if implementation == 'reference':
            self.fallback_checked = True

    def synchronize(self):
        pass

    def kernel(self, batch):
        return batch['x'] + self.offset

    def forward(self, batch):
        self._calls[self.implementation] += 1
        return batch['x'] + self.offset

    def call_counts(self):
        return dict(self._calls)

    def compare(self, expected, actual):
        return dict(passed=expected == actual, expected=expected, actual=actual)

    def identity(self):
        return dict(implementation=self.implementation, fixture=True)

    def close(self):
        self.closed = True


def manifest(tmp_path, **extra):
    path = tmp_path/'inputs.json'
    path.write_text(json.dumps(dict(batches=[dict(x=1), dict(x=2)], **extra)))
    return path


def test_forward_acceptance_separates_kernel_and_forward_and_checks_fallback(tmp_path):
    created = []

    def factory(implementation, config):
        adapter = Adapter(implementation, config)
        created.append(adapter)
        return adapter

    result = run_acceptance(factory, manifest(tmp_path), implementation='candidate',
                            warmup=1, repeat=2, check_fallback=True)
    assert result['ok'] is True
    assert result['kernel_ms']['n'] == result['forward_ms']['n'] == 4
    assert 'p50' in result['kernel_ms'] and 'p95' in result['forward_ms']
    assert len(result['quality']) == 2
    assert result['fallback']['available'] is True and result['fallback']['passed'] is True
    assert result['fallback']['restored_implementation'] == 'reference'
    assert created[0].fallback_checked is True
    assert all(adapter.closed for adapter in created)


def test_forward_latency_limit_is_enforced(tmp_path):
    def factory(implementation, config):
        return Adapter(implementation, config)

    result = run_acceptance(factory, manifest(tmp_path, kernel_p95_max_ms=0.0), repeat=1)
    assert result['ok'] is False
    assert result['limit_failures'][0]['limit'] == 'kernel_p95_max_ms'


def test_forward_quality_failure_is_not_hidden_by_timing(tmp_path):
    def factory(implementation, config):
        return Adapter(implementation, config, offset=1 if implementation == 'candidate' else 0)

    result = run_acceptance(factory, manifest(tmp_path), repeat=1)
    assert result['ok'] is False
    assert [row['passed'] for row in result['quality']] == [False, False]


def test_a_candidate_that_never_reaches_the_call_site_is_refused(tmp_path):
    """「配了候选但一次没调用」必须判失败 —— 那正是这次要修的缺陷的替身。

    驱动不再只看「输出对不对」：它要求适配器报出调用计数，且候选侧 > 0。
    """
    class Silent(Adapter):
        def forward(self, batch):
            self._calls['reference'] += 1        # 永远走参考，候选一次都不碰
            return batch['x'] + self.offset

    def factory(implementation, config):
        return Silent(implementation, config)

    result = run_acceptance(factory, manifest(tmp_path), repeat=1)
    assert result['call_site']['reached'] is False
    assert result['ok'] is False


def test_an_adapter_without_call_counts_cannot_claim_a_candidate_passed(tmp_path):
    """不报计数 = 拒绝，不是放行：否则「候选没进调用点」会重新变得看不见。"""
    class NoCounts(Adapter):
        call_counts = None

    def factory(implementation, config):
        return NoCounts(implementation, config)

    with pytest.raises(ValueError, match='call_counts'):
        run_acceptance(factory, manifest(tmp_path), repeat=1)
