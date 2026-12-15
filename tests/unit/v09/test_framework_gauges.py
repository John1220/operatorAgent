"""框架层的量具：**能采就采，采不到就如实说，别写死一张「未确立」的表**。

背景（2026-12-07）：`_measurement_block` 里的 `gauges_not_established` 是一个**字面量
四元组** —— 无论采到什么都说「launch 地板 / util 污染 / SM 时钟 / noise preflight
未确立」。于是两件事在回执里分不开：「没采」与「采了但正常」。而前一晚那条 1.51× 的
L3 恰恰就是 launch 地板占 73.7% 的读数 —— 这类数字必须在框架层也能被拒。

这一组钉三件事：名单由观测推出、采到的值真的进了判定、采不到不抛异常。
"""
import pytest

from operator_agent.framework import model_forward as mf


def test_the_missing_list_is_derived_from_what_was_observed():
    complete = dict(launch_floor_us=2.5, gpu_util_pct=0.0,
                    sm_clock_mhz=1980.0, sm_clock_mhz_after=1970.0)
    missing = mf.gauges_not_established(complete)
    # 只该剩「本层不做」的那一条 —— 它缺的不是数据，是问题不同
    assert missing == ['noise_preflight']
    assert '同窗成对离散度' in mf.GAUGE_GAPS['noise_preflight']


def test_each_missing_gauge_says_why():
    missing = mf.gauges_not_established(dict(launch_floor_us=None, gpu_util_pct=None,
                                             sm_clock_mhz=None))
    assert set(missing) == {'launch_floor', 'gpu_util_contamination',
                            'sm_clock_drift', 'noise_preflight'}
    for name in missing:
        assert mf.GAUGE_GAPS[name].strip(), f'{name} 没写为什么没确立'


def test_a_half_observed_set_only_names_the_half_that_is_missing():
    gauges = dict(launch_floor_us=3.1, gpu_util_pct=None,
                  sm_clock_mhz=1980.0, sm_clock_mhz_after=None)
    assert mf.gauges_not_established(gauges) == ['gpu_util_contamination',
                                                 'sm_clock_drift', 'noise_preflight']


def test_sampling_on_cpu_reports_nothing_and_does_not_raise():
    """量具缺席不是测量失败：CPU 上采不到就留 None，别让整场验收炸掉。"""
    values = mf.sample_gauges('cpu')
    assert values['launch_floor_us'] is None
    assert values['gpu_util_pct'] is None
    assert values['sm_clock_mhz'] is None
    assert values['launch_floor_source'] == 'in_process_torch_min_op'


def test_a_launch_dominated_reading_is_refused_by_the_operator_rules():
    """采到的地板要真的改变判定，而不是只躺在回执里。

    地板 40 µs、实测 p50 0.05 ms ⇒ 地板占 80%，按算子级同一条规则必须是 uninformative ——
    这正是 2026-12-07 那条 1.51× 的形状。
    """
    summary = dict(n=60, p50=0.05, dispersion_iqr_over_median=0.05, max_over_median=1.5)
    assert mf._assess_summary(summary)['validity'] == 'valid'
    dominated = mf._assess_summary(summary, dict(launch_floor_us=40.0))
    assert dominated['validity'] == 'uninformative'
    assert any('launch' in reason for reason in dominated['reasons'])


def test_util_contamination_degrades_but_does_not_refuse():
    """同机同卡依次测的两臂落在同一个污染窗口里，比值仍有部分意义 ⇒ DEGRADED。"""
    summary = dict(n=60, p50=5.0, dispersion_iqr_over_median=0.05, max_over_median=1.5)
    assessed = mf._assess_summary(summary, dict(gpu_util_pct=95.0))
    assert assessed['validity'] == 'degraded'
    assert any('util' in reason for reason in assessed['reasons'])


@pytest.mark.parametrize('raw,expected', [
    ('7', '7'), ('0', '0'), ('', None), ('0,1', None), (None, None), ('GPU-abc', None),
])
def test_the_physical_index_is_only_taken_when_it_is_unambiguous(monkeypatch, raw, expected):
    """nvidia-smi 不认 CUDA_VISIBLE_DEVICES；指不明就别猜，猜错会拿别人的读数当自己的。"""
    if raw is None:
        monkeypatch.delenv('CUDA_VISIBLE_DEVICES', raising=False)
    else:
        monkeypatch.setenv('CUDA_VISIBLE_DEVICES', raw)
    assert mf._physical_gpu_index() == expected