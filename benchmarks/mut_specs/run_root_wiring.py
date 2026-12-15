"""「§22.1 的布局根真的有生产调用点、过门的候选真的落盘」那张变异表的**可执行**形态

靶子是 `tests/unit/test_run_root_wiring.py`（切片 C 的守卫：根的唯一性 / 落盘内容与权限位 /
被拒的不留痕 / 唯一写入口有调用者 / 真机驱动在传 run_root）。

为什么单独一张表: `benchmarks/mut_specs/run_layout_doors.py` 钉的是**权限位与角色判据**
（§22.1 的执行层），而这一片钉的是**接线**——「判据指着的那个路径」与「盘上真实存在的
产物」是不是同一个文件、驱动是不是真的在建布局。两类失效方式不同, 各配一张表。

跑: python3 -B -m benchmarks.calibration.mutation_calibrate --spec benchmarks/mut_specs/run_root_wiring.py
"""
import sys
from os.path import abspath, dirname

_ROOT = dirname(dirname(dirname(abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from benchmarks.calibration.mutation_calibrate import Row  # noqa: E402

FILES = {
    "rl": "operator_agent/core/run_layout.py",
    "hp": "benchmarks/drivers/harness_pass_rate.py",
}

TARGETS = ["tests/unit/test_run_root_wiring.py"]

ROWS = [
    Row("M1 「一次运行一个新根」退回第一版 (秒级时间戳 + pid)", "rl",
        '    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")\n'
        '    seq = next(_RUN_SEQ)\n'
        '    return os.path.join(os.path.abspath(os.path.expanduser(base_dir)),\n'
        '                        f"{safe}-{stamp}-{os.getpid()}-{seq}")',
        '    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")\n'
        '    return os.path.join(os.path.abspath(os.path.expanduser(base_dir)),\n'
        '                        f"{safe}-{stamp}-{os.getpid()}")',
        "**具体输入**: 同一进程内连续两次 `new_run_root(base)` —— 时钟粒度不保证两次拿到"
        "不同的秒值, 实测 hz 上两次都落 `run-20261007T070329Z-49156` ⇒ "
        "`test_two_runs_get_two_roots_under_the_base` 红。这正是**落地当天自己写出来**的"
        "缺陷: 函数 docstring 明写「同一根跨运行复用会让上一轮的候选被覆盖」, 而第一版正是"
        "那样"),
    Row("M5 真机驱动不再传 run_root", "hp",
        'run_root=new_run_root(str(out_dir), label)',
        'run_root=""',
        "**没有具体输入**: 驱动少传一个根, 行为上只是**不建布局**（不落候选、权限位保护"
        "零个产物）—— 今天没有任何行为断言覆盖「这个驱动传了根」, 拦住它的只有源码守卫 "
        "`test_the_real_machine_drivers_pass_a_run_root`。这正是本仓记过多次的形态: "
        "「声明 + 无生产调用点」在离线全绿时与「已接线」长得一样 (I82)",
        behavioral=False),
]

#: 2026-12-08：旧内层循环退役 —— 指向 cu 的变异行已删除（源文件不存在了，
#: 变异无法再施加）。同一张表里其余指向活文件的行保留。
