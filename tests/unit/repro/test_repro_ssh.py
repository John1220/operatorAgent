import shlex
import subprocess
import sys

import pytest

from operator_agent.repro.infra import gpu, remote


def run_transport(scratch, **overrides):
    options = dict(command="repro_observe.py --dir .", fetch_names=("observation.json",),
                   backend="ssh", host="example.invalid", remote_root="/tmp/repro",
                   remote_python="/opt/python env/bin/python", timeout=10)
    return remote.run(scratch, **{**options, **overrides})


@pytest.mark.parametrize("overrides", [
    {"host": "-V"},
    {"user": "user@host"},
    {"port": 0},
    {"remote_root": "/tmp/../repro"},
    {"fetch_names": ("../result.json",)},
    {"env": {"not a variable": "x"}},
])
def test_invalid_transport_arguments_fail_before_connecting(tmp_path, monkeypatch, overrides):
    def run(*args, **kwargs):
        pytest.fail("invalid configuration reached a subprocess")

    monkeypatch.setattr(remote.subprocess, "run", run)
    assert run_transport(tmp_path, **overrides)["status"] == "infra"


def test_transport_caps_all_phases_and_preserves_quoted_arguments(tmp_path, monkeypatch):
    clock = 100.0
    calls = []

    def run(argv, *, timeout, **kwargs):
        nonlocal clock
        clock += 0.5
        calls.append((argv, timeout))
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr(remote, "monotonic", lambda: clock)
    monkeypatch.setattr(remote.subprocess, "run", run)

    receipt = run_transport(tmp_path, host="2001:db8::1", user="operator", deadline=104,
                            env={"PYTHONPATH": "/opt/custom env"})

    assert receipt["status"] == "ok"
    assert receipt["identity"]["scratch_removed"] is True
    assert [argv[0] for argv, _ in calls] == ["ssh", "scp", "ssh", "scp", "ssh"]
    assert [timeout for _, timeout in calls] == pytest.approx([3.6, 3.1, 2.6, 2.1, 2.0])
    assert calls[0][0][-2] == "operator@2001:db8::1"
    assert calls[1][0][-1].startswith("operator@[2001:db8::1]:/tmp/repro/")
    command = shlex.split(calls[2][0][-1])
    scratch = receipt["identity"]["remote_dir"]
    assert command[3:5] == [f"TRITON_CACHE_DIR={scratch}/triton-cache",
                            f"CUDA_CACHE_PATH={scratch}/cuda-cache"]
    assert command[5:8] == ["PYTHONPATH=/opt/custom env", "/opt/python env/bin/python", "-c"]
    assert command[-3:] == ["repro_observe.py", "--dir", "."]


def test_timeout_leaves_only_bounded_scratch_cleanup(tmp_path, monkeypatch):
    clock = 100.0
    calls = []

    def run(argv, *, timeout, **kwargs):
        nonlocal clock
        calls.append((argv, timeout))
        if argv[0] == "scp":
            clock += timeout
            raise subprocess.TimeoutExpired(argv, timeout)
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr(remote, "monotonic", lambda: clock)
    monkeypatch.setattr(remote.subprocess, "run", run)

    receipt = run_transport(tmp_path, timeout=2)

    assert receipt["status"] == "infra"
    assert receipt["identity"]["scratch_removed"] is True
    assert [argv[0] for argv, _ in calls] == ["ssh", "scp", "ssh"]
    assert calls[-1][0][-1].startswith("rm -rf -- /tmp/repro/operator-repro-")
    assert calls[-1][1] == pytest.approx(0.2)


def test_expired_deadline_does_not_probe_gpu(monkeypatch):
    def shell(*args, **kwargs):
        pytest.fail("expired deadline reached GPU probe")

    monkeypatch.setattr(remote, "monotonic", lambda: 100.0)
    monkeypatch.setattr(remote, "shell", shell)
    assert gpu.resolve(None, backend="ssh", host="example.invalid", deadline=100) == (
        None, "unavailable")


def test_runner_enforces_timeout_even_without_an_ssh_client(tmp_path):
    script = tmp_path / "test_repro.py"
    script.write_text("import time\ntime.sleep(10)\n", encoding="utf-8")
    result = subprocess.run([sys.executable, "-c", remote._TIMED_RUNNER, "0.1", str(script)],
                            capture_output=True, timeout=4)
    assert result.returncode == 124


def test_a_bare_uuid_is_pinned_in_the_form_cuda_understands():
    """CUDA 把裸 uuid 当**序号**解析：`0c16a8be-…` 悄悄变成 device 0，且不报错。

    实测（2026-12-10，H20）：`CUDA_VISIBLE_DEVICES=0c16a8be-…` 落到 0 号卡
    （`GPU-e4f8f9cd-…`）；`CUDA_VISIBLE_DEVICES=GPU-0c16a8be-…` 才落到指定的那张。
    回执里 torch 报的正是裸 uuid —— 从回执继承卡片时必须过这一道。
    """
    uuid = "0c16a8be-9d4a-61fc-e703-0c659f2544d4"
    assert gpu.pin_value(uuid) == "GPU-" + uuid
    assert gpu.pin_value("GPU-" + uuid) == "GPU-" + uuid
    assert gpu.pin_value("5") == "5"
    assert gpu.pin_value("none") == "none"
    assert gpu.resolve(uuid, backend="ssh", host="example.invalid") == ("GPU-" + uuid, "explicit")


def test_the_auto_picked_card_is_pinned_too(monkeypatch):
    """自动挑出来的那张也要过 `pin_value`。

    nvidia-smi 报的是**裸** uuid，而 CUDA 把裸 uuid 当序号解析（`0c16a8be-…` → device 0，
    不报错）。不钉这一道，「挑了空闲最多的一张」会变成「安静地跑在 0 号卡上」——
    选卡与用卡对不上，而回执看着一切正常。
    """
    uuid = "0c16a8be-9d4a-61fc-e703-0c659f2544d4"
    monkeypatch.setattr(gpu, "pick", lambda *a, **k: {"index": 5, "uuid": uuid,
                                                      "total_mib": 96000, "used_mib": 0,
                                                      "util": 0, "free_mib": 96000})
    assert gpu.resolve(None, backend="ssh", host="example.invalid") == ("GPU-" + uuid, "auto")
