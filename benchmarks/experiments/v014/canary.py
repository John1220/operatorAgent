"""H04 installed DSH Softmax and independent historical Conv1d replay."""
import argparse
from pathlib import Path
import subprocess
import time
import uuid

from operator_agent.execute import gpu_lease
from benchmarks.experiments.v013.swiglu.launch import run as launch


def run(a):
    out = a.output.resolve()
    out.mkdir(parents=True)
    python = a.control.absolute()
    owner = uuid.uuid4().hex
    remote = '/data3/operator-work/canary-'+owner
    if a.regression:
        gpu_lease.acquire(out, owner=owner, host='h20', gpu_uuid=a.gpu, tool='conv1d',
                          deadline=time.time()+600)
        try:
            subprocess.run([python, '-I', '-m', 'operator_agent.repro.evaluate', '--case',
                a.regression/'regression', '--fix', a.regression/'submitted.py', '--backend','ssh',
                '--host','h20','--user','agentbox','--ssh-key',Path.home()/'.ssh/repro-agentbox',
                '--gpu',a.gpu,'--remote-python',a.python,'--timeout','180','--per-test-timeout','60',
                '--output',out/'conv.json','--quiet'], check=True,timeout=500)
        finally:
            gpu_lease.release(out, owner)
        return
    import shlex
    subprocess.run(['ssh','h20','mkdir -m700 '+remote+' && cd '+remote+' && '+
                    shlex.join([a.python,'-I','-m','venv','--system-site-packages','.venv'])+
                    ' && .venv/bin/python -V'], check=True,timeout=60)
    prompt = f"""在 H20 开发 FP16 softmax Triton kernel。先 operator_prepare，run_dir={out}/session/run，
request="H20 FP16 softmax", operator=softmax，precision=fp16，shapes=[[4096,4096]]，dsl=triton，hardware=h20，
required_caps=["real_device"]，min_speedup=1，host_budget={{"wall_clock_s":600,"max_verifications":4,
"max_model_calls":12,"max_output_tokens_per_call":8192,"total_output_token_reservations":98304}}。
接着 operator_context(phase="generate", backend="ssh")，据契约生成，调用 operator_verify，
backend="ssh",host="h20",work_dir="{remote}",persistent=true,timeout=240,candidate_origin="outer"。
完整 L2 正确后即使没有加速也必须提交同一源码 verification_purpose="final" 独立终评。
只用以上工具，简报实际成绩。"""
    launch(out, Path.home()/'.dsh/profiles/desktop/cordis.patch.yml', python=python, prompt=prompt,
           plugin_env=dict(OPERATOR_AGENT_INSTALLED_PY312='1', OPERATOR_AGENT_REQUIRED_GPU='2', OPERATOR_AGENT_REQUIRED_GPU_UUID=a.gpu,
                           OPERATOR_AGENT_REQUIRED_GPU_NAME='NVIDIA H20', REMOTE_WORK_DIR=remote))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--control', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--regression', type=Path)
    p.add_argument('--gpu', required=True)
    p.add_argument('--python', required=True)
    run(p.parse_args())
