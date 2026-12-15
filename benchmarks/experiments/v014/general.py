"""Installed general Operator Agent workflow on the six sealed SwiGLU dev inputs."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import uuid


def fixed(out, source, remote, recheck=False):
    from operator_agent.app.tool_calls import run_tool_call
    run = str(out/'session/run')
    budget = dict(wall_clock_s=1200, max_verifications=4, max_model_calls=12,
                  max_output_tokens_per_call=8192, total_output_token_reservations=98304)
    declaration = dict(request='qwen3-swiglu-bf16-v1', operator='swiglu', precision='bf16',
                       shapes=[[1,4096,6144]], dsl='triton', hardware='h20', min_speedup=1,
                       required_caps=['real_device'], host_budget=budget)
    def call(name, **kwargs):
        from operator_agent.app.mcp_server import _call_tool
        args = dict(run_dir=run, **kwargs)
        result = (run_tool_call('operator_verify', args) if name == 'verify'
                  else json.loads(_call_tool('operator_'+name,args)['content'][0]['text']))
        (out/(kwargs.get('verification_purpose',name)+'.json')).write_text(json.dumps(result))
        print(name, result.get('ok'), result.get('error'), str(result.get('detail'))[:180], flush=True)
        if not result.get('ok', True) or result.get('error'):
            raise RuntimeError(name)
        return result
    call('prepare', **declaration)
    call('context', phase='generate', backend='ssh')
    options = {'stop_after':'L2'} if recheck else {}
    code = source.read_text()
    for purpose in (('explore',) if recheck else ('explore','final')):
        call('verify', code=code, **options, candidate_origin='outer', backend='ssh', host='h20',
             work_dir=remote, persistent=True, timeout=420, verification_purpose=purpose)
        checks = sorted((out/'session/run').glob('verify-*.json'))
        if not checks or not json.loads(checks[-1].read_bytes())['levels']['L2']:
            raise RuntimeError('Incomplete L2')


def run(a):
    out = a.output.resolve()
    out.mkdir(parents=True)
    remote = '/data3/operator-work/general-'+uuid.uuid4().hex
    subprocess.run(['ssh','h20','mkdir -m700 '+remote+' && cd '+remote+' && '+
                    shlex.join([a.python,'-I','-m','venv','--system-site-packages','.venv'])+
                    ' && .venv/bin/python -V'], check=True, timeout=60)
    env = dict(OPERATOR_AGENT_INSTALLED_PY312='1', OPERATOR_AGENT_REQUIRED_GPU='2',
               OPERATOR_AGENT_REQUIRED_GPU_UUID=a.gpu, OPERATOR_AGENT_REQUIRED_GPU_NAME='NVIDIA H20',
               OPERATOR_AGENT_QWEN_CASES=str(a.cases.resolve()), OPERATOR_AGENT_WORKFLOW='host',
               REMOTE_WORK_DIR=remote)
    if a.recheck:
        import hashlib
        if not a.source:
            raise ValueError('A finalized candidate is required')
        from benchmarks.experiments.v014.audit import final_source, verified_candidate
        if a.source.resolve() != final_source(a.source.parent.parent).resolve():
            raise ValueError('Holdout requires the sealed final candidate')
        development = verified_candidate(a.source)['contract']['contract']['correctness_suite']
        seen = {row['inputs']['capture_sha256'] for row in development['cases']}
        manifest = json.loads((a.cases/'fresh.json').read_bytes())
        for n in (128,1024,4096):
            for phase in ('prefill','decode'):
                file = f'swiglu-{n}-{phase}.bf16'
                digest = hashlib.sha256((a.cases/file).read_bytes()).hexdigest()
                if digest in seen or digest != manifest[file]['sha256']:
                    raise ValueError('Holdout drift')
    if a.source:
        subprocess.run([a.control.absolute(), '-I', str(Path(__file__).resolve()), '--fixed',
                        str(out), str(a.source.resolve()), remote, str(int(a.recheck))], env={**os.environ, **env},
                       cwd=out, check=True, timeout=1250)
        return
    from benchmarks.experiments.v013.swiglu.launch import run as launch
    prompt = f"""在 H20 从零开发 Qwen3 SwiGLU Triton 核。必须先 operator_prepare，run_dir={out}/session/run，
request="qwen3-swiglu-bf16-v1", operator=swiglu, precision=bf16, shapes=[[1,4096,6144]], dsl=triton,
hardware=h20,required_caps=["real_device"],min_speedup=1,host_budget={{"wall_clock_s":1200,
"max_verifications":4,"max_model_calls":12,"max_output_tokens_per_call":8192,"total_output_token_reservations":98304}}。
然后 operator_context(phase="generate",backend="ssh")。kernel(gate, up) 输入同形连续 CUDA BF16
[1,M,6144]，M 为 1/128/1024/4096。单个 Triton 核，FP32 计算 SiLU，先舍入 BF16 再乘 up，结果 BF16。
提交完整源码到 operator_verify，每次明确 backend="ssh",host="h20",work_dir="{remote}",
persistent=true,timeout=420,candidate_origin="outer"。先 explore，完整 L2 通过后立即用完全相同源码
verification_purpose="final" 终评，即使性能未通过。只用以上工具，简报真实结果。"""
    launch(out,Path.home()/'.dsh/profiles/desktop/cordis.patch.yml',python=a.control.absolute(),
           prompt=prompt,plugin_env=env)


if __name__ == '__main__':
    import sys
    if sys.argv[1] == '--fixed':
        fixed(Path(sys.argv[2]),Path(sys.argv[3]),sys.argv[4],bool(int(sys.argv[5])))
    else:
        p = argparse.ArgumentParser()
        for key in ('output','cases','control','source'):
            p.add_argument('--'+key, type=Path, required=key!='source')
        p.add_argument('--recheck',action='store_true')
        p.add_argument('--gpu', required=True)
        p.add_argument('--python', required=True)
        run(p.parse_args())
