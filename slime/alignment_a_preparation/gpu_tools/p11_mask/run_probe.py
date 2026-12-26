import fcntl
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import residual_rms_performance as guard
folder=Path(__file__).resolve().parent
run=guard.PREP/'gpu_runs'/sys.argv[1];run.mkdir(exist_ok=False)
lock=open(guard.PROJECT/'.a-tmp/router-tile-performance.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
if guard.gpu_pids():raise RuntimeError('Another GPU task is active')
env=guard.environment(run);env['PYTHONPATH']=str(guard.PREP/'gpu_tools')+':'+env.get('PYTHONPATH','')
env['FLASHINFER_WORKSPACE_BASE']=str(run/'flashinfer')
env['SGLANG_NCCL_SO_PATH']=str(guard.ENVROOT/'lib/python3.12/site-packages/nvidia/nccl/lib/libnccl.so.2')
if len(sys.argv)>3 and sys.argv[3]=='preload-cudart':
    runtime=guard.ENVROOT/'lib/python3.12/site-packages/nvidia/cuda_runtime/lib/libcudart.so.12'
    env['LD_PRELOAD']=str(runtime)
    env['LD_LIBRARY_PATH']=str(runtime.parent)+':'+env.get('LD_LIBRARY_PATH','')
if len(sys.argv)>3 and sys.argv[3]=='no-pdl':env['P11_MASK_NO_PDL']='1'
if len(sys.argv)>3 and sys.argv[3]=='prewarm':env['P11_MASK_PREWARM']='1'
tool=sys.argv[2]
command=[str(guard.PYTHON),str(folder/'mask_probe.py')]
if tool!='plain':
    command=[tool,'profile','--trace=cuda,nvtx','--sample=none','--cpuctxsw=none',
        '--cuda-event-trace=false','--capture-range=cudaProfilerApi','--capture-range-end=stop',
        '--kill=none','--force-overwrite=true','--output='+str(run/'mask'),*command]
with (run/'probe.log').open('w') as stream:
    result=subprocess.run(command,env=env,stdout=stream,stderr=subprocess.STDOUT,timeout=240)
(run/'result.json').write_text(json.dumps(dict(argv=command,returncode=result.returncode))+'\n')
print('MASK_PROBE_RETURN_CODE',result.returncode,flush=True)
if result.returncode:raise RuntimeError('Probe failed; see its log')
