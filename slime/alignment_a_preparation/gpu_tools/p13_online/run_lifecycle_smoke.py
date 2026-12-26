import argparse
import hashlib
import fcntl
import json
import os
from pathlib import Path
import signal
import socket
import sys
import time
import tempfile
sys.path.insert(0,str(Path.cwd()/'slime/alignment_a_preparation/gpu_tools'))
import residual_rms_performance as guard
from resource_preflight import snapshot,validate
from run_fixed_capacity_pipeline import full_proof


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run-id',required=True);parser.add_argument('--timing-run',type=Path,required=True);args=parser.parse_args()
    if socket.gethostname()!='ai_hgx_03':raise RuntimeError('Use ai_hgx_03')
    timing=json.loads((args.timing_run/'results.json').read_text())
    if not timing['complete']:raise RuntimeError('Timing prerequisite missing')
    run=guard.PREP/'gpu_runs'/args.run_id;run.mkdir(exist_ok=False)
    lock=open(guard.PROJECT/'.a-tmp/router-tile-performance.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    signal.signal(signal.SIGTERM,guard.interrupted);signal.signal(signal.SIGINT,guard.interrupted)
    try:
        if guard.gpu_pids():raise RuntimeError('Other GPU task active')
        resources=snapshot(str(guard.PROJECT/'.a-tmp'));validate(resources,512,20)
        group=[Path(x['path']) for x in resources['cgroups'] if Path(x['path']).name.startswith('job_') and 'memory' in x['path']]
        if len(group)!=1:raise RuntimeError('Memory cgroup missing')
        env=guard.environment(run);short_tmp=tempfile.mkdtemp(prefix='p13_',dir='/tmp')
        env.update({key:short_tmp for key in ('TMPDIR','TMP','TEMP')});guard.save(run/'short-temp.json',dict(path=short_tmp,reason='AF_UNIX TensorIPC requires short paths'))
        folder=Path(__file__).parent.resolve()
        env['PYTHONPATH']=str(folder)+':'+str(guard.PREP/'gpu_tools')+':'+env.get('PYTHONPATH','')
        env['SGLANG_MEMORY_SAVER_CUDA_GRAPH']='0';nccl=guard.ENVROOT/'lib/python3.12/site-packages/nvidia/nccl/lib/libnccl.so.2';env['SGLANG_NCCL_SO_PATH']=str(nccl);env['LD_LIBRARY_PATH']=str(nccl.parent)+':'+env.get('LD_LIBRARY_PATH','')
        sources=sorted(folder.glob('*.py'))+sorted((guard.PREP/'gpu_tools').glob('*.py'))
        hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
        guard.save(run/'manifest.json',dict(variant=timing['winner'],source_sha256=hashes,scope='Synthetic lifecycle complement, not real RL',restore_keepalive=False))
        guard.command(run,'lifecycle',[str(guard.PYTHON),str(folder/'lifecycle_smoke.py'),'--run',str(run),'--variant',timing['winner']],env,group[0]/'memory.usage_in_bytes',timeout=2400)
        full_proof(run)
        summaries=[json.loads(x.read_text()) for x in (run/'lifecycle').glob('summary-rank-*.json')]
        if {x['rank'] for x in summaries}!=set(range(8)):raise RuntimeError('Incomplete lifecycle ranks')
        if any(x['counts'].get('replacement_replay_rejected',0)!=1 or x['counts'].get('release',0)!=1 or x['counts'].get('resume',0)!=2 for x in summaries):raise RuntimeError('Lifecycle mechanisms not covered')
        assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in hashes.items())
        guard.save(run/'state.json',dict(status='complete',pid=os.getpid(),time=time.time(),scope='Synthetic mechanism complement only; realP13pending'))
    except BaseException as exc:
        guard.save(run/'state.json',dict(status='failed',error=str(exc),pid=os.getpid(),time=time.time()));raise
    finally:guard.stop_worker();print('P13_SMOKE_GPU_PIDS='+guard.gpu_pids(),flush=True)


if __name__=='__main__':main()
