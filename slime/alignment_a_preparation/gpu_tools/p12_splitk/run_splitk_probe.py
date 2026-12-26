import argparse
import fcntl
import json
import os
from pathlib import Path
import statistics
import sys
import time
sys.path.insert(0,str(Path.cwd()/'slime/alignment_a_preparation/gpu_tools'))
import residual_rms_performance as guard


def main():
    p=argparse.ArgumentParser();p.add_argument('--evidence',type=Path,required=True);p.add_argument('--run-id',required=True);p.add_argument('--tile-run',type=Path,required=True);args=p.parse_args()
    tile=json.loads((args.tile_run/'results.json').read_text())
    if not tile['complete'] or not any(x['component'] in ('qkv','output_projection') and x['small_grid']<108 for x in tile['rows']):raise RuntimeError('Low-grid prerequisite not proven')
    lock=open(guard.PROJECT/'.a-tmp/router-tile-performance.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if guard.gpu_pids():raise RuntimeError('Other GPU task active')
    run=guard.PREP/'gpu_runs'/args.run_id;run.mkdir(exist_ok=False)
    try:
        os.environ.update(guard.environment(run))
        import torch,triton
        from splitk_kernels import partial_gemm,combine_partials
        from sglang.srt.batch_invariant_ops.batch_invariant_ops import matmul_kernel_persistent
        torch.cuda.set_device(0);sms=torch.cuda.get_device_properties(0).multi_processor_count;results=[]
        files=sorted(x for x in args.evidence.glob('raw-size-*.pt') if '-router-' not in x.name)
        if len(files)!=16:raise RuntimeError('Expected16 raw BF16 QKV/O packets')
        for file in files:
            data=torch.load(file,map_location='cpu',weights_only=True);a=data['input'].cuda();b=data['weight'].cuda().t();expected=data['output'].cuda();m,k=a.shape;n=b.shape[1]
            if a.dtype!=torch.bfloat16 or m not in (2,4) or k!=2048 or n not in (2048,2560):raise RuntimeError('Unexpected raw shape')
            outputs={s:torch.empty_like(expected) for s in (1,2,4)};partials={s:torch.empty((s,m,n),device='cuda',dtype=torch.float32) for s in (2,4)}
            def compute(s):
                if s==1:
                    matmul_kernel_persistent[(min(sms,triton.cdiv(m,16)*triton.cdiv(n,64)),)](a,b,outputs[s],None,m,n,k,*a.stride(),*b.stride(),*outputs[s].stride(),BLOCK_SIZE_M=16,BLOCK_SIZE_N=64,BLOCK_SIZE_K=64,GROUP_SIZE_M=8,NUM_SMS=sms,A_LARGE=False,B_LARGE=False,C_LARGE=False,HAS_BIAS=False,num_stages=3,num_warps=4)
                else:
                    partial_gemm[(triton.cdiv(m,16)*triton.cdiv(n,64)*s,)](a,b,partials[s],m,n,k,*a.stride(),*b.stride(),SPLITS=s,num_stages=3,num_warps=4)
                    combine_partials[(triton.cdiv(m*n,256),)](partials[s],outputs[s],m,n,SPLITS=s,num_warps=4)
            checks={};graphs={}
            for s in (1,2,4):
                for _ in range(5):compute(s)
                torch.cuda.synchronize();mismatch=int((outputs[s].view(torch.int16)!=expected.view(torch.int16)).sum())
                checks[s]=dict(mismatches=mismatch,elements=expected.numel(),finite=bool(torch.isfinite(outputs[s]).all()),strict_alignment_accepted=mismatch==0)
                if s==1 and mismatch:raise RuntimeError('No-split reference mismatch')
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    for _ in range(100):compute(s)
                graphs[s]=graph
            timings={s:[] for s in graphs}
            for r in range(9):
                order=[1,2,4];order=order[r%3:]+order[:r%3]
                for s in order:
                    for _ in range(3):graphs[s].replay()
                    start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                    start.record();graphs[s].replay();end.record();end.synchronize();timings[s].append(start.elapsed_time(end)*1000/100)
            row=dict(file=str(file),rank=data['rank'],layer=data['layer'],capture_size=data['size'],component=data['component'],M=m,K=k,N=n,checks=checks,graph_us=timings,medians_us={s:statistics.median(v) for s,v in timings.items()},scope='Offline exploration only; FP32 partial sums change reduction order. Any bit mismatch rejects strict alignment; no model integration.')
            results.append(row);print(json.dumps(row),flush=True)
        rejected={s:sum(x['checks'][s]['mismatches'] for x in results)>0 for s in (2,4)}
        guard.save(run/'results.json',dict(complete=True,rows=results,strict_rejected=rejected,scope='Conditional offline exploration completed; rejected kernels stay local and never enter main'))
        guard.save(run/'state.json',dict(status='complete',pid=os.getpid(),time=time.time()))
    except BaseException as exc:
        guard.save(run/'state.json',dict(status='failed',error=str(exc),pid=os.getpid(),time=time.time()));raise


if __name__=='__main__':main()
