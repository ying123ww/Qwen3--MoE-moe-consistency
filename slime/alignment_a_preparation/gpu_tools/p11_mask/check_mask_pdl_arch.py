"""Check architecture-gated mask launch on actual A100 tensors and dynamic graph inputs."""
import argparse
import json
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    import torch
    from sglang.kernels.ops.attention.dsv4 import mask_topk_ids
    from sglang.kernels.jit.utils import is_arch_support_pdl
    torch.cuda.set_device(0)
    if torch.cuda.get_device_capability(0)!=(8,0):raise RuntimeError('Validate this change on A100')
    assert not is_arch_support_pdl()
    checks=0
    for rows in (1,2,4,17):
        for topk in (1,8,32):
            for extra_stride in (0,3):
                storage=torch.empty((rows,topk+extra_stride),dtype=torch.int32,device='cuda')
                ids=storage[:,:topk];source=torch.arange(rows*topk,dtype=torch.int32,device='cuda').reshape(rows,topk)
                count=torch.empty(1,dtype=torch.int32,device='cuda')
                for valid in sorted({0,1,rows//2,rows}):
                    ids.copy_(source);count.fill_(valid);mask_topk_ids(ids,count)
                    expected=source.clone();expected[valid:]=-1
                    assert torch.equal(ids,expected);checks+=1
                ids.copy_(source);count.fill_(rows);graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):mask_topk_ids(ids,count)
                for valid in sorted({0,1,rows//2,rows}):
                    changed=source+checks;ids.copy_(changed);count.fill_(valid);graph.replay();torch.cuda.synchronize()
                    expected=changed.clone();expected[valid:]=-1
                    assert torch.equal(ids,expected);checks+=1
    result=dict(passed=True,checks=checks,capability=[8,0],pdl=False,
        scope='Rows1/2/4/17, topk1/8/32, contiguous/strided, zero/partial/full counts, changed graph inputs')
    args.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)


if __name__=='__main__':main()
