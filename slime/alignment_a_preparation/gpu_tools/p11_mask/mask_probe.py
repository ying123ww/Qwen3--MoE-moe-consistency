from pathlib import Path
import json
import torch
from sglang.kernels.ops.attention.dsv4 import mask_topk_ids
import os
if os.environ.get('P11_MASK_NO_PDL')=='1':
    from sglang.kernels.jit.utils import load_jit
    module=load_jit('p11_mask_topk_no_pdl',
        external_cuda_files=[str(Path(__file__).resolve().with_name('hash_topk_no_pdl.cuh'))],
        cuda_wrappers=[('run','MaskKernel::run')])
    mask_topk_ids=module.run

torch.cuda.set_device(0)
ids=torch.arange(32,dtype=torch.int32,device='cuda').reshape(4,8)
count=torch.tensor([2],dtype=torch.int32,device='cuda')
if os.environ.get('P11_MASK_PREWARM')=='1':
    mask_topk_ids(ids,count)
    torch.cuda.synchronize()
    ids.copy_(torch.arange(32,dtype=torch.int32,device='cuda').reshape(4,8))
torch.cuda.cudart().cudaProfilerStart()
mask_topk_ids(ids,count)
torch.cuda.synchronize()
torch.cuda.cudart().cudaProfilerStop()
actual=ids.cpu().tolist()
assert actual[:2]==[list(range(8)),list(range(8,16))]
assert actual[2:]==[[-1]*8,[-1]*8]
print(json.dumps(dict(passed=True,actual=actual,torch_cuda=torch.version.cuda)),flush=True)
