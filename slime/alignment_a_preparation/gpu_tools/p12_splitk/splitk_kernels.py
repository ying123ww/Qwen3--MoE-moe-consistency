"""Exploration only: changed FP32 reduction order, never implicitly selected."""
import triton
import triton.language as tl


@triton.jit
def partial_gemm(a,b,p,M:tl.constexpr,N:tl.constexpr,K:tl.constexpr,AM:tl.constexpr,AK:tl.constexpr,BKSTRIDE:tl.constexpr,BN:tl.constexpr,SPLITS:tl.constexpr,BM:tl.constexpr=16,BLOCK_N:tl.constexpr=64,BLOCK_K:tl.constexpr=64):
    tiles_n=tl.cdiv(N,BLOCK_N);tiles_m=tl.cdiv(M,BM)
    pid=tl.program_id(0);split=pid//(tiles_m*tiles_n);tile=pid%(tiles_m*tiles_n)
    rows=tile//tiles_n*BM+tl.arange(0,BM);cols=tile%tiles_n*BLOCK_N+tl.arange(0,BLOCK_N)
    ar=tl.where(rows<M,rows,0);bc=tl.where(cols<N,cols,0)
    acc=tl.zeros((BM,BLOCK_N),tl.float32)
    for i in range(K//BLOCK_K//SPLITS):
        ks=(split*(K//BLOCK_K//SPLITS)+i)*BLOCK_K+tl.arange(0,BLOCK_K)
        av=tl.load(a+ar[:,None]*AM+ks[None,:]*AK)
        bv=tl.load(b+ks[:,None]*BKSTRIDE+bc[None,:]*BN)
        acc=tl.dot(av,bv,acc)
    tl.store(p+split*M*N+rows[:,None]*N+cols[None,:],acc,(rows[:,None]<M)&(cols[None,:]<N))


@triton.jit
def combine_partials(p,out,M:tl.constexpr,N:tl.constexpr,SPLITS:tl.constexpr,BLOCK:tl.constexpr=256):
    offset=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK);mask=offset<M*N
    value=tl.load(p+offset,mask,0)
    for split in range(1,SPLITS):value=value+tl.load(p+split*M*N+offset,mask,0)
    tl.store(out+offset,value,mask)
