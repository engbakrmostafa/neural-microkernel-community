# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Bakr Mostafa
"""Research CUDA row tiles; explicit workspace limit is not a VRAM guarantee."""
from ..catalog import integer
from ..paging import row_windows

def dequant_tile(q, scales, *, block=128, max_workspace):
    import torch
    integer(block,1)
    rows,cols=q.shape
    if rows%block or cols%block or tuple(scales.shape)!=(rows//block,cols//block):
        raise ValueError("unaligned quantization tile or invalid scales")
    # Conservative explicit tensor temporary budget for float conversion and product.
    if 10*rows*cols+4*scales.numel()>integer(max_workspace,1):
        raise ValueError("tile exceeds decode workspace")
    qf=q.float().reshape(rows//block,block,cols//block,block)
    sf=scales.float().reshape(rows//block,cols//block).unsqueeze(1).unsqueeze(3)
    return (qf*sf).to(torch.bfloat16).reshape(rows,cols)

def paged_linear(catalog, name, x, *, rows_per_tile, max_workspace, scale_name=None, block=128):
    """Read weight rows, decode each tile and execute a synchronous CUDA linear."""
    import torch
    import torch.nn.functional as F
    t=catalog.meta(name)
    if len(t.shape)!=2 or x.ndim!=2 or not x.is_cuda or x.dtype!=torch.bfloat16:
        raise ValueError("rank-2 CUDA BF16 activation and weights required")
    rows,cols=t.shape
    if x.shape[1]!=cols or t.dtype not in ("BF16","F8_E4M3"):
        raise ValueError("incompatible input or weights")
    integer(rows_per_tile,1,min(rows,catalog.max_page//(t.size//rows)))
    output_bytes=x.shape[0]*rows*2
    budget=integer(max_workspace,1)-output_bytes
    if budget < 20*rows_per_tile*cols+2*x.shape[0]*rows_per_tile:
        raise ValueError("explicit workspace exceeded")
    scale_meta=None
    if t.dtype=="F8_E4M3":
        if not scale_name or rows%block or cols%block or rows_per_tile%block:
            raise ValueError("FP8 requires aligned tiles and scales")
        scale_meta=catalog.meta(scale_name)
        if scale_meta.dtype!="BF16" or scale_meta.shape!=(rows//block,cols//block):
            raise ValueError("invalid scales")
    with torch.no_grad():
        out=torch.empty((x.shape[0],rows),dtype=x.dtype,device=x.device)
        start=0
        for raw in row_windows(catalog,name,rows_per_tile):
            count=len(raw)//(t.size//rows)
            dtype=torch.bfloat16 if t.dtype=="BF16" else torch.float8_e4m3fn
            weight=torch.frombuffer(bytearray(raw),dtype=dtype).reshape(count,cols).to(x.device)
            if scale_meta is not None:
                sr=cols//block*2
                scale_raw=catalog.read(scale_name,start//block*sr,count//block*sr)
                scales=torch.frombuffer(bytearray(scale_raw),dtype=torch.bfloat16).reshape(count//block,cols//block).to(x.device)
                weight=dequant_tile(weight,scales,block=block,max_workspace=budget)
                del scales,scale_raw
            out[:,start:start+count]=F.linear(x,weight)
            torch.cuda.synchronize(x.device)
            start+=count
            del weight,raw
        return out
