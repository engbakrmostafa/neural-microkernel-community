# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Bakr Mostafa
"""Opt-in GPU preflight; no subprocess on import."""
import subprocess
from .catalog import integer

def gpu_preflight(*, device=0, max_used_mib=2048):
    integer(device,0,255)
    integer(max_used_mib,0)
    result=subprocess.run(["nvidia-smi","-i",str(device),
                           "--query-gpu=memory.used,memory.total,temperature.gpu",
                           "--format=csv,noheader,nounits"],
                          capture_output=True,text=True,timeout=10,check=True,
                          creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
    lines=result.stdout.strip().splitlines()
    if len(lines)!=1:
        raise RuntimeError("unexpected GPU preflight response")
    try:
        used,total,temp=map(int,lines[0].split(","))
    except ValueError as exc:
        raise RuntimeError("invalid GPU preflight response") from exc
    if not 0<=used<=total or total<=0 or used>max_used_mib:
        raise RuntimeError("GPU busy or unavailable")
    return {"used_mib":used,"total_mib":total,"temperature_c":temp}
