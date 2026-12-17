# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Bakr Mostafa
"""Deterministic exact byte reconstruction and row-paged matvec."""
import json
from pathlib import Path
import struct
import tempfile
from dataclasses import asdict
from neural_microkernel import TensorCatalog, pages, matvec_f32, PageMetrics

def fixture(root, rows=8, cols=4):
    weights=[float((i%13)-6) for i in range(rows*cols)]
    raw=struct.pack("<"+"f"*len(weights),*weights)
    header=json.dumps({"weight":{"dtype":"F32","shape":[rows,cols],"data_offsets":[0,len(raw)]}}).encode()
    (root/"weights.safetensors").write_bytes(struct.pack("<Q",len(header))+header+raw)
    (root/"model.safetensors.index.json").write_text(json.dumps({"weight_map":{"weight":"weights.safetensors"}}),encoding="utf-8")
    return raw,weights

def run():
    with tempfile.TemporaryDirectory() as d:
        root=Path(d)
        rows,cols=8,4
        raw,weights=fixture(root,rows,cols)
        metric=PageMetrics()
        with TensorCatalog(root,max_page=32) as catalog:
            actual=b"".join(pages(catalog,"weight",32,metric))
            assert actual==raw
            vector=[1.,2.,3.,4.]
            expected=[sum(a*b for a,b in zip(weights[i:i+cols],vector)) for i in range(0,len(weights),cols)]
            computed=matvec_f32(catalog,"weight",vector,rows_per_page=2)
            assert computed==expected
        return {**asdict(metric),"exact_bytes":True,"matvec_exact":True}

if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True))
