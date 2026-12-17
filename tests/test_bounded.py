# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Bakr Mostafa
import hashlib
import json
import zlib
import pytest
from neural_microkernel import open_catalog, pages
from neural_microkernel.paging import dequantize_i8_tile
from neural_microkernel.adapters.qwen_runtime import QwenLayerScheduler,RuntimeLimits

def backing(root,codec="zlib",change=None):
    raw=bytes(range(24))
    chunks=[]
    contents=b""
    for i in range(0,len(raw),8):
        data=raw[i:i+8]
        enc=zlib.compress(data) if codec=="zlib" else data
        chunks.append({"offset":len(contents),"encoded_bytes":len(enc),"raw_bytes":len(data),
                       "codec":codec,"sha256":hashlib.sha256(data).hexdigest()})
        contents+=enc
    doc={"format":"nmk-chunks-v1","tensors":{"w":{"file":"backing.dat","dtype":"I8","shape":[6,4],"chunks":chunks}}}
    if change:
        change(doc,chunks)
    (root/"backing.dat").write_bytes(contents)
    (root/"manifest.json").write_text(json.dumps(doc),encoding="utf-8")
    return raw

def catalog(root,**kwargs):
    return open_catalog(root,backend="bounded",max_page=12,max_chunk=32,max_workspace=109,**kwargs)

@pytest.mark.parametrize("codec",["raw","zlib"])
def test_exact_backing(tmp_path,codec):
    raw=backing(tmp_path,codec)
    with catalog(tmp_path) as c:
        assert b"".join(pages(c,"w",12))==raw
        assert c.read("w",6,12)==raw[6:18]
        with pytest.raises(ValueError):
            c.read("w",0,13)
    (tmp_path/"backing.dat").unlink()

@pytest.mark.parametrize("key,value",[("offset",-1),("offset",999),("encoded_bytes",999),("raw_bytes",999),
                                      ("codec","unknown"),("sha256","bad")])
def test_invalid_chunk(tmp_path,key,value):
    backing(tmp_path,change=lambda doc,chunks:chunks[0].update({key:value}))
    with pytest.raises(ValueError):
        catalog(tmp_path)

def test_digest(tmp_path):
    backing(tmp_path,change=lambda doc,chunks:chunks[0].update(sha256="0"*64))
    with catalog(tmp_path) as c,pytest.raises(ValueError):
        c.read("w",0,8)

def test_decompression_limit(tmp_path):
    backing(tmp_path,change=lambda doc,chunks:chunks[0].update(raw_bytes=7))
    with pytest.raises(ValueError):
        catalog(tmp_path)
    backing(tmp_path)
    data=zlib.compress(b"x"*500)
    doc={"format":"nmk-chunks-v1","tensors":{"w":{"file":"backing.dat","dtype":"I8","shape":[8],
           "chunks":[{"offset":0,"encoded_bytes":len(data),"raw_bytes":8,"codec":"zlib","sha256":"0"*64}]}}}
    (tmp_path/"backing.dat").write_bytes(data)
    (tmp_path/"manifest.json").write_text(json.dumps(doc),encoding="utf-8")
    with catalog(tmp_path) as c,pytest.raises(ValueError):
        c.read("w",0,8)

def test_workspace_and_backend(tmp_path):
    backing(tmp_path)
    with pytest.raises(ValueError):
        open_catalog(tmp_path,backend="bounded",max_page=12,max_chunk=32,max_workspace=10)
    with pytest.raises(ValueError):
        open_catalog(tmp_path,backend="other")

def test_dequantization():
    import struct
    assert struct.unpack("<2f",dequantize_i8_tile(b"\x01\xff",0.5,max_output_bytes=8))==(0.5,-0.5)
    with pytest.raises(ValueError):
        dequantize_i8_tile(b"\x00",1,max_output_bytes=3)

def test_scheduler(tmp_path):
    moves=[]
    scheduler=QwenLayerScheduler(snapshot=tmp_path,results_dir=tmp_path,limits=RuntimeLimits(2,8,2),
            layer_factory=lambda p,i:i,layer_step=lambda l,h,s:(h+l+1,bytes(2)),
            cache_bytes=len,move_cache=lambda s,d:(moves.append(d) or s),preflight=False)
    assert scheduler.run(0,layers=2)==3
    assert scheduler.run(0,layers=2)==3
    assert moves.count("cpu")==4 and moves.count("cuda:0")==2
    with pytest.raises(ValueError):
        scheduler.run(0,layers=2)
    scheduler.close()
    assert scheduler.cache=={}
