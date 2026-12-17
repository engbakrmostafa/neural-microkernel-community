# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Bakr Mostafa
import struct
import sys
import subprocess
import pytest
from neural_microkernel import TensorCatalog,PageMetrics,pages,matvec_f32

def test_import_without_optional_modules():
    subprocess.run([sys.executable,"-c","import sys; import neural_microkernel; assert 'torch' not in sys.modules; assert 'transformers' not in sys.modules"],check=True)

def test_exact_paging_and_cleanup(make_shard):
    root,raw=make_shard()
    m=PageMetrics()
    with TensorCatalog(root,max_page=16) as c:
        assert b"".join(pages(c,"w",16,m))==raw
        assert m.logical_bytes==m.bytes_read==32
        assert m.peak_explicit_page_bytes==16 and m.pages==2
        assert matvec_f32(c,"w",[1,1,1,1])==[6,22]
    assert c.closed
    c.close()
    with pytest.raises(RuntimeError):
        c.meta("w")
    (root/"data.safetensors").unlink()

@pytest.mark.parametrize("dtype,shape,offset",[
    ("X",[2,4],[0,32]),("F32",[2,-4],[0,32]),("F32",[2,True],[0,32]),
    ("F32",[2**62,4],[0,32]),("F32",[2,4],[1,33]),("F32",[2,4],[0,31]),
    ("F32",[2,4],[-1,31]),("F32",[2,4],[0,True]),("F32",[2,4],[0]),
    ("F32","2,4",[0,32]),("F32",[0,4],[0,32])
])
def test_malicious_metadata(make_shard,dtype,shape,offset):
    root,_=make_shard({"w":{"dtype":dtype,"shape":shape,"data_offsets":offset}})
    with pytest.raises(ValueError):
        TensorCatalog(root)
    (root/"data.safetensors").unlink()

@pytest.mark.parametrize("prefix",[b"",b"x",struct.pack("<Q",0),struct.pack("<Q",2**64-1)])
def test_bad_prefix(make_shard,prefix):
    root,_=make_shard(prefix=prefix)
    with pytest.raises(ValueError):
        TensorCatalog(root)

def test_duplicate_json(make_shard):
    root,_=make_shard(b'{"w":{},"w":{}}')
    with pytest.raises(ValueError):
        TensorCatalog(root)

@pytest.mark.parametrize("name",["../data.safetensors","..\\data.safetensors","C:data.safetensors","/data.safetensors","bad"])
def test_bad_shard(make_shard,name):
    root,_=make_shard(index={"weight_map":{"w":name}})
    with pytest.raises(ValueError):
        TensorCatalog(root)

def test_symlink(make_shard,tmp_path):
    root,_=make_shard()
    link=root/"link.safetensors"
    try:
        link.symlink_to(root/"data.safetensors")
    except OSError:
        pytest.skip("platform disallows symlink creation")
    root,_=make_shard(index={"weight_map":{"w":"link.safetensors"}})
    with pytest.raises(ValueError):
        TensorCatalog(root)

def test_limits(make_shard):
    root,_=make_shard()
    with pytest.raises(ValueError):
        TensorCatalog(root,max_header=8)
    with TensorCatalog(root,max_page=16) as c:
        for offset,count in [(0,17),(33,0),(31,2),(-1,1),(0,-1),(False,1)]:
            with pytest.raises(ValueError):
                c.read("w",offset,count)
        with pytest.raises(ValueError):
            matvec_f32(c,"w",[1]*4,rows_per_page=2)
        with pytest.raises(ValueError):
            matvec_f32(c,"w",[1]*4,max_output_rows=1)
