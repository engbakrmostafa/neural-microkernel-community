# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Bakr Mostafa
import json
import struct
import pytest

@pytest.fixture
def make_shard(tmp_path):
    def build(meta=None, raw=None, index=None, prefix=None):
        raw=struct.pack("<8f",*range(8)) if raw is None else raw
        meta={"w":{"dtype":"F32","shape":[2,4],"data_offsets":[0,32]}} if meta is None else meta
        header=json.dumps(meta).encode() if not isinstance(meta,bytes) else meta
        (tmp_path/"data.safetensors").write_bytes((struct.pack("<Q",len(header)) if prefix is None else prefix)+header+raw)
        index={"weight_map":{"w":"data.safetensors"}} if index is None else index
        (tmp_path/"model.safetensors.index.json").write_text(json.dumps(index),encoding="utf-8")
        return tmp_path,raw
    return build
