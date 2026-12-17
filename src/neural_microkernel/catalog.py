# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Bakr Mostafa
"""Validated, read-only safetensors catalog. No deserialization of Python objects."""
from dataclasses import dataclass
import json
import mmap
import os
from pathlib import Path
import struct

DTYPES = {"BF16": 2, "F8_E4M3": 1, "F32": 4, "I64": 8, "I32": 4, "I8": 1}
MAX_INT = (1 << 63) - 1

def integer(value, minimum=0, maximum=MAX_INT):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError("invalid integer or limit exceeded")
    return value

def unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result

def parse_json(data):
    try:
        result = json.loads(data, object_pairs_hook=unique,
                            parse_constant=lambda _: (_ for _ in ()).throw(ValueError("constant")))
    except (UnicodeError, RecursionError, ValueError) as exc:
        raise ValueError("invalid JSON metadata") from exc
    if not isinstance(result, dict):
        raise ValueError("metadata must be an object")
    return result

def safe_path(root, name):
    if not isinstance(name, str) or not name or name in (".", ".."):
        raise ValueError("invalid shard name")
    if any(c in name for c in "/\\:\x00") or Path(name).name != name:
        raise ValueError("shard must be a local basename")
    p = root / name
    if p.is_symlink() or p.resolve().parent != root or not p.is_file():
        raise ValueError("unsafe or missing shard")
    return p

def tensor_size(dtype, shape):
    if not isinstance(dtype, str) or dtype not in DTYPES:
        raise ValueError("unsupported dtype")
    if not isinstance(shape, list) or len(shape) > 16:
        raise ValueError("invalid shape")
    size = DTYPES[dtype]
    for dim in shape:
        integer(dim, 1)
        if dim > MAX_INT // size:
            raise ValueError("shape overflow")
        size *= dim
    return size

@dataclass(frozen=True)
class Tensor:
    dtype: str
    shape: tuple
    size: int
    shard: str
    start: int

class TensorCatalog:
    def __init__(self, root, *, max_header=8*1024*1024, max_page=1024*1024, max_shards=256):
        self.root = Path(root).resolve(strict=True)
        self.max_page = integer(max_page, 1)
        integer(max_header, 1)
        integer(max_shards, 1)
        self._files, self._maps, self._tensors = {}, {}, {}
        self.closed = False
        try:
            index = safe_path(self.root, "model.safetensors.index.json")
            with index.open("rb") as handle:
                data = handle.read(max_header + 1)
            if len(data) > max_header:
                raise ValueError("oversize index")
            mapping = parse_json(data).get("weight_map")
            if not isinstance(mapping, dict) or not mapping or not all(isinstance(v,str) for v in mapping.values()):
                raise ValueError("invalid weight map")
            shards = set(mapping.values())
            if len(shards) > max_shards:
                raise ValueError("too many shards")
            for shard in sorted(shards):
                f = safe_path(self.root, shard).open("rb")
                self._files[shard] = f
                length = os.fstat(f.fileno()).st_size
                prefix = f.read(8)
                if len(prefix) != 8:
                    raise ValueError("truncated prefix")
                h = struct.unpack("<Q", prefix)[0]
                if not 0 < h <= min(max_header, length-8):
                    raise ValueError("invalid header length")
                header = parse_json(f.read(h))
                end = length - 8 - h
                ranges = []
                for name, meta in header.items():
                    if name == "__metadata__":
                        continue
                    if not isinstance(meta, dict) or mapping.get(name) != shard:
                        raise ValueError("index/header mismatch")
                    dtype, shape = meta.get("dtype"), meta.get("shape")
                    size = tensor_size(dtype, shape)
                    offsets = meta.get("data_offsets")
                    if not isinstance(offsets, list) or len(offsets) != 2:
                        raise ValueError("invalid offsets")
                    lo, hi = (integer(v, 0, end) for v in offsets)
                    if hi-lo != size:
                        raise ValueError("offset/shape mismatch")
                    ranges.append((lo, hi))
                    self._tensors[name] = Tensor(dtype, tuple(shape), size, shard, 8+h+lo)
                cursor = 0
                for lo, hi in sorted(ranges):
                    if lo != cursor:
                        raise ValueError("overlapping or gapped data")
                    cursor = hi
                if cursor != end:
                    raise ValueError("unindexed bytes")
                self._maps[shard] = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            if set(self._tensors) != set(mapping):
                raise ValueError("missing indexed tensor")
        except BaseException:
            self.close()
            raise

    @property
    def names(self):
        return tuple(self._tensors)

    def meta(self, name):
        if self.closed:
            raise RuntimeError("catalog closed")
        return self._tensors[name]

    def read(self, name, offset, count):
        t = self.meta(name)
        integer(offset, 0, t.size)
        integer(count, 0, min(t.size-offset, self.max_page))
        return self._maps[t.shard][t.start+offset:t.start+offset+count]

    def close(self):
        if not self.closed:
            for mm in self._maps.values():
                mm.close()
            for f in self._files.values():
                f.close()
            self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
