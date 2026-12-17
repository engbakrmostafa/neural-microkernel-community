# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Bakr Mostafa
"""Exact chunk-backed tensors with validated raw or zlib frames."""
import hashlib
import os
from pathlib import Path
import re
import zlib
from .catalog import Tensor, integer, parse_json, safe_path, tensor_size

def digest(data):
    return hashlib.sha256(data).hexdigest()

class BoundedCatalog:
    def __init__(self, root, *, max_page, max_chunk, max_workspace, manifest="manifest.json",
                 max_header=8*1024*1024, max_shards=256):
        self.root = Path(root).resolve(strict=True)
        self.max_page = integer(max_page, 1)
        self.max_chunk = integer(max_chunk, 1)
        self.max_workspace = integer(max_workspace, 1)
        if max_page + 3*max_chunk > max_workspace:
            raise ValueError("workspace smaller than page plus decode buffers")
        self._files, self._tensors, self._chunks = {}, {}, {}
        self.closed = False
        try:
            with safe_path(self.root, manifest).open("rb") as f:
                data = f.read(integer(max_header,1,64*1024*1024)+1)
            if len(data) > max_header:
                raise ValueError("manifest exceeds limit")
            doc = parse_json(data)
            if doc.get("format") != "nmk-chunks-v1" or not isinstance(doc.get("tensors"),dict):
                raise ValueError("invalid manifest format")
            for name, rec in doc["tensors"].items():
                if not isinstance(rec,dict):
                    raise ValueError("invalid tensor")
                dtype, shape, shard = rec.get("dtype"),rec.get("shape"),rec.get("file")
                size = tensor_size(dtype,shape)
                if not isinstance(shard,str):
                    raise ValueError("invalid shard")
                if shard not in self._files:
                    if len(self._files) >= integer(max_shards,1):
                        raise ValueError("too many shards")
                    self._files[shard] = safe_path(self.root,shard).open("rb")
                f = self._files[shard]
                length = os.fstat(f.fileno()).st_size
                chunks = rec.get("chunks")
                if not isinstance(chunks,list) or not chunks:
                    raise ValueError("missing chunks")
                cursor = 0
                physical = []
                validated = []
                for c in chunks:
                    if not isinstance(c,dict):
                        raise ValueError("invalid chunk")
                    offset = integer(c.get("offset"),0,length)
                    enc = integer(c.get("encoded_bytes"),1,min(max_chunk,length-offset))
                    raw = integer(c.get("raw_bytes"),1,min(max_chunk,size-cursor))
                    codec = c.get("codec")
                    sha = c.get("sha256")
                    if codec not in ("raw","zlib") or (codec=="raw" and enc!=raw):
                        raise ValueError("invalid codec")
                    if not isinstance(sha,str) or not re.fullmatch("[0-9a-f]{64}",sha):
                        raise ValueError("invalid digest")
                    physical.append((offset,offset+enc))
                    validated.append((cursor,offset,enc,raw,codec,sha))
                    cursor += raw
                if cursor != size:
                    raise ValueError("incomplete tensor")
                if any(a[1]>b[0] for a,b in zip(sorted(physical),sorted(physical)[1:])):
                    raise ValueError("overlapping chunks")
                self._tensors[name]=Tensor(dtype,tuple(shape),size,shard,0)
                self._chunks[name]=validated
        except BaseException:
            self.close()
            raise

    @property
    def names(self):
        return tuple(self._tensors)

    def meta(self,name):
        if self.closed:
            raise RuntimeError("catalog closed")
        return self._tensors[name]

    def read(self,name,offset,count):
        t=self.meta(name)
        integer(offset,0,t.size)
        integer(count,0,min(t.size-offset,self.max_page))
        result=bytearray(count)
        f=self._files[t.shard]
        for start,pos,enc,raw,codec,sha in self._chunks[name]:
            lo,hi=max(start,offset),min(start+raw,offset+count)
            if lo>=hi:
                continue
            f.seek(pos)
            encoded=f.read(enc)
            if len(encoded)!=enc:
                raise ValueError("short backing read")
            if codec=="zlib":
                decoder=zlib.decompressobj()
                decoded=decoder.decompress(encoded,raw+1)
                if not decoder.eof or decoder.unused_data or decoder.unconsumed_tail:
                    raise ValueError("invalid compressed frame")
            else:
                decoded=encoded
            if len(decoded)!=raw or digest(decoded)!=sha:
                raise ValueError("chunk integrity failure")
            result[lo-offset:hi-offset]=memoryview(decoded)[lo-start:hi-start]
            del decoded,encoded
        return result

    def close(self):
        if not self.closed:
            for f in self._files.values():
                f.close()
            self.closed=True

    def __enter__(self):
        return self

    def __exit__(self,*_):
        self.close()
