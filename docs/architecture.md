# Architecture

A catalog separates logical tensor metadata from physical storage. The file backend parses a bounded JSON index and safetensors headers before mapping shards read-only. Offsets must match shape and dtype exactly; each shard's tensor ranges must cover its data region without overlap or holes. The supported scalar types are listed in catalog.DTYPES; dimensions must be positive and rank at most 16.

The paging layer reads byte and row windows from either backend. Each read is bounded by max_page. The F32 CPU reference streams rows into a bounded-length output vector. The optional CUDA adapter uses row tiles and blockwise scale multiplication for FP8, then dispatches linear operations; the optional layer scheduler loads one caller-supplied layer at a time and returns its context state to CPU via caller hooks.

## Chunk backing format

The community format nmk-chunks-v1 uses a manifest.json with object keys format and tensors. The tensors object maps tensor names to records containing dtype, shape, file (a local basename) and ordered chunks. Each chunk contains offset, encoded_bytes, raw_bytes, codec (raw or zlib), and sha256 (lowercase digest of exact decoded bytes). Chunks logically concatenate in order; their sum must equal tensor size. Physical ranges must fit the backing file and may not overlap within a tensor. Read requests decode only intersecting chunks, verify the digest, and return the requested byte range. The requested page plus conservative chunk-buffer budget must fit max_workspace. Files must be stable throughout catalog lifetime. The format is intentionally not compatible with the internal research backing format.
