# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Bakr Mostafa
"""Row-window execution with no whole-weight allocation."""
import struct
import time
from .catalog import integer
from .metrics import PageMetrics

def pages(catalog, name, page_bytes, metrics=None):
    t = catalog.meta(name)
    integer(page_bytes, 1, catalog.max_page)
    if metrics is None:
        metrics = PageMetrics()
    metrics.logical_bytes = t.size
    start = time.perf_counter()
    try:
        for offset in range(0, t.size, page_bytes):
            page = catalog.read(name, offset, min(page_bytes, t.size-offset))
            metrics.record(page)
            yield page
            del page
    finally:
        metrics.elapsed_seconds += time.perf_counter()-start

def row_windows(catalog, name, rows_per_page, metrics=None):
    t = catalog.meta(name)
    if len(t.shape) != 2:
        raise ValueError("rank-2 matrix required")
    rows, cols = t.shape
    row_bytes = t.size // rows
    integer(rows_per_page, 1, catalog.max_page // row_bytes)
    yield from pages(catalog, name, rows_per_page * row_bytes, metrics)

def matvec_f32(catalog, name, vector, *, rows_per_page=1, max_output_rows=4096, metrics=None):
    t = catalog.meta(name)
    if t.dtype != "F32" or len(t.shape) != 2:
        raise ValueError("rank-2 F32 weights required")
    rows, cols = t.shape
    integer(rows, 1, integer(max_output_rows, 1))
    if len(vector) != cols:
        raise ValueError("input width mismatch")
    result = []
    for window in row_windows(catalog, name, rows_per_page, metrics):
        for offset in range(0, len(window), 4*cols):
            result.append(sum(v*w[0] for v,w in zip(vector, struct.iter_unpack("<f", memoryview(window)[offset:offset+4*cols]))))
        del window
    return result

def dequantize_i8_tile(raw, scale, *, max_output_bytes):
    """Synthetic signed-byte reference tile; real FP8 is in the CUDA adapter."""
    integer(max_output_bytes, 1)
    if len(raw)*4 > max_output_bytes:
        raise ValueError("decoded tile exceeds limit")
    result = bytearray(len(raw)*4)
    for i, value in enumerate(raw):
        struct.pack_into("<f", result, i*4, (value if value < 128 else value-256)*scale)
    return result
