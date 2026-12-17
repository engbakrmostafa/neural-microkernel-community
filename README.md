# Neural Microkernel Community

Early-stage Python primitives for paging model weights under explicit allocation limits. The standard-library CPU core validates a safetensors index and shard headers, reads read-only memory-mapped weight windows, and supports exact chunk-backed storage with integrity checks. Row-window execution can perform a small F32 matrix-vector product without loading all weights. Experimental CUDA tile dequantization and Qwen layer scheduling adapters are optional; they are not a complete inference server.

## Quick start

Requires Python 3.12 or newer.

```sh
python -m pip install -e ".[dev]"
python -m pytest -q
python examples/synthetic_paging.py
python benchmarks/synthetic_window.py
```

The example creates its own deterministic synthetic weights in a temporary directory, verifies exact reconstruction and matrix-vector output, and prints logical bytes, largest explicit page, bytes returned and latency. It needs neither a GPU nor downloaded models.

Use `open_catalog(snapshot, backend="file", max_page=1048576)` as a context manager. The caller supplies a local directory containing a safetensors index and its referenced shards. For chunk-backed weights, select `backend="bounded"` and provide the page, chunk and workspace limits. See [architecture](docs/architecture.md) for the manifest format and [limitations](docs/limitations.md) for the exact scope of memory accounting.

For research adapters, install the `cuda` or `runtime` extra. The optional scheduler takes caller-provided layer factory, step and cache hooks; it does not download or instantiate an entire Qwen model. No GPU performance or compatibility claims are made.

## Author

Bakr Mostafa - [engbakrmostafa](https://github.com/engbakrmostafa).

## License

Apache-2.0; see [LICENSE](LICENSE) and [NOTICE](NOTICE). Copyright 2026 Bakr Mostafa.
