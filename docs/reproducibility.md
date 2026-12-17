# Reproducibility

Use Python 3.12+ and a fresh environment. Run the README quick start; the synthetic demo generates a small deterministic F32 shard and index, compares reconstructed bytes exactly, checks a reference matvec, and emits machine-readable metrics. The benchmark runs that workload repeatedly; elapsed time varies with machine and caching. No real-model downloads or external input are required.

The CPU tests exercise bounds, malformed metadata, integrity and resource cleanup. Build with python -m build and install the wheel in a second fresh environment, then run the tests against the installed package. Optional GPU adapters require separate compatible-device and framework validation.
