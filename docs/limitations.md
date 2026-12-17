# Limitations

This early-stage community release is not a full language-model runtime. No internal throughput, memory, model-size, adoption or accuracy claims are verified here. Optional CUDA/Qwen hooks are experimental and not validated end-to-end with a model or GPU by the CPU suite. Scheduler hooks may allocate memory outside its cache accounting; callers must keep their own limits.

A memory map reserves virtual address space, not a measured amount of resident RAM. Peak explicit page bytes is the largest returned page; it does not count retained caller copies, output vectors, Python metadata, page cache, mmap resident pages, OS memory, decompressor internals or GPU/framework allocations. The bounded backend also limits chunk lengths and a conservative workspace calculation (page and chunk buffers), not process RSS. Latency is wall-clock and the byte counter measures logical bytes returned, not physical storage I/O or compression amplification.

The checkpoint directory must not be concurrently modified, renamed or replaced. This is not a hostile multi-user filesystem sandbox. Do not use untrusted model-specific code. Only an explicit supported subset of safetensors and the community chunk format is accepted (no empty tensors or nested shard paths).
