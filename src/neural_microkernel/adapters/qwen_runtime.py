# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Bakr Mostafa
"""Experimental layer/cache scheduling adapter for caller-owned local Qwen layers.

The caller supplies the model-specific layer construction and execution functions.
No model download, private defaults, global allocator change, or model-specific claims.
"""
from dataclasses import dataclass
from pathlib import Path
from ..catalog import integer
from ..safety import gpu_preflight

@dataclass(frozen=True)
class RuntimeLimits:
    max_layers: int
    max_cache_bytes: int
    max_steps: int

    def __post_init__(self):
        integer(self.max_layers,1)
        integer(self.max_cache_bytes,1)
        integer(self.max_steps,1)

class QwenLayerScheduler:
    def __init__(self, *, snapshot, results_dir, limits, layer_factory, layer_step,
                 cache_bytes, move_cache, device=0, preflight=True):
        self.snapshot=Path(snapshot).resolve(strict=True)
        if not self.snapshot.is_dir():
            raise ValueError("snapshot directory required")
        self.results_dir=Path(results_dir)
        self.limits=limits
        self.layer_factory=layer_factory
        self.layer_step=layer_step
        self.cache_bytes=cache_bytes
        self.move_cache=move_cache
        self.device=device
        if preflight:
            gpu_preflight(device=device)
        self.cache={}
        self.steps=0

    def run(self, hidden, *, layers):
        integer(layers,1,self.limits.max_layers)
        if self.steps>=self.limits.max_steps:
            raise ValueError("step limit reached")
        for index in range(layers):
            layer=self.layer_factory(self.snapshot,index)
            try:
                state=self.cache.pop(index,None)
                if state is not None:
                    state=self.move_cache(state,f"cuda:{self.device}")
                hidden,state=self.layer_step(layer,hidden,state)
                if state is not None:
                    size=integer(self.cache_bytes(state))
                    other=sum(integer(self.cache_bytes(v)) for v in self.cache.values())
                    if size+other>self.limits.max_cache_bytes:
                        raise ValueError("cache exceeds declared limit")
                    self.cache[index]=self.move_cache(state,"cpu")
                del state
            finally:
                del layer
        self.steps+=1
        return hidden

    def reset(self):
        self.cache.clear()
        self.steps=0

    def close(self):
        self.reset()
