# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Bakr Mostafa
from .catalog import TensorCatalog
from .bounded import BoundedCatalog

def open_catalog(root, *, backend="file", **limits):
    """Explicit backend selection without global monkey-patching."""
    if backend == "file":
        return TensorCatalog(root, **limits)
    if backend == "bounded":
        return BoundedCatalog(root, **limits)
    raise ValueError("unknown backend")
