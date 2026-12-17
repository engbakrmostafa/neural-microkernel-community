# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Bakr Mostafa
"""Neural Microkernel community primitives (standard-library CPU core)."""
from .catalog import TensorCatalog
from .bounded import BoundedCatalog
from .backends import open_catalog
from .paging import pages, row_windows, matvec_f32
from .metrics import PageMetrics

__version__ = "0.1.0"
__all__ = ["TensorCatalog","BoundedCatalog","open_catalog","pages","row_windows","matvec_f32","PageMetrics"]
