# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Bakr Mostafa
from dataclasses import dataclass

@dataclass
class PageMetrics:
    logical_bytes: int = 0
    bytes_read: int = 0
    peak_explicit_page_bytes: int = 0
    pages: int = 0
    elapsed_seconds: float = 0.0

    def record(self, data):
        n = len(data)
        self.bytes_read += n
        self.peak_explicit_page_bytes = max(self.peak_explicit_page_bytes, n)
        self.pages += 1
