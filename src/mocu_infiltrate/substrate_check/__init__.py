"""Public facade for Mo-Cu batch reconciliation, five-mode equivalence replay, and O(N) benchmarks."""

from .contracts import (
    BenchmarkReport,
    FiveModeReplayReport,
    ModeSnapshot,
    ReconcileReport,
)
from .service import SubstrateCheckService

__all__ = [
    "BenchmarkReport",
    "FiveModeReplayReport",
    "ModeSnapshot",
    "ReconcileReport",
    "SubstrateCheckService",
]
