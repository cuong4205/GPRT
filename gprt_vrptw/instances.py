from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True, slots=True)
class Customer:
    customer_id: int
    x: float
    y: float
    demand: float
    ready_time: float
    due_date: float
    service_time: float


@dataclass(frozen=True, slots=True)
class VRPTWInstance:
    name: str
    path: Path
    max_vehicles: int
    capacity: float
    customers: tuple[Customer, ...]
    sha256: str
    source: str
    _distance_matrix_cache: tuple[tuple[float, ...], ...] | None = field(
        default=None, init=False, repr=False, compare=False, hash=False
    )

    @property
    def depot(self) -> Customer:
        return self.customers[0]

    @property
    def customer_count(self) -> int:
        return len(self.customers) - 1

    def distance(self, from_id: int, to_id: int) -> float:
        matrix = self._distance_matrix_cache
        if matrix is None:
            matrix = _distance_matrix(self)
        if matrix is not None:
            return matrix[from_id][to_id]
        a = self.customers[from_id]
        b = self.customers[to_id]
        return math.hypot(a.x - b.x, a.y - b.y)


# Keep cached matrices within a bounded number of pair values. A standard
# instance with 100 customers needs about 10,000 entries; oversized instances use the
# original calculation instead of evicting the whole cache on every call.
_MAX_CACHED_DISTANCE_ENTRIES = 1_000_000
_DISTANCE_MATRICES: OrderedDict[
    int, tuple[VRPTWInstance, tuple[tuple[float, ...], ...], int]
] = OrderedDict()
_CACHED_DISTANCE_ENTRIES = 0


def _distance_matrix(
    instance: VRPTWInstance,
) -> tuple[tuple[float, ...], ...] | None:
    """Return a bounded, per-instance matrix of exact math.hypot distances."""
    global _CACHED_DISTANCE_ENTRIES

    key = id(instance)
    cached = _DISTANCE_MATRICES.get(key)
    if cached is not None and cached[0] is instance:
        _DISTANCE_MATRICES.move_to_end(key)
        return cached[1]

    customer_count = len(instance.customers)
    entry_count = customer_count * customer_count
    if entry_count > _MAX_CACHED_DISTANCE_ENTRIES:
        return None

    matrix = tuple(
        tuple(
            math.hypot(a.x - b.x, a.y - b.y)
            for b in instance.customers
        )
        for a in instance.customers
    )
    while (
        _DISTANCE_MATRICES
        and _CACHED_DISTANCE_ENTRIES + entry_count > _MAX_CACHED_DISTANCE_ENTRIES
    ):
        _, (
            evicted_instance,
            evicted_matrix,
            evicted_entries,
        ) = _DISTANCE_MATRICES.popitem(last=False)
        if evicted_instance._distance_matrix_cache is evicted_matrix:
            object.__setattr__(evicted_instance, "_distance_matrix_cache", None)
        _CACHED_DISTANCE_ENTRIES -= evicted_entries
    _DISTANCE_MATRICES[key] = (instance, matrix, entry_count)
    _CACHED_DISTANCE_ENTRIES += entry_count
    object.__setattr__(instance, "_distance_matrix_cache", matrix)
    return matrix
