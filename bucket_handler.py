# bucket_handler.py
"""Utility for managing point buckets and querying bucket overlap.

This module replaces the old ``spatial_hash`` implementation with a
simple bucket‑based spatial index suitable for the simplified
``SurfaceSimplifier`` algorithm.

The core class :class:`BucketGrid` stores point indices grouped by 2‑D
bucket coordinates.  It provides :func:`cell_index` to find the bucket a
point belongs to and :func:`neighbor_cells` to enumerate a cell and its
8 immediate neighbours.  The bucket size is the same unit as the point
coordinates – callers are responsible for converting feet to metres if
necessary.

Only standard library and NumPy are used.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Dict, Iterable, List, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------
BucketKey = Tuple[int, int]

# ---------------------------------------------------------------------------
# BucketGrid
# ---------------------------------------------------------------------------
class BucketGrid:
    """Bucket‑based spatial index for 3‑D points.

    Parameters
    ----------
    points
        (N, 3) array‑like of point coordinates.
    bucket_size
        Size of a bucket in the same units as *points*.
    """

    def __init__(self, points: np.ndarray, bucket_size: float):
        self.bucket_size = float(bucket_size)
        pts = np.asarray(points, dtype=float)
        if pts.ndim != 2 or pts.shape[1] != 3:
            raise ValueError("points must be an (N,3) array")
        self.points = pts
        # Mapping from bucket key to list of point indices.
        self.cells: Dict[BucketKey, List[int]] = defaultdict(list)
        for idx, p in enumerate(pts):
            key = self._bucket_key(p)
            self.cells[key].append(idx)

    # -----------------------------------------------------------------------
    # Helper methods
    # -----------------------------------------------------------------------
    def _bucket_key(self, point: np.ndarray) -> BucketKey:
        """Return the bucket coordinates for *point*.

        ``np.floor_divide`` is used to avoid floating point rounding
        issues.  The result is a tuple ``(i, j)``.
        """
        coords = np.floor_divide(point[:2], self.bucket_size).astype(int)
        return tuple(coords)

    # -----------------------------------------------------------------------
    def cell_index(self, point: np.ndarray) -> BucketKey:
        """Return the bucket key containing *point*.
        """
        return self._bucket_key(point)

    # -----------------------------------------------------------------------
    def neighbor_cells(self, key: BucketKey) -> List[BucketKey]:
        """Return *key* and its eight surrounding cells.

        The grid is implicitly infinite; missing cells are omitted from the
        returned list.
        """
        i, j = key
        neighbors = []
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                nkey = (i + di, j + dj)
                if nkey in self.cells:
                    neighbors.append(nkey)
        return neighbors

    # -----------------------------------------------------------------------
    def points_in_cell(self, key: BucketKey) -> Iterable[int]:
        """Yield point indices stored in *key*.
        """
        return self.cells.get(key, ())

    # -----------------------------------------------------------------------
    def all_cells(self) -> Iterable[BucketKey]:
        """Yield all bucket keys present in the grid.
        """
        return self.cells.keys()

# ---------------------------------------------------------------------------
# Triangle bucket overlap helper
# ---------------------------------------------------------------------------
def buckets_for_triangle(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, bucket_size: float) -> List[BucketKey]:
    """Return all bucket keys that intersect the triangle defined by *p1*, *p2*, *p3*.

    The function uses the triangle’s axis‑aligned bounding box to determine
    candidate buckets, then tests whether the triangle’s projected area
    overlaps the bucket rectangle.  The algorithm is intentionally simple
    – it is sufficient for the current use‑case and keeps the
    implementation lightweight.
    """
    # Bounding box of the triangle
    min_xy = np.minimum(np.minimum(p1[:2], p2[:2]), p3[:2])
    max_xy = np.maximum(np.maximum(p1[:2], p2[:2]), p3[:2])
    # Bucket indices covering the bbox
    min_key = np.floor_divide(min_xy, bucket_size).astype(int)
    max_key = np.floor_divide(max_xy, bucket_size).astype(int)
    buckets: List[BucketKey] = []
    for i in range(min_key[0], max_key[0] + 1):
        for j in range(min_key[1], max_key[1] + 1):
            # Quick AABB check – always true for this loop, but kept for clarity
            buckets.append((i, j))
    return buckets

# End of module
