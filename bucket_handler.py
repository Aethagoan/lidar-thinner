# bucket_handler.py
"""Utility for managing point buckets and querying bucket overlap.

This module replaces the old ``spatial_hash`` implementation and the
previously separate ``bucket_loader`` module.  It provides a bucket‑based
spatial index (:class:`BucketGrid`) and the helper functions used by
``simplifier`` to load LAS/LAZ data in chunks, bucket the points, and
re‑load them into memory.

Only standard library and NumPy are used.
"""

from __future__ import annotations

import logging
import json
import tempfile
from pathlib import Path
from collections import defaultdict
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pdal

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
    bucket_size
        Size of a bucket in the same units as *points*.
    """

    # unfinished! please make this so that we don't need a cellsize thing. We just want to pass a bucket size and pass the bounds/size of the data, then this will construct the right structure by making enough buckets by calculating how many buckets cover the whole area, creates the grid. Loading happens separately, meaning we should have functions for that.
    def __init__(self, bucket_size: float,):
        self.bucket_size = float(bucket_size)
        self.buckets: Dict[BucketKey, List[int]] = defaultdict(list)

    def get_bucket_key_for_point(self, point: np.ndarray) -> BucketKey:
        return tuple(np.floor_divide(point[:2], self.bucket_size).astype(int)) #????? are we doing a motron? it doesn't need to be this complicated

    def neighbor_buckets(self, key: BucketKey) -> List[BucketKey]:
        i, j = key
        neighbors: List[BucketKey] = []
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                nkey = (i + di, j + dj)
                if nkey in self.cells:
                    neighbors.append(nkey)
        return neighbors

    def add_point(self, point):
        self.buckets[get_bucket_key_for_point(point)].push(point)

    def return_bucket(self, key: BucketKey) -> Iterable[int]:
        return self.buckets.get(key, ())

    def return_all_bucket_keys(self) -> Iterable[BucketKey]:
        return self.buckets.keys()

# ---------------------------------------------------------------------------
# Triangle bucket overlap helper
# ---------------------------------------------------------------------------

def buckets_for_triangle(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, bucket_size: float) -> List[BucketKey]:
    min_xy = np.minimum(np.minimum(p1[:2], p2[:2]), p3[:2])
    max_xy = np.maximum(np.maximum(p1[:2], p2[:2]), p3[:2])
    min_key = np.floor_divide(min_xy, bucket_size).astype(int)
    max_key = np.floor_divide(max_xy, bucket_size).astype(int)
    buckets: List[BucketKey] = []
    for i in range(min_key[0], max_key[0] + 1):
        for j in range(min_key[1], max_key[1] + 1):
            # We can do much better than this, please add actual corner-checks for buckets in this list, if any corner of a bucket lands inside the triangle, similar to how we should have point checking, than that bucket is an overlapping bucket.
            buckets.append((i, j))
    return buckets

# ---------------------------------------------------------------------------
# Bucket file loader (previously bucket_loader)
# ---------------------------------------------------------------------------
CHUNK_SIZE: int = 100_000
_FEET_TO_METRES: float = 0.3048


def laz_to_bucket(
    file_path: str,
    *,
    temp_dir: Path | None = None,
    bucket_size_feet: float = 10.0,
    chunk_size: int = CHUNK_SIZE,
):
    """Load a LAS/LAZ file in chunks and bucket points.
    Parameters and implementation identical to the previous bucket_loader.
    """
    logger = logging.getLogger(__name__)
    logger.debug("Starting load_and_bucket for %s", file_path)
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"{file_path} does not exist")
    if temp_dir is None:
        temp_dir = Path(tempfile.mkdtemp(prefix="laz_bucket_"))
        logger.debug("Created temporary directory %s", temp_dir)
    else:
        temp_dir = Path(temp_dir)
        temp_dir.mkdir(parents=True, exist_ok=True)
    bucket_size_m: float = bucket_size_feet * _FEET_TO_METRES
    bucket_files: Dict[Tuple[int, int], Path] = {}
    offset = 0
    while True:
        pipeline_json = json.dumps(
            [
                {
                    "type": "readers.las",
                    "filename": str(path),
                    "skip": offset,
                    "count": chunk_size,
                }
            ]
        )
        pipeline = pdal.Pipeline(pipeline_json)
        try:
            pipeline.execute()
        except RuntimeError as exc:
            raise RuntimeError(f"PDAL failed for {file_path}: {exc}")
        arrays = pipeline.arrays
        if not arrays:
            logger.debug("No more points to read at offset %s", offset)
            break
        arr = arrays[0]
        if "X" not in arr.dtype.names or "Y" not in arr.dtype.names or "Z" not in arr.dtype.names:
            raise RuntimeError("PDAL output missing X, Y, Z fields")
        points = np.vstack((arr["X"], arr["Y"], arr["Z"]))\
            .T
        indices = np.floor_divide(points[:, :2], bucket_size_m).astype(int)
        for bucket_idx, bucket_point in zip(indices, points):
            key = tuple(bucket_idx)
            file_path = bucket_files.get(key)
            if file_path is None:
                file_path = temp_dir / f"bucket_{key[0]}_{key[1]}.bin"
                bucket_files[key] = file_path
                file_path.unlink(missing_ok=True)
            with file_path.open("ab") as f:
                f.write(bucket_point.tobytes())
        logger.debug(
            "Processed %s points from offset %s; buckets %s", len(points), offset, list(bucket_files.keys())[:3]
        )
        offset += chunk_size
        if len(points) < chunk_size:
            logger.debug("Last chunk read %s points; terminating", len(points))
            break
    logger.info("Bucketed points into %s files in %s", len(bucket_files), temp_dir)
    return bucket_files


def bucket_to_memory(bucket_file: Path | str) -> np.ndarray:
    """Load a previously bucketed binary file into memory."""
    path = Path(bucket_file)
    if not path.is_file():
        raise FileNotFoundError(f"Bucket file {bucket_file} does not exist")
    data = np.fromfile(path, dtype=np.float64)
    if data.size % 3 != 0:
        raise ValueError("Bucket file size is not a multiple of 3 float64 values")
    return data.reshape((-1, 3))

# End of bucket_handler
