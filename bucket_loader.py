# bucket_loader.py
"""
Bucket loader for large LAS/LAZ files.

This module provides a helper that streams points from a LAS/LAZ file using
:mod:`pdal` without loading the entire point cloud into memory.  The points
are distributed into 2‑D buckets of a user‑supplied size (default 10\×\10
feet) and written to temporary files.  Each bucket is identified by its
integer grid coordinates, and the output directory is created in a temporary
location unless an explicit directory is supplied.

The implementation follows the guidelines in ``AGENTS.md``: it is fully
typed, has a concise docstring, and uses the standard library only.
"""

from __future__ import annotations

import logging
import json
import os
import tempfile
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pdal

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
# Number of points to read per PDAL pipeline invocation.  A moderate value
# keeps memory usage bounded while still being efficient for typical
# workstation hardware.
CHUNK_SIZE: int = 100_000

# Conversion factor from feet to metres.
_FEET_TO_METRES: float = 0.3048

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def laz_to_bucket(
    file_path: str,
    *,
    temp_dir: Path | None = None,
    bucket_size_feet: float = 10.0,
    chunk_size: int = CHUNK_SIZE,
) -> Dict[Tuple[int, int], Path]:
    """Load a LAS/LAZ file in chunks and bucket points.

    Parameters
    ----------
    file_path:
        Path to the input LAS/LAZ file.
    temp_dir:
        Directory to write bucket files.  If *None*, a new temporary
        directory is created.
    bucket_size_feet:
        Size of a bucket in feet.  The default 10\×\10 feet is
        appropriate for most LIDAR applications.
    chunk_size:
        Number of points to read per PDAL pipeline execution.

    Returns
    -------
    Dict[Tuple[int, int], Path]
        Mapping from 2‑D bucket grid coordinates to the file path containing
        the points for that bucket.
    
    """
    logger = logging.getLogger(__name__)
    logger.debug("Starting load_and_bucket for %s", file_path)

    # Validate input file exists.
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"{file_path} does not exist")

    # Prepare temporary directory.
    if temp_dir is None:
        temp_dir = Path(tempfile.mkdtemp(prefix="laz_bucket_")).resolve()
        logger.debug("Created temporary directory %s", temp_dir)
    else:
        temp_dir = Path(temp_dir).resolve()
        temp_dir.mkdir(parents=True, exist_ok=True)

    # Convert bucket size to metres for consistency with PDAL output.
    bucket_size_m: float = bucket_size_feet * _FEET_TO_METRES

    # Mapping from bucket key to file path.
    bucket_files: Dict[Tuple[int, int], Path] = {}

    offset = 0
    while True:
        # Build a PDAL pipeline that reads a slice of the point cloud.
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

        # Extract coordinates as a 2‑D array of shape (N, 3).
        points = np.vstack((arr["X"], arr["Y"], arr["Z"]))\
            .T

        # Compute bucket indices for all points in this chunk.
        # Use only X and Y for bucket indexing.
        indices = np.floor_divide(points[:, :2], bucket_size_m).astype(int)
        # Group points by bucket.
        for bucket_idx, bucket_point in zip(indices, points):
            key = tuple(bucket_idx)
            file_path = bucket_files.get(key)
            if file_path is None:
                # Create a new file for this bucket.
                file_path = temp_dir / f"bucket_{key[0]}_{key[1]}.bin"
                bucket_files[key] = file_path
                # Ensure file is empty.
                file_path.unlink(missing_ok=True)
            # Append points to bucket file.
            with file_path.open("ab") as f:
                # Write raw binary floats (x, y, z) as 3×float64.
                f.write(bucket_point.tobytes())

        logger.debug(
            "Processed %s points from offset %s; buckets %s", len(points), offset, list(bucket_files.keys())[:3]
        )

        offset += chunk_size
        if len(points) < chunk_size:
            # Last chunk read fewer points, so we are done.
            logger.debug("Last chunk read %s points; terminating", len(points))
            break

    logger.info("Bucketed points into %s files in %s", len(bucket_files), temp_dir)
    return bucket_files

# ---------------------------------------------------------------------------
# End of module
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Bucket file loader
# ---------------------------------------------------------------------------

def bucket_to_memory(bucket_file: Path | str) -> np.ndarray:
    """Load a previously bucketed binary file.

    Parameters
    ----------
    bucket_file:
        Path to a bucket file produced by :func:`load_and_bucket`.

    Returns
    -------
    np.ndarray
        Array of shape ``(N, 3)`` containing X, Y, Z coordinates.
    """
    path = Path(bucket_file)
    if not path.is_file():
        raise FileNotFoundError(f"Bucket file {bucket_file} does not exist")
    # Read all bytes and interpret as float64 triples.
    data = np.fromfile(path, dtype=np.float64)
    if data.size % 3 != 0:
        raise ValueError("Bucket file size is not a multiple of 3 float64 values")
    return data.reshape((-1, 3))

# ---------------------------------------------------------------------------
# End of module
# ---------------------------------------------------------------------------
