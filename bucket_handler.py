from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Tuple

import numpy as np
import pdal


BucketKey = Tuple[int, int]

CHUNK_SIZE = 100_000
_FEET_TO_METRES = 0.3048


class BucketGrid:
    """Disk-backed 2-D bucket grid for 3-D points."""

    def __init__(
        self,
        bucket_size: float,
        bounds: tuple[float, float, float, float],
        directory: Path | str,
    ):
        if bucket_size <= 0:
            raise ValueError("bucket_size must be greater than 0")

        min_x, min_y, max_x, max_y = map(float, bounds)

        if max_x <= min_x or max_y <= min_y:
            raise ValueError("invalid bounds")

        self.bucket_size = float(bucket_size)

        self.min_x = min_x
        self.min_y = min_y
        self.max_x = max_x
        self.max_y = max_y

        self.nx = int(np.ceil((max_x - min_x) / self.bucket_size))
        self.ny = int(np.ceil((max_y - min_y) / self.bucket_size))

        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

        self._create_bucket_files()

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        return (
            self.min_x,
            self.min_y,
            self.max_x,
            self.max_y,
        )

    @property
    def shape(self) -> tuple[int, int]:
        return self.nx, self.ny

    def _create_bucket_files(self) -> None:
        """Create one empty binary file for every bucket."""
        for i in range(self.nx):
            for j in range(self.ny):
                self.bucket_path((i, j)).touch(exist_ok=True)

    def bucket_path(self, key: BucketKey) -> Path:
        if not self.is_valid_bucket(key):
            raise ValueError(f"invalid bucket key: {key}")

        i, j = key
        return self.directory / f"bucket_{i}_{j}.bin"

    def is_valid_bucket(self, key: BucketKey) -> bool:
        i, j = key
        return 0 <= i < self.nx and 0 <= j < self.ny

    def contains_bounds(
        self,
        bounds: tuple[float, float, float, float],
    ) -> bool:
        min_x, min_y, max_x, max_y = bounds

        return (
            min_x >= self.min_x
            and min_y >= self.min_y
            and max_x <= self.max_x
            and max_y <= self.max_y
        )

    def get_bucket_key_for_point(
        self,
        point: np.ndarray,
    ) -> BucketKey:
        x = float(point[0])
        y = float(point[1])

        if not (
            self.min_x <= x <= self.max_x
            and self.min_y <= y <= self.max_y
        ):
            raise ValueError(
                f"point ({x}, {y}) is outside grid bounds {self.bounds}"
            )

        i = int((x - self.min_x) // self.bucket_size)
        j = int((y - self.min_y) // self.bucket_size)

        # Exact maximum belongs to final bucket.
        if i == self.nx:
            i = self.nx - 1

        if j == self.ny:
            j = self.ny - 1

        return i, j

    def get_bucket_keys_for_points(
        self,
        points: np.ndarray,
    ) -> np.ndarray:
        """Vectorized point -> bucket lookup."""

        points = np.asarray(points)

        if points.ndim != 2 or points.shape[1] < 2:
            raise ValueError("points must have shape (N, 2+)")

        xy = points[:, :2]

        valid = (
            (xy[:, 0] >= self.min_x)
            & (xy[:, 0] <= self.max_x)
            & (xy[:, 1] >= self.min_y)
            & (xy[:, 1] <= self.max_y)
        )

        if not np.all(valid):
            bad = points[np.flatnonzero(~valid)[0]]
            raise ValueError(
                f"point {bad} is outside grid bounds {self.bounds}"
            )

        origin = np.array(
            [self.min_x, self.min_y],
            dtype=np.float64,
        )

        keys = np.floor(
            (xy - origin) / self.bucket_size
        ).astype(np.int64)

        # Handle points exactly on the max boundary.
        keys[:, 0] = np.minimum(keys[:, 0], self.nx - 1)
        keys[:, 1] = np.minimum(keys[:, 1], self.ny - 1)

        return keys

    def add_points(
        self,
        points: np.ndarray,
    ) -> None:
        """Write an Nx3 batch into the appropriate bucket files."""

        points = np.asarray(points, dtype=np.float64)

        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError("points must have shape (N, 3)")

        if len(points) == 0:
            return

        keys = self.get_bucket_keys_for_points(points)

        # Sort by bucket so each file is opened once per batch.
        order = np.lexsort(
            (
                keys[:, 1],
                keys[:, 0],
            )
        )

        keys = keys[order]
        points = points[order]

        changed = np.any(
            keys[1:] != keys[:-1],
            axis=1,
        )

        starts = np.concatenate(
            ([0], np.flatnonzero(changed) + 1)
        )

        ends = np.concatenate(
            (starts[1:], [len(points)])
        )

        for start, end in zip(starts, ends):
            key = (
                int(keys[start, 0]),
                int(keys[start, 1]),
            )

            with self.bucket_path(key).open("ab") as f:
                points[start:end].tofile(f)

    def load_bucket(
        self,
        key: BucketKey,
    ) -> np.ndarray:
        """Load one bucket into memory."""

        data = np.fromfile(
            self.bucket_path(key),
            dtype=np.float64,
        )

        if data.size % 3:
            raise ValueError(
                f"corrupt bucket file for {key}: "
                "not divisible into XYZ triples"
            )

        return data.reshape((-1, 3))

    def neighbor_buckets(
        self,
        key: BucketKey,
    ) -> list[BucketKey]:
        i, j = key
        result = []

        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                neighbor = (i + di, j + dj)

                if self.is_valid_bucket(neighbor):
                    result.append(neighbor)

        return result

    def return_all_bucket_keys(
        self,
    ) -> Iterable[BucketKey]:
        for i in range(self.nx):
            for j in range(self.ny):
                yield i, j


# ---------------------------------------------------------------------------
# LAS/LAZ helpers
# ---------------------------------------------------------------------------

def get_laz_bounds(
    laz_path: Path | str,
) -> tuple[float, float, float, float]:
    path = Path(laz_path)

    pipeline = pdal.Pipeline(
        json.dumps([
            {
                "type": "readers.las",
                "filename": str(path),
                "count": 0,
            }
        ])
    )

    try:
        pipeline.execute()
    except RuntimeError as exc:
        raise RuntimeError(
            f"PDAL failed while reading bounds from {path}: {exc}"
        ) from exc

    metadata = json.loads(pipeline.metadata)
    metadata = metadata["metadata"]["readers.las"]

    return (
        float(metadata["minx"]),
        float(metadata["miny"]),
        float(metadata["maxx"]),
        float(metadata["maxy"]),
    )

def _iter_laz_points(
    file_path: Path,
    chunk_size: int,
) -> Iterable[np.ndarray]:

    offset = 0

    while True:
        pipeline = pdal.Pipeline(
            json.dumps([
                {
                    "type": "readers.las",
                    "filename": str(file_path),
                    "skip": offset,
                    "count": chunk_size,
                }
            ])
        )

        try:
            pipeline.execute()
        except RuntimeError as exc:
            raise RuntimeError(
                f"PDAL failed for {file_path}: {exc}"
            ) from exc

        arrays = pipeline.arrays

        if not arrays:
            return

        arr = arrays[0]

        names = arr.dtype.names

        if (
            names is None
            or "X" not in names
            or "Y" not in names
            or "Z" not in names
        ):
            raise RuntimeError(
                "PDAL output missing X, Y, Z fields"
            )

        points = np.column_stack(
            (
                arr["X"],
                arr["Y"],
                arr["Z"],
            )
        ).astype(
            np.float64,
            copy=False,
        )

        if len(points) == 0:
            return

        yield points

        offset += len(points)

        if len(points) < chunk_size:
            return
# ---------------------------------------------------------------------------
# Bucketing
# ---------------------------------------------------------------------------

def laz_to_bucket(
    bucket_grid: BucketGrid,
    laz_path: Path | str,
    *,
    chunk_size: int = CHUNK_SIZE,
) -> Iterable[np.ndarray]:
    """Read a LAZ file in chunks and load each chunk into bucket_grid.

    Yields each point chunk after it has been written to the grid.
    """

    path = Path(laz_path)

    if not path.is_file():
        raise FileNotFoundError(f"{path} does not exist")

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")

    laz_bounds = get_laz_bounds(path)

    if not bucket_grid.contains_bounds(laz_bounds):
        raise ValueError(
            f"LAZ bounds {laz_bounds} do not fit inside "
            f"BucketGrid bounds {bucket_grid.bounds}"
        )

    offset = 0

    while True:
        pipeline = pdal.Pipeline(
            json.dumps([
                {
                    "type": "readers.las",
                    "filename": str(path),
                    "skip": offset,
                    "count": chunk_size,
                }
            ])
        )

        try:
            pipeline.execute()
        except RuntimeError as exc:
            raise RuntimeError(
                f"PDAL failed for {path}: {exc}"
            ) from exc

        arrays = pipeline.arrays

        if not arrays:
            return

        arr = arrays[0]

        names = arr.dtype.names

        if (
            names is None
            or "X" not in names
            or "Y" not in names
            or "Z" not in names
        ):
            raise RuntimeError(
                "PDAL output missing X, Y, Z fields"
            )

        points = np.column_stack(
            (
                arr["X"],
                arr["Y"],
                arr["Z"],
            )
        ).astype(
            np.float64,
            copy=False,
        )

        if len(points) == 0:
            return

        bucket_grid.add_points(points)

        yield points

        offset += len(points)

        if len(points) < chunk_size:
            return
