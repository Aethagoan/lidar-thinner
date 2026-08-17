from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Tuple
import laspy
import numpy as np
import pdal
from triangle import Triangle

BucketKey = Tuple[int, int]
POINT_DTYPE = np.dtype([
    ("x", np.float64),
    ("y", np.float64),
    ("z", np.float64),
    ("used", np.uint8),
])

CHUNK_SIZE = 100_000

class BucketGrid:
    """Disk-backed 2-D bucket grid for 3-D points."""

    def __init__(
        self,
        bounds: tuple[float, float, float, float],
        directory: Path | str,
        bucket_size:float = 100.0,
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
        """Function for getting the bucket a point should go into"""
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
        """Write Nx3 points into bucket files with a persistent used flag."""

        points = np.asarray(
            points,
            dtype=np.float64,
        )

        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError(
                "points must have shape (N, 3)"
            )

        if len(points) == 0:
            return

        keys = self.get_bucket_keys_for_points(
            points
        )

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
            (
                [0],
                np.flatnonzero(changed) + 1,
            )
        )

        ends = np.concatenate(
            (
                starts[1:],
                [len(points)],
            )
        )

        for start, end in zip(starts, ends):
            key = (
                int(keys[start, 0]),
                int(keys[start, 1]),
            )

            bucket_points = points[start:end]

            records = np.empty(
                len(bucket_points),
                dtype=POINT_DTYPE,
            )

            records["x"] = bucket_points[:, 0]
            records["y"] = bucket_points[:, 1]
            records["z"] = bucket_points[:, 2]

            # New points begin unused.
            records["used"] = 0

            with self.bucket_path(key).open("ab") as f:
                records.tofile(f)

    def set_point_used(
        self,
        key: BucketKey,
        point_index: int,
        used: bool = True,
    ) -> None:
        """
        Set the used flag for one point in a bucket.

        point_index is the point's local index within that bucket.
        """

        path = self.bucket_path(key)

        records = np.memmap(
            path,
            dtype=POINT_DTYPE,
            mode="r+",
        )

        if not 0 <= point_index < len(records):
            raise IndexError(
                f"point index {point_index} outside bucket {key}"
            )

        records[point_index]["used"] = int(used)

        records.flush()

        del records

    def set_points_used(
        self,
        key: BucketKey,
        point_indices,
        used: bool = True,
    ) -> None:
        """Set used flags for several local point indices."""

        path = self.bucket_path(key)

        records = np.memmap(
            path,
            dtype=POINT_DTYPE,
            mode="r+",
        )

        indices = np.asarray(
            point_indices,
            dtype=np.int64,
        )

        if len(indices) == 0:
            return

        if (
            np.any(indices < 0)
            or np.any(indices >= len(records))
        ):
            raise IndexError(
                f"point index outside bucket {key}"
            )

        records["used"][indices] = int(used)

        records.flush()

        del records

    def load_bucket(
        self,
        key: BucketKey,
    ) -> np.ndarray:
        """Load bucket records including the used flag."""

        return np.fromfile(
            self.bucket_path(key),
            dtype=POINT_DTYPE,
        )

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

    def get_bucket_bounds(
        self,
        key: BucketKey,
    ) -> tuple[float, float, float, float]:
        """Return the XY bounds of a bucket as (min_x, min_y, max_x, max_y)."""

        if not self.is_valid_bucket(key):
            raise ValueError(f"invalid bucket key: {key}")

        i, j = key

        min_x = self.min_x + i * self.bucket_size
        min_y = self.min_y + j * self.bucket_size

        max_x = min(
            min_x + self.bucket_size,
            self.max_x,
        )
        max_y = min(
            min_y + self.bucket_size,
            self.max_y,
        )

        return min_x, min_y, max_x, max_y

    def get_bucket_keys_for_triangle(
        self,
        inputtriangle:Triangle,
    ) -> list[BucketKey]:
        """
        Return all bucket keys whose XY bounds intersect the triangle.

        The Z coordinates of the triangle vertices are ignored because
        BucketGrid is a 2-D spatial grid.

        Each point must contain at least (x, y, z).
        """

        triangle = np.asarray(
            inputtriangle.vertices,
            dtype=np.float64,
        )

        if triangle.shape != (3, 3):
            raise ValueError(
                "triangle vertices must each have shape (3,)"
            )

        xy = triangle[:, :2]

        tri_min_x = float(np.min(xy[:, 0]))
        tri_min_y = float(np.min(xy[:, 1]))
        tri_max_x = float(np.max(xy[:, 0]))
        tri_max_y = float(np.max(xy[:, 1]))

        # Triangle must at least overlap the grid.
        if (
            tri_max_x < self.min_x
            or tri_min_x > self.max_x
            or tri_max_y < self.min_y
            or tri_min_y > self.max_y
        ):
            return []

        # Clamp the triangle bounding box to the grid.
        tri_min_x = max(tri_min_x, self.min_x)
        tri_min_y = max(tri_min_y, self.min_y)
        tri_max_x = min(tri_max_x, self.max_x)
        tri_max_y = min(tri_max_y, self.max_y)

        min_i = int(
            np.floor(
                (tri_min_x - self.min_x)
                / self.bucket_size
            )
        )
        min_j = int(
            np.floor(
                (tri_min_y - self.min_y)
                / self.bucket_size
            )
        )
        max_i = int(
            np.floor(
                (tri_max_x - self.min_x)
                / self.bucket_size
            )
        )
        max_j = int(
            np.floor(
                (tri_max_y - self.min_y)
                / self.bucket_size
            )
        )

        # Handle coordinates exactly on the maximum grid boundary.
        min_i = np.clip(min_i, 0, self.nx - 1)
        min_j = np.clip(min_j, 0, self.ny - 1)
        max_i = np.clip(max_i, 0, self.nx - 1)
        max_j = np.clip(max_j, 0, self.ny - 1)

        result: list[BucketKey] = []

        for i in range(min_i, max_i + 1):
            for j in range(min_j, max_j + 1):
                key = (i, j)

                if self._triangle_intersects_bucket(
                    xy,
                    key,
                ):
                    result.append(key)

        return result

    def _triangle_intersects_bucket(
        self,
        triangle: np.ndarray,
        key: BucketKey,
    ) -> bool:
        """
        Test whether a 2-D triangle intersects a bucket rectangle.

        Uses the Separating Axis Theorem (SAT). Touching an edge or
        corner counts as intersection.
        """

        min_x, min_y, max_x, max_y = self.get_bucket_bounds(key)

        rectangle = np.array(
            [
                [min_x, min_y],
                [max_x, min_y],
                [max_x, max_y],
                [min_x, max_y],
            ],
            dtype=np.float64,
        )

        # Rectangle normals plus normals of triangle edges.
        axes = [
            np.array([1.0, 0.0]),
            np.array([0.0, 1.0]),
        ]

        for k in range(3):
            edge = (
                triangle[(k + 1) % 3]
                - triangle[k]
            )

            # Perpendicular to triangle edge.
            axis = np.array(
                [-edge[1], edge[0]],
                dtype=np.float64,
            )

            # Degenerate edge: no useful separating axis.
            if np.any(axis):
                axes.append(axis)

        for axis in axes:
            triangle_projection = triangle @ axis
            rectangle_projection = rectangle @ axis

            tri_min = np.min(triangle_projection)
            tri_max = np.max(triangle_projection)

            rect_min = np.min(rectangle_projection)
            rect_max = np.max(rectangle_projection)

            # Strict separation means no overlap.
            # Equality counts as touching/intersection.
            if tri_max < rect_min or rect_max < tri_min:
                return False

        return True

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

    metadata = pipeline.metadata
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


def laz_to_bucket(
    bucket_grid: BucketGrid,
    laz_path: Path | str,
    *,
    chunk_size: int = CHUNK_SIZE,
):
    path = Path(laz_path)

    if not path.is_file():
        raise FileNotFoundError(path)

    with laspy.open(path) as reader:
        header = reader.header

        laz_bounds = (
            float(header.mins[0]),
            float(header.mins[1]),
            float(header.maxs[0]),
            float(header.maxs[1]),
        )

        if not bucket_grid.contains_bounds(laz_bounds):
            raise ValueError(
                f"LAZ bounds {laz_bounds} do not fit inside "
                f"BucketGrid bounds {bucket_grid.bounds}"
            )

        for chunk in reader.chunk_iterator(chunk_size):
            points = np.column_stack(
                (
                    chunk.x,
                    chunk.y,
                    chunk.z,
                )
            ).astype(np.float64, copy=False)

            bucket_grid.add_points(points)

            yield points