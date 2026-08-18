from __future__ import annotations

from collections import deque

import numpy as np

from bucket_handler import BucketGrid, BucketKey
from triangle import Triangle


class SurfaceSimplifier:
    """
    Build a TIN-like set of triangles from points stored in a BucketGrid.

    The algorithm is baseline-driven:
      1. Seed from the south-west -> south-east baseline.
      2. Pick a candidate third vertex on the searchable side of the baseline.
      3. Validate the candidate triangle using only buckets intersecting it.
      4. If an interior point violates the plane tolerance, use that point as
         the new third corner and retry.
      5. Once valid, use the triangle's free edges as baselines for neighbors.
    """

    def __init__(
        self,
        bucket_grid: BucketGrid,
        tolerance: float = 0.02,
    ) -> None:
        print("Entering __init__")
        if tolerance < 0:
            raise ValueError("tolerance must be >= 0")

        self.bucket_grid = bucket_grid
        self.tolerance = float(tolerance)

        self.points = np.empty((0, 3), dtype=np.float64)
        self.bucket_indices: dict[BucketKey, np.ndarray] = {}

    def simplify(self) -> list[Triangle]:
        """Return a list of valid Triangle objects covering the point cloud."""
        print("Entering simplify")
        self._load_points()

        if len(self.points) < 3:
            return []

        sw, se, ne = self._find_initial_points()

        if sw == se:
            return []

        initial_direction = self._direction_toward_point(sw, se, ne)

        first = self._create_triangle_from_baseline(
            baseline=(sw, se),
            direction=initial_direction,
        )

        if first is None:
            return []

        triangles: list[Triangle] = [first]
        triangle_keys = {self._triangle_key(first)}
        processed_edges: set[tuple[int, int]] = set()
        queue: deque[tuple[int, int, np.ndarray]] = deque()

        self._queue_triangle_edges(
            first,
            queue,
            processed_edges,
            parent_edge=None,
        )

        while queue:
            a, b, direction = queue.popleft()
            edge_key = self._edge_key(a, b)

            if edge_key in processed_edges:
                continue

            processed_edges.add(edge_key)

            triangle = self._create_triangle_from_baseline(
                baseline=(a, b),
                direction=direction,
            )

            if triangle is None:
                continue

            triangle_key = self._triangle_key(triangle)
            if triangle_key in triangle_keys:
                continue

            triangle_keys.add(triangle_key)
            triangles.append(triangle)

            self._queue_triangle_edges(
                triangle,
                queue,
                processed_edges,
                parent_edge=(a, b),
            )

        return triangles

    def _load_points(self) -> None:
        """Load all disk-backed buckets and retain global indices per bucket."""
        print("Entering _load_points")
        chunks: list[np.ndarray] = []
        self.bucket_indices = {}
        offset = 0

        for key in self.bucket_grid.return_all_bucket_keys():
            records = self.bucket_grid.load_bucket(key)
            count = len(records)

            if count == 0:
                self.bucket_indices[key] = np.empty(0, dtype=np.int64)
                continue

            bucket_points = np.column_stack(
                (
                    records["x"],
                    records["y"],
                    records["z"],
                )
            )

            chunks.append(bucket_points)

            self.bucket_indices[key] = np.arange(
                offset,
                offset + count,
                dtype=np.int64,
            )

            offset += count

        if chunks:
            self.points = np.vstack(chunks)
        else:
            self.points = np.empty((0, 3), dtype=np.float64)

    def _find_initial_points(self) -> tuple[int, int, int]:
        """
        Find the SW, SE, and NE starting points.

        Start at each corner bucket. If it is empty, search neighboring
        buckets until a non-empty bucket is found. Then choose the best
        corner point from that bucket.
        """

        print("Entering _find_initial_points")
        nx, ny = self.bucket_grid.shape

        x_tolerance = self.bucket_grid.bucket_size * 0.1
        y_tolerance = self.bucket_grid.bucket_size * 0.1

        def find_nonempty_bucket(start_key: BucketKey) -> BucketKey:
            to_check = deque([start_key])
            visited = set()

            while to_check:
                key = to_check.popleft()

                if key in visited:
                    continue

                visited.add(key)

                indices = self.bucket_indices[key]

                if len(indices) > 0:
                    return key

                for neighbor in self.bucket_grid.neighbor_buckets(key):
                    if neighbor not in visited:
                        to_check.append(neighbor)

            raise RuntimeError("Could not find a non-empty bucket")

        def find_sw(key: BucketKey) -> int:
            indices = self.bucket_indices[key]
            best = int(indices[0])

            for raw_idx in indices[1:]:
                idx = int(raw_idx)

                point = self.points[idx]
                current = self.points[best]

                if (
                    self._values_are_similar(
                        point[0],
                        current[0],
                        x_tolerance,
                    )
                    and point[1] < current[1]
                ):
                    best = idx

                elif (
                    self._values_are_similar(
                        point[1],
                        current[1],
                        y_tolerance,
                    )
                    and point[0] < current[0]
                ):
                    best = idx

                elif (
                    point[0] < current[0]
                    and point[1] < current[1]
                ):
                    best = idx

            return best

        def find_se(key: BucketKey) -> int:
            indices = self.bucket_indices[key]
            best = int(indices[0])

            for raw_idx in indices[1:]:
                idx = int(raw_idx)

                point = self.points[idx]
                current = self.points[best]

                if (
                    self._values_are_similar(
                        point[0],
                        current[0],
                        x_tolerance,
                    )
                    and point[1] < current[1]
                ):
                    best = idx

                elif (
                    self._values_are_similar(
                        point[1],
                        current[1],
                        y_tolerance,
                    )
                    and point[0] > current[0]
                ):
                    best = idx

                elif (
                    point[0] > current[0]
                    and point[1] < current[1]
                ):
                    best = idx

            return best

        def find_ne(key: BucketKey) -> int:
            indices = self.bucket_indices[key]
            best = int(indices[0])

            for raw_idx in indices[1:]:
                idx = int(raw_idx)

                point = self.points[idx]
                current = self.points[best]

                if (
                    self._values_are_similar(
                        point[0],
                        current[0],
                        x_tolerance,
                    )
                    and point[1] > current[1]
                ):
                    best = idx

                elif (
                    self._values_are_similar(
                        point[1],
                        current[1],
                        y_tolerance,
                    )
                    and point[0] > current[0]
                ):
                    best = idx

                elif (
                    point[0] > current[0]
                    and point[1] > current[1]
                ):
                    best = idx

            return best

        sw_bucket = find_nonempty_bucket((0, 0))
        se_bucket = find_nonempty_bucket((nx - 1, 0))
        ne_bucket = find_nonempty_bucket((nx - 1, ny - 1))

        sw = find_sw(sw_bucket)
        se = find_se(se_bucket)
        ne = find_ne(ne_bucket)

        return sw, se, ne

    def _create_triangle_from_baseline(
        self,
        baseline: tuple[int, int],
        direction: np.ndarray,
    ) -> Triangle | None:

        a, b = baseline

        if a == b:
            return None

        if np.linalg.norm(
            self.points[b, :2] - self.points[a, :2]
        ) <= 1e-12:
            return None

        excluded = {a, b}

        # Find the initial candidate.
        candidate = self._find_candidate(
            a,
            b,
            direction,
            excluded,
        )

        attempted = set()

        while candidate is not None:

            # A repeated candidate means refinement is cycling.
            if candidate in attempted:
                print("\nCYCLE DETECTED")
                print("baseline A:", a, self.points[a])
                print("baseline B:", b, self.points[b])
                print("candidate:", candidate, self.points[candidate])
                print("attempted:", attempted)

                return None

            attempted.add(candidate)

            try:
                triangle = Triangle(
                    self.points,
                    [a, b, candidate],
                )
            except (ValueError, FloatingPointError):
                # Initial candidate was geometrically unusable.
                excluded.add(candidate)

                candidate = self._find_candidate(
                    a,
                    b,
                    direction,
                    excluded,
                )

                continue

            violating = self._find_violating_point(triangle)

            if violating is None:
                return triangle

            # From this point forward, ONLY follow violating points.
            candidate = violating

        return None

    def _find_candidate(
        self,
        a: int,
        b: int,
        direction: np.ndarray,
        excluded: set[int],
    ) -> int | None:

        pa = self.points[a]
        pb = self.points[b]

        start_buckets = {
            self.bucket_grid.get_bucket_key_for_point(pa),
            self.bucket_grid.get_bucket_key_for_point(pb),
        }

        visited = set()
        frontier = set(start_buckets)

        points_checked = 0

        while frontier:
            next_frontier = set()

            best_idx = None
            best_distance = -np.inf

            for bucket in frontier:
                if bucket in visited:
                    continue

                visited.add(bucket)

                for raw_idx in self.bucket_indices.get(
                    bucket,
                    np.empty(0, dtype=np.int64),
                ):
                    points_checked += 1

                    idx = int(raw_idx)

                    if idx in excluded:
                        continue

                    if not self._is_on_search_side(
                        a,
                        idx,
                        direction,
                    ):
                        continue

                    distance = self._distance_from_line_xy(
                        self.points[idx],
                        pa,
                        pb,
                    )

                    if distance > best_distance:
                        best_distance = distance
                        best_idx = idx

                for neighbor in self.bucket_grid.neighbor_buckets(bucket):
                    if neighbor not in visited:
                        next_frontier.add(neighbor)

            if best_idx is not None:
                print(
                    f"    find_candidate: "
                    f"{len(visited)} buckets, "
                    f"{points_checked} points"
                )

                return best_idx

            frontier = next_frontier

        print(
            f"    find_candidate FAILED: "
            f"{len(visited)} buckets, "
            f"{points_checked} points"
        )

        return None

    def _find_violating_point(self, triangle: Triangle) -> int | None:
        """
        Return the worst point inside the triangle whose plane distance exceeds
        tolerance. Only buckets intersecting the triangle are inspected.
        """
        # print("Entering _find_violating_point")
        bucket_keys = self.bucket_grid.get_bucket_keys_for_triangle(triangle)

        worst_idx: int | None = None
        worst_distance = self.tolerance
        triangle_indices = set(triangle.indices)

        for key in bucket_keys:
            for raw_idx in self.bucket_indices.get(
                key,
                np.empty(0, dtype=np.int64),
            ):
                idx = int(raw_idx)

                if idx in triangle_indices:
                    continue

                point = self.points[idx]

                if not triangle.check_point_inside_triangle(point):
                    continue

                distance = abs(float(triangle.plane.distance(point)))

                if distance > worst_distance:
                    worst_distance = distance
                    worst_idx = idx

        return worst_idx

    def _queue_triangle_edges(
        self,
        triangle: Triangle,
        queue: deque[tuple[int, int, np.ndarray]],
        processed_edges: set[tuple[int, int]],
        parent_edge: tuple[int, int] | None,
    ) -> None:
        """Queue free edges, searching away from the triangle's third vertex."""
        print("Entering _queue_triangle_edges")
        if len(triangle.indices) != 3:
            raise ValueError("Triangle must contain exactly three indices")

        a, b, c = map(int, triangle.indices)
        parent_key = None if parent_edge is None else self._edge_key(*parent_edge)

        for u, v, inside_vertex in ((a, b, c), (b, c, a), (c, a, b)):
            edge_key = self._edge_key(u, v)

            if edge_key == parent_key or edge_key in processed_edges:
                continue

            direction = self._direction_away_from_point(u, v, inside_vertex)
            queue.append((u, v, direction))

    def _direction_toward_point(
        self,
        a: int,
        b: int,
        target: int,
    ) -> np.ndarray:
        """Return an XY normal to A->B pointing toward target."""
        print("Entering _direction_toward_point")
        pa = self.points[a, :2]
        pb = self.points[b, :2]
        pt = self.points[target, :2]

        edge = pb - pa
        normal = np.array([-edge[1], edge[0]], dtype=np.float64)
        magnitude = np.linalg.norm(normal)

        if magnitude <= 1e-12:
            return np.zeros(2, dtype=np.float64)

        normal /= magnitude

        if np.dot(pt - pa, normal) < 0:
            normal *= -1.0

        return normal

    def _direction_away_from_point(
        self,
        a: int,
        b: int,
        inside_point: int,
    ) -> np.ndarray:
        print("Entering _direction_away_from_point")
        return -self._direction_toward_point(a, b, inside_point)

    def _is_on_search_side(
        self,
        baseline_start: int,
        point_idx: int,
        direction: np.ndarray,
    ) -> bool:
        # print("Entering _is_on_search_side")
        origin = self.points[baseline_start, :2]
        point = self.points[point_idx, :2]
        return float(np.dot(point - origin, direction)) > 1e-12

    @staticmethod
    def _distance_from_line_xy(
        point: np.ndarray,
        line_a: np.ndarray,
        line_b: np.ndarray,
    ) -> float:
        # print("Entering _distance_from_line_xy")
        edge = line_b[:2] - line_a[:2]
        length = np.linalg.norm(edge)

        if length <= 1e-12:
            return 0.0

        offset = point[:2] - line_a[:2]
        cross = edge[0] * offset[1] - edge[1] * offset[0]
        return abs(float(cross)) / length

    @staticmethod
    def _edge_key(a: int, b: int) -> tuple[int, int]:
        print("Entering _edge_key")
        return tuple(sorted((int(a), int(b))))

    @staticmethod
    def _triangle_key(triangle: Triangle) -> tuple[int, int, int]:
        print("Entering _triangle_key")
        return tuple(sorted(map(int, triangle.indices)))

    @staticmethod
    def _values_are_similar(
        a: float,
        b: float,
        tolerance: float,
    ) -> bool:
        print("Entering _values_are_similar")
        return abs(a - b) <= tolerance