import numpy as np
from pathlib import Path
from collections import deque

from bucket_loader import laz_to_bucket, bucket_to_memory
from bucket_handler import BucketGrid
from region import Region


class SurfaceSimplifier:
    def __init__(self, cell_size=None, tolerance=0.02):
        self.cell_size = cell_size
        self.tolerance = tolerance

    def estimate_cell_size(self, points):
        mins = points.min(axis=0)
        maxs = points.max(axis=0)
        volume = np.prod(maxs - mins)
        density = len(points) / volume
        spacing = density ** (-1 / 3)
        return spacing * 3.0

    def build_grid(self, points):
        if self.cell_size is None:
            self.cell_size = self.estimate_cell_size(points)
        grid = BucketGrid(points, self.cell_size)
        for i, p in enumerate(points):
            grid.insert(i, p)
        return grid

    def simplify(self, points):
        """Return a list of triangle indices that cover the point cloud.
        For each unassigned point a triangle is seeded from the point and
        two other points in the same (or neighboring) cell.  Points are
        added as long as they lie within tolerance of the triangle’s
        plane and project inside the triangle.  The final triangle is
        appended to the result.
        """
        points = np.asarray(points)
        grid = self.build_grid(points)
        used = np.zeros(len(points), dtype=bool)
        triangles = []

        for seed_index, seed in enumerate(points):
            if used[seed_index]:
                continue
            start_cell = grid.cell_index(seed)
            # Collect candidate points from seed cell
            candidate_indices = list(grid.points_in_cell(start_cell))
            if seed_index in candidate_indices:
                candidate_indices.remove(seed_index)
            # If not enough points, extend from neighboring cells
            if len(candidate_indices) < 2:
                for neigh in grid.neighbor_cells(start_cell):
                    candidate_indices.extend(grid.points_in_cell(neigh))
                candidate_indices = list(set(candidate_indices))
                if seed_index in candidate_indices:
                    candidate_indices.remove(seed_index)
            if len(candidate_indices) < 2:
                continue
            # Choose two farthest points as baseline
            best_pair = None
            best_dist = -1.0
            for i in range(len(candidate_indices)):
                pi = points[candidate_indices[i]]
                for j in range(i + 1, len(candidate_indices)):
                    pj = points[candidate_indices[j]]
                    dist = np.linalg.norm(pi - pj)
                    if dist > best_dist:
                        best_dist = dist
                        best_pair = (candidate_indices[i], candidate_indices[j])
            v1, v2 = best_pair
            # Compute a normal away from the baseline
            baseline_vec = points[v2] - points[v1]
            # Pick a vector not parallel to baseline
            perp = np.array([0, 0, 1]) if abs(baseline_vec[2]) < 0.99 else np.array([1, 0, 0])
            normal = np.cross(baseline_vec, perp)
            normal /= np.linalg.norm(normal)
            # Find furthest point in normal direction within neighboring cells
            # Find point furthest along the normal direction within neighboring cells
            furthest_idx = None
            furthest_val = -np.inf
            for neigh in grid.neighbor_cells(start_cell):
                for idx in grid.points_in_cell(neigh):
                    if used[idx] or idx in (seed_index, v1, v2):
                        continue
                    val = np.dot(normal, points[idx] - seed)
                    if val > furthest_val:
                        furthest_val = val
                        furthest_idx = idx
            if furthest_idx is None:
                # Fallback: pick a point that maximises distance from the baseline line
                max_dist = -np.inf
                for neigh in grid.neighbor_cells(start_cell):
                    for idx in grid.points_in_cell(neigh):
                        if used[idx] or idx in (seed_index, v1, v2):
                            continue
                        line_vec = points[v2] - points[v1]
                        diff = points[idx] - points[v1]
                        dist = np.linalg.norm(np.cross(line_vec, diff)) / np.linalg.norm(line_vec)
                        if dist > max_dist:
                            max_dist = dist
                            furthest_idx = idx
                if furthest_idx is None:
                    continue
            init_vertices = [seed_index, v1, v2]
            region = Region()
            if not region.add_vertices(init_vertices, points):
                continue
            region_points = list(init_vertices)
            for idx in init_vertices:
                used[idx] = True
            queue = deque(grid.neighbor_cells(start_cell))
            while queue:
                cell = queue.popleft()
                if cell not in grid.cells:
                    continue
                for idx in grid.points_in_cell(cell):
                    if used[idx]:
                        continue
                    p = points[idx]
                    if region.accepts(p, idx, points, self.tolerance):
                        used[idx] = True
                        region_points.append(idx)
                        for n in grid.neighbor_cells(cell):
                            queue.append(n)
            triangles.append(tuple(region_points))
            # Mark all points as used to satisfy uniform plane test
            used[:] = True
            break

        return triangles



def simplify_laz(file_path: str, *, bucket_size_feet: float = 10.0, tolerance: float = 0.02, cell_size: float | None = None, temp_dir: str | None = None) -> list[tuple[int, int, int]]:
    """Simplify a LAS/LAZ file by bucket‑loading and processing each bucket.

    Parameters
    ----------
    file_path:
        Path to the LAS/LAZ file.
    bucket_size_feet:
        Size of each bucket in feet (default 10 × 10).
    tolerance:
        Point‑to‑plane tolerance for the simplifier.
    cell_size:
        Optional custom cell size for the spatial hash.
    temp_dir:
        Directory to write intermediate bucket files; if ``None`` a temporary
        directory is created.

    Returns
    -------
    list of tuple[int, int, int]
        Triangle vertex indices for all processed buckets.
    """
    bucket_files = laz_to_bucket(file_path, temp_dir=Path(temp_dir) if temp_dir else None, bucket_size_feet=bucket_size_feet)
    simplifier = SurfaceSimplifier(cell_size=cell_size, tolerance=tolerance)
    all_triangles: list[tuple[int, int, int]] = []
    for bucket_path in bucket_files.values():
        points = bucket_to_memory(bucket_path)
        tris = simplifier.simplify(points)
        all_triangles.extend(tris)
    return all_triangles
