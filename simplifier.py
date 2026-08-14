import numpy as np

from collections import deque
from spatial_hash import SpatialHash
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
        grid = SpatialHash(self.cell_size)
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
            init_vertices = [seed_index]
            start_cell = grid.cell_index(seed)
            for idx in grid.cells[start_cell].points:
                if idx != seed_index:
                    init_vertices.append(idx)
                    if len(init_vertices) == 3:
                        break
            if len(init_vertices) < 3:
                for neigh in grid.neighbor_cells(start_cell):
                    for idx in grid.cells[neigh].points:
                        if idx not in init_vertices:
                            init_vertices.append(idx)
                            if len(init_vertices) == 3:
                                break
                    if len(init_vertices) == 3:
                        break
            if len(init_vertices) < 3:
                continue
            region = Region()
            if not region.add_vertices(init_vertices, points):
                continue
            for idx in init_vertices:
                used[idx] = True
            queue = deque(grid.neighbor_cells(start_cell))
            while queue:
                cell = queue.popleft()
                if cell not in grid.cells:
                    continue
                for idx in grid.cells[cell].points:
                    if used[idx]:
                        continue
                    p = points[idx]
                    if region.accepts(p, idx, points, self.tolerance):
                        used[idx] = True
                        for n in grid.neighbor_cells(cell):
                            queue.append(n)
            triangles.append(tuple(region.vertices))

        return triangles
