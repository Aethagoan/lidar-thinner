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
        points = np.asarray(points)
        grid = self.build_grid(points)
        point_used = np.zeros(len(points), dtype=bool)
        representatives = []
        regions = []

        for seed_index, seed in enumerate(points):
            if point_used[seed_index]:
                continue
            region = Region()
            queue = deque()
            visited_cells = set()
            start = grid.cell_index(seed)
            queue.append(start)
            while queue:
                cell = queue.popleft()
                if cell in visited_cells:
                    continue
                visited_cells.add(cell)
                if cell not in grid.cells:
                    continue
                current = grid.cells[cell]
                for idx in current.points:
                    if point_used[idx]:
                        continue
                    p = points[idx]
                    if region.accepts(p, self.tolerance):
                        region.add(idx, p)
                        point_used[idx] = True
                        for neighbor in grid.neighbor_cells(cell):
                            if neighbor not in visited_cells:
                                queue.append(neighbor)
            if len(region.points):
                representatives.append(region.centroid)
                # compute boundary indices for later TIN usage
                region.boundary = region.boundary_indices()
                regions.append(region)
        return np.asarray(representatives), regions
