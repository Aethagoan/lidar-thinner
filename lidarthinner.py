import numpy as np
from collections import defaultdict, deque
from math import floor


# ============================================================
# Plane
# ============================================================

class Plane:
    def __init__(self, normal, point):
        normal = np.asarray(normal, dtype=float)
        normal /= np.linalg.norm(normal)

        self.normal = normal
        self.d = -np.dot(normal, point)

    @classmethod
    def fit(cls, points):
        pts = np.asarray(points)

        if len(pts) < 3:
            raise ValueError("Need at least 3 points.")

        centroid = pts.mean(axis=0)

        centered = pts - centroid

        _, _, vh = np.linalg.svd(centered)

        normal = vh[-1]

        return cls(normal, centroid)

    def distance(self, point):
        return abs(np.dot(self.normal, point) + self.d)


# ============================================================
# Cell
# ============================================================

class Cell:
    def __init__(self):
        self.points = []
        self.visited = False


# ============================================================
# Spatial Hash
# ============================================================

class SpatialHash:

    def __init__(self, cell_size):
        self.cell_size = cell_size
        self.cells = defaultdict(Cell)

    def cell_index(self, point):

        return (
            floor(point[0] / self.cell_size),
            floor(point[1] / self.cell_size),
            floor(point[2] / self.cell_size),
        )

    def insert(self, index, point):

        self.cells[self.cell_index(point)].points.append(index)

    def neighbor_cells(self, cell):

        cx, cy, cz = cell

        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):

                    yield (cx + dx, cy + dy, cz + dz)


# ============================================================
# Region
# ============================================================

class Region:

    def __init__(self):

        self.indices = []
        self.points = []

        self.plane = None

    def add(self, index, point):

        self.indices.append(index)
        self.points.append(point)

        if len(self.points) >= 3:
            self.plane = Plane.fit(self.points)

    def accepts(self, point, tolerance):

        if self.plane is None:
            return True

        return self.plane.distance(point) < tolerance

    @property
    def centroid(self):

        return np.mean(self.points, axis=0)


# ============================================================
# Surface Simplifier
# ============================================================

class SurfaceSimplifier:

    def __init__(self,
                 cell_size=None,
                 tolerance=0.02):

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

                regions.append(region)

        return np.asarray(representatives), regions


# ============================================================
# Demo
# ============================================================

if __name__ == "__main__":

    rng = np.random.default_rng(0)

    pts = []

    # Flat plane

    for _ in range(5000):

        x = rng.uniform(-20, 20)
        y = rng.uniform(-20, 20)
        z = rng.normal(0, 0.005)

        pts.append([x, y, z])

    # Tilted plane

    for _ in range(3000):

        x = rng.uniform(-8, 8)
        y = rng.uniform(-8, 8)

        z = 0.3 * x + 0.2 * y + 5

        z += rng.normal(0, 0.01)

        pts.append([x, y, z])

    # Curved bump

    for _ in range(2000):

        theta = rng.uniform(0, 2 * np.pi)
        r = rng.uniform(0, 4)

        x = r * np.cos(theta)
        y = r * np.sin(theta)

        z = 2 * np.exp(-(r ** 2) / 8)

        z += rng.normal(0, 0.01)

        pts.append([x, y, z])

    pts = np.array(pts)

    simplifier = SurfaceSimplifier(
        tolerance=0.03
    )

    reps, regions = simplifier.simplify(pts)

    print()
    print("Original points :", len(pts))
    print("Representative points :", len(reps))
    print("Regions :", len(regions))
    print("Compression ratio :", len(pts) / len(reps))