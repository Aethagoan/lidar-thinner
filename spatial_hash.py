import numpy as np
from collections import defaultdict
from math import floor
from cell import Cell

class SpatialHash:
    """Spatial hash grid that buckets indices into 3‑D cells."""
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
