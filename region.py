import numpy as np
from plane import Plane

class Region:
    def __init__(self):
        self.indices = []
        self.points = []
        self.plane = None

    def add(self, index, point):
        """Add a point to the region, updating the best‑fit plane incrementally."""
        self.indices.append(index)
        self.points.append(point)
        # update cumulative sums used for incremental plane computation
        if not hasattr(self, "_sum"):
            self._sum = np.zeros(3)
            self._sum_outer = np.zeros((3, 3))
            self._count = 0
        self._sum += np.asarray(point, dtype=float)
        self._sum_outer += np.outer(point, point)
        self._count += 1
        if self._count >= 3:
            # recompute plane from cumulative data
            centroid = self._sum / self._count
            cov = (self._sum_outer / self._count) - np.outer(centroid, centroid)
            # the normal is the eigenvector of smallest eigenvalue
            _, eigvecs = np.linalg.eigh(cov)
            normal = eigvecs[:, 0]
            normal /= np.linalg.norm(normal)
            self.plane = Plane(normal, centroid)

    def accepts(self, point, tolerance):
        """Check if the current plane accepts the point within tolerance."""
        if self.plane is None:
            return True
        return self.plane.distance(point) < tolerance

    @property
    def centroid(self):
        return np.mean(self.points, axis=0)
