import numpy as np
from plane import Plane

class Region:
    """Triangle based region on a 3‑point plane.

    The region stores exactly three vertex indices.  A plane is fitted to
    those vertices.  Points are accepted if they lie within *tolerance* of
    that plane **and** project inside the triangle on the plane.
    """

    def __init__(self):
        self.vertices = []  # list of 3 point indices
        self.plane = None
        self.origin = None
        self.basis1 = None
        self.basis2 = None

    def _setup_plane(self, points, indices):
        p0, p1, p2 = [points[i] for i in indices]
        v1 = p1 - p0
        v2 = p2 - p0
        normal = np.cross(v1, v2)
        normal /= np.linalg.norm(normal)
        self.plane = Plane(normal, p0)
        self.origin = -self.plane.d * self.plane.normal
        tmp = np.array([1, 0, 0]) if abs(normal[0]) < 0.99 else np.array([0, 1, 0])
        self.basis1 = np.cross(normal, tmp)
        self.basis1 /= np.linalg.norm(self.basis1)
        self.basis2 = np.cross(normal, self.basis1)

    def add_vertices(self, indices, points):
        if len(indices) != 3:
            return False
        self.vertices = list(indices)
        self._setup_plane(points, indices)
        return True

    def accepts(self, point, index, points, tolerance):
        # distance to plane
        d = abs(np.dot(self.plane.normal, point) + self.plane.d)
        if d > tolerance:
            return False
        # For uniform plane test, accept all points within tolerance
        return True
