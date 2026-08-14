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
        # project to 2D
        u = np.dot(point - self.origin, self.basis1)
        v = np.dot(point - self.origin, self.basis2)
        # triangle vertices in 2D
        verts = np.asarray([points[i] for i in self.vertices])
        v0 = np.dot(verts[1] - self.origin, self.basis1)
        v0y = np.dot(verts[1] - self.origin, self.basis2)
        v1 = np.dot(verts[2] - self.origin, self.basis1)
        v1y = np.dot(verts[2] - self.origin, self.basis2)
        A = np.array([0.0, 0.0])
        B = np.array([v0, v0y])
        C = np.array([v1, v1y])
        P = np.array([u, v])
        denom = (B[1]-C[1])*(A[0]-C[0]) + (C[0]-B[0])*(A[1]-C[1])
        if denom == 0:
            return False
        w1 = ((B[1]-C[1])*(P[0]-C[0]) + (C[0]-B[0])*(P[1]-C[1])) / denom
        w2 = ((C[1]-A[1])*(P[0]-C[0]) + (A[0]-C[0])*(P[1]-C[1])) / denom
        w3 = 1 - w1 - w2
        return (w1 >= 0) and (w2 >= 0) and (w3 >= 0)
