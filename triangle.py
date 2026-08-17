import numpy as np
from plane import Plane

class Triangle:
    """Triangle based region on a 3‑point plane.

    The region stores exactly three vertex indices.  A plane is fitted to
    those vertices.  Points are accepted if they lie within *tolerance* of
    that plane **and** project inside the triangle on the plane.
    """

    def __init__(self, points, indices):
        p0, p1, p2 = [points[i] for i in indices]
        self.vertices = [p0, p1, p2]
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

    def check_point_inside_triangle(self, point):
        def cross(p1, p2, p3):
            # Cross product of (p2 - p1) and (p3 - p1)
            return (
                (p2[0] - p1[0]) * (p3[1] - p1[1])
                - (p2[1] - p1[1]) * (p3[0] - p1[0])
            )

        d1 = cross(self.vertices[0], self.vertices[1], p)
        d2 = cross(self.vertices[1], self.vertices[2], p)
        d3 = cross(self.vertices[2], self.vertices[0], p)

        has_negative = d1 < 0 or d2 < 0 or d3 < 0
        has_positive = d1 > 0 or d2 > 0 or d3 > 0

        return not (has_negative and has_positive)
            return False

    def check_point_in_tolerance(self, point, tolerance):
        # distance to plane
        d = self.plane.distance(point)
        if d > tolerance:
            return False
        # For uniform plane test, accept all points within tolerance
        return True
