import numpy as np

from plane import Plane


class Triangle:
    """
    Triangle defined by three points from a point cloud.

    Stores:
        indices  - indices into the source point array
        vertices - XYZ coordinates of the three corners
        plane    - fitted triangle plane
    """

    def __init__(self, points, indices):
        if len(indices) != 3:
            raise ValueError(
                "Triangle requires exactly three indices"
            )

        self.indices = [int(i) for i in indices]

        self.vertices = np.asarray(
            [points[i] for i in self.indices],
            dtype=np.float64,
        )

        p0, p1, p2 = self.vertices

        v1 = p1 - p0
        v2 = p2 - p0

        normal = np.cross(v1, v2)
        normal_length = np.linalg.norm(normal)

        if normal_length <= 1e-12:
            raise ValueError(
                "Triangle vertices are collinear"
            )

        normal /= normal_length

        self.plane = Plane(normal, p0)

        # Use p0 as the local coordinate-system origin.
        self.origin = p0

        # v1 lies in the triangle plane, so it makes a natural
        # first basis vector.
        self.basis1 = v1 / np.linalg.norm(v1)

        self.basis2 = np.cross(
            normal,
            self.basis1,
        )

        self.basis2 /= np.linalg.norm(
            self.basis2
        )

    def _project_to_2d(self, point):
        """
        Project an XYZ point onto the triangle's local 2-D coordinate
        system.
        """

        relative = (
            np.asarray(point, dtype=np.float64)
            - self.origin
        )

        return np.array(
            [
                np.dot(relative, self.basis1),
                np.dot(relative, self.basis2),
            ]
        )

    def check_point_inside_triangle(self, point):
        """
        Return True when the point's projection onto the triangle plane
        lies inside or on the triangle boundary.
        """

        a = self._project_to_2d(
            self.vertices[0]
        )

        b = self._project_to_2d(
            self.vertices[1]
        )

        c = self._project_to_2d(
            self.vertices[2]
        )

        p = self._project_to_2d(point)

        def cross_2d(p1, p2, p3):
            return (
                (p2[0] - p1[0])
                * (p3[1] - p1[1])
                -
                (p2[1] - p1[1])
                * (p3[0] - p1[0])
            )

        d1 = cross_2d(a, b, p)
        d2 = cross_2d(b, c, p)
        d3 = cross_2d(c, a, p)

        epsilon = 1e-12

        has_negative = (
            d1 < -epsilon
            or d2 < -epsilon
            or d3 < -epsilon
        )

        has_positive = (
            d1 > epsilon
            or d2 > epsilon
            or d3 > epsilon
        )

        return not (
            has_negative
            and has_positive
        )

    def check_point_in_tolerance(
        self,
        point,
        tolerance,
    ):
        """
        Return True if the point is within tolerance of the triangle
        plane.
        """

        distance = abs(
            self.plane.distance(point)
        )

        return distance <= tolerance

    def accepts(
        self,
        point,
        tolerance,
    ):
        """
        Point must both project inside the triangle and lie within
        tolerance of its plane.
        """

        if not self.check_point_inside_triangle(
            point
        ):
            return False

        return self.check_point_in_tolerance(
            point,
            tolerance,
        )