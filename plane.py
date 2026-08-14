import numpy as np

class Plane:
    """Represent a plane in 3‑D space.

    Normal is automatically normalised. ``d`` is the plane offset.
    """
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
