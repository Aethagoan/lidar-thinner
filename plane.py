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

    def distance(self, point):
        return abs(np.dot(self.normal, point) + self.d)
