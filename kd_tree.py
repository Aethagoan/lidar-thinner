import numpy as np
# Use scipy KDTree if available, otherwise a simple fallback
try:
    from scipy.spatial import KDTree
except Exception:  # pragma: no cover
    KDTree = None


class KDTreeWrapper:
    """Lightweight wrapper around scipy.spatial.KDTree.

    The wrapper builds a tree from a set of points and exposes a
    :meth:`query_radius` method that returns indices of points within a
    specified Euclidean distance of a query point.
    """

    def __init__(self, points: np.ndarray):
        """Build the KD‑tree from *points*.

        Parameters
        ----------
        points
            Array of shape (N, 3) holding 3‑D coordinates.
        """
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError("points must be an (N, 3) array")
        self._points = np.asarray(points)
        if KDTree is not None:
            self._tree = KDTree(points)
        else:
            # Naïve fallback – no tree, compute distances on demand
            self._tree = None

    def query_radius(self, point: np.ndarray, radius: float):
        """Return indices of points within *radius* of *point*.

        Parameters
        ----------
        point
            1‑D array of length 3.
        radius
            Non‑negative distance.

        Returns
        -------
        list[int]
            Indices of all points whose Euclidean distance to *point*
            does not exceed *radius*.
        """
        if radius < 0:
            raise ValueError("radius must be non‑negative")
        point = np.asarray(point)
        if point.ndim != 1 or point.size != 3:
            raise ValueError("point must be a 1‑D array of length 3")
        if self._tree is not None:
            indices = self._tree.query_ball_point(point, r=radius)
        else:
            # Compute distances manually
            dists = np.linalg.norm(self._points - point, axis=1)
            indices = np.where(dists <= radius)[0].tolist()
        return indices
