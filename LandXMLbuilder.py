import numpy as np
from scipy.spatial import Delaunay


def build_tin(triangles, **kwargs):
    """Return a Delaunay triangulation of *points*.

    Parameters
    ----------
    points : (N, 3) array‑like
        Input points.

    Returns
    -------
    simplices : (M, 3) int array
        Indices of points forming each triangle.
    """
    points = np.asarray(points)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points must be an (N, 3) array")
    tri = Delaunay(points)
    return tri.simplices

# Example usage when run as a script
if __name__ == "__main__":
    # Simple random test
    rng = np.random.default_rng(0)
    pts = rng.uniform(-10, 10, size=(100, 3))
    tris = build_tin(pts)
    print("Generated", len(tris), "triangles")
