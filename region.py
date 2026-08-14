import numpy as np
from plane import Plane

class Region:
    def __init__(self):
        self.indices = []
        self.points = []
        self.plane = None
        self._sum = np.zeros(3)
        self._sum_outer = np.zeros((3, 3))
        self._count = 0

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
        """Check whether adding *point* keeps all existing points within *tolerance*.

        Uses the incremental sums to compute the new best‑fit plane that would
        include the candidate point and tests all points (old + new).  If the
        maximum signed distance exceeds *tolerance* the point is rejected.
        """
        # If we don't yet have enough points to define a plane, accept.
        if self._count < 2:
            return True
        # Candidate sums
        cand_sum = self._sum + point
        cand_sum_outer = self._sum_outer + np.outer(point, point)
        cand_count = self._count + 1
        if cand_count < 3:
            return True
        cand_centroid = cand_sum / cand_count
        cand_cov = (cand_sum_outer / cand_count) - np.outer(cand_centroid, cand_centroid)
        _, eigvecs = np.linalg.eigh(cand_cov)
        cand_normal = eigvecs[:, 0]
        cand_normal /= np.linalg.norm(cand_normal)
        cand_d = -np.dot(cand_normal, cand_centroid)
        # compute distances for all points (including candidate)
        # use numpy array of points
        all_points = np.vstack([np.asarray(self.points), point])
        signed = np.dot(cand_normal, all_points) + cand_d
        if np.abs(signed).max() > tolerance:
            return False
        return True

    @property
    def centroid(self):
        return np.mean(self.points, axis=0)

    # ---- new boundary detection ----
    def boundary_indices(self):
        """Return indices of points on the convex hull of the region projected onto its plane."""
        if self.plane is None:
            return list(self.indices)
        origin = -self.plane.d * self.plane.normal
        if abs(self.plane.normal[0]) < 0.99:
            tmp = np.array([1, 0, 0])
        else:
            tmp = np.array([0, 1, 0])
        basis1 = np.cross(self.plane.normal, tmp)
        basis1 /= np.linalg.norm(basis1)
        basis2 = np.cross(self.plane.normal, basis1)
        pts = np.asarray(self.points)
        u = np.dot(pts - origin, basis1)
        v = np.dot(pts - origin, basis2)
        uv = np.column_stack((u, v))
        n = len(uv)
        if n < 2:
            # With fewer than 2 points, return all indices
            return list(self.indices)
        if n == 2:
            return list(self.indices)
        # 2‑D convex hull via monotone chain
        # sort by u then v
        order = np.lexsort((v, u))
        sorted_uv = uv[order]
        def cross(o, a, b):
            return (a[0]-o[0])*(b[1]-o[1]) - (a[1]-o[1])*(b[0]-o[0])
        lower = []
        for i in range(n):
            while len(lower) >= 2 and cross(sorted_uv[lower[-2]], sorted_uv[lower[-1]], sorted_uv[i]) <= 0:
                lower.pop()
            lower.append(i)
        upper = []
        for i in range(n-1, -1, -1):
            while len(upper) >= 2 and cross(sorted_uv[upper[-2]], sorted_uv[upper[-1]], sorted_uv[i]) <= 0:
                upper.pop()
            upper.append(i)
        hull_idx = lower[:-1] + upper[:-1]
        # Map back to original indices
        hull_uv_indices = order[hull_idx]
        return [self.indices[i] for i in hull_uv_indices]
