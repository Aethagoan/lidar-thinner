import numpy as np

from simplifier import SurfaceSimplifier

# Demo
if __name__ == "__main__":
    rng = np.random.default_rng(0)

    pts = []

    # Flat plane
    for _ in range(5000):
        x = rng.uniform(-20, 20)
        y = rng.uniform(-20, 20)
        z = rng.normal(0, 0.005)
        pts.append([x, y, z])

    # Tilted plane
    for _ in range(3000):
        x = rng.uniform(-8, 8)
        y = rng.uniform(-8, 8)
        z = 0.3 * x + 0.2 * y + 5
        z += rng.normal(0, 0.01)
        pts.append([x, y, z])

    # Curved bump
    for _ in range(2000):
        theta = rng.uniform(0, 2 * np.pi)
        r = rng.uniform(0, 4)
        x = r * np.cos(theta)
        y = r * np.sin(theta)
        z = 2 * np.exp(-(r ** 2) / 8)
        z += rng.normal(0, 0.01)
        pts.append([x, y, z])

    pts = np.array(pts)

    simplifier = SurfaceSimplifier(tolerance=0.03)
    reps, regions = simplifier.simplify(pts)

    print()
    print("Original points ", len(pts))
    print("Representative points ", len(reps))
    print("Regions ", len(regions))
    print("Compression ratio ", len(pts) / len(reps))
