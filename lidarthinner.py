import numpy as np

from simplifier import SurfaceSimplifier

# Point generators

def generate_flat_plane(rng, n=5000):
    return np.column_stack([
        rng.uniform(-20, 20, size=n),
        rng.uniform(-20, 20, size=n),
        rng.normal(0, 0.005, size=n)
    ])


def generate_tilted_plane(rng, n=3000):
    x = rng.uniform(-8, 8, size=n) + 30
    y = rng.uniform(-8, 8, size=n) + 30
    z = 0.3 * (x - 30) + 0.2 * (y - 30) + 5 + rng.normal(0, 0.01, size=n)
    return np.column_stack([x, y, z])


def generate_curved_bump(rng, n=2000):
    """Gaussian bump centered at (60,60)."""
    theta = rng.uniform(0, 2 * np.pi, size=n)
    r = rng.uniform(0, 4, size=n)
    x = r * np.cos(theta) + 60
    y = r * np.sin(theta) + 60
    z = 2 * np.exp(-(r ** 2) / 8) + rng.normal(0, 0.01, size=n)
    return np.column_stack([x, y, z])


def generate_flat_plus_bump(rng):
    # 2000 flat plane points and 2000 bump points
    flat = generate_flat_plane(rng, 2000)
    bump = generate_curved_bump(rng, 2000)
    return np.concatenate([flat, bump], axis=0)


def generate_ideal_plane(rng, n=5000):
    """Flat plane with z exactly 0 (no noise)."""
    return np.column_stack([
        rng.uniform(-20, 20, size=n),
        rng.uniform(-20, 20, size=n),
        np.zeros(n)
    ])


TESTS = [
    ("Flat plane", lambda rng: generate_flat_plane(rng, 5000)),
    ("Tilted plane", lambda rng: generate_tilted_plane(rng, 3000)),
    ("Curved bump", lambda rng: generate_curved_bump(rng, 2000)),
    ("Flat plane + bump", lambda rng: generate_flat_plus_bump(rng)),
    ("Ideal plane", lambda rng: generate_ideal_plane(rng, 5000)),
]

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    simplifier = SurfaceSimplifier(tolerance=0.03)
    for name, gen in TESTS:
        pts = gen(rng)
        triangles = simplifier.simplify(pts)
        bound_indices = sorted(set(idx for tri in triangles for idx in tri))
        print(f"\n{name}")
        print(f"Input points: {len(pts)}")
        print(f"Triangles: {len(triangles)}")
        print(f"Boundary indices: {len(bound_indices)}")
        print(f"Compression ratio: {len(pts)/len(bound_indices):.2f}")


"""
    lazpath = ""
    grid = BucketGrid(
    bucket_size=10.0 * _FEET_TO_METRES,
    bounds=(get_laz_bounds(lazpath)),
    directory="buckets",
    )

    for chunk in laz_to_bucket(
        grid,
        lazpath,
    ):
        print(f"loaded {len(chunk)} points")
        """