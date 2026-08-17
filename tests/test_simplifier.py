from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from bucket_handler import BucketGrid
from simplifier import SurfaceSimplifier


# ---------------------------------------------------------------------------
# Point generators
# ---------------------------------------------------------------------------


def generate_flat_plane(rng, n=5000):
    return np.column_stack([
        rng.uniform(-20, 20, size=n),
        rng.uniform(-20, 20, size=n),
        rng.normal(0, 0.005, size=n),
    ])


def generate_tilted_plane(rng, n=3000):
    x = rng.uniform(-8, 8, size=n) + 30
    y = rng.uniform(-8, 8, size=n) + 30
    z = (
        0.3 * (x - 30)
        + 0.2 * (y - 30)
        + 5
        + rng.normal(0, 0.01, size=n)
    )
    return np.column_stack([x, y, z])


def generate_curved_bump(rng, n=2000):
    """Gaussian bump centered at (60, 60)."""
    theta = rng.uniform(0, 2 * np.pi, size=n)
    r = rng.uniform(0, 4, size=n)
    x = r * np.cos(theta) + 60
    y = r * np.sin(theta) + 60
    z = 2 * np.exp(-(r ** 2) / 8) + rng.normal(0, 0.01, size=n)
    return np.column_stack([x, y, z])


def generate_flat_plus_bump(rng):
    flat = generate_flat_plane(rng, 2000)
    bump = generate_curved_bump(rng, 2000)
    return np.concatenate([flat, bump], axis=0)


def generate_ideal_plane(rng, n=5000):
    """Flat plane with z exactly 0."""
    return np.column_stack([
        rng.uniform(-20, 20, size=n),
        rng.uniform(-20, 20, size=n),
        np.zeros(n),
    ])


TESTS = [
    ("Flat plane", lambda rng: generate_flat_plane(rng, 5000)),
    ("Tilted plane", lambda rng: generate_tilted_plane(rng, 3000)),
    ("Curved bump", lambda rng: generate_curved_bump(rng, 2000)),
    ("Flat plane + bump", generate_flat_plus_bump),
    ("Ideal plane", lambda rng: generate_ideal_plane(rng, 5000)),
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def get_xy_bounds(points: np.ndarray, padding: float = 1e-6):
    """Return valid BucketGrid XY bounds for a NumPy point cloud."""
    min_x = float(np.min(points[:, 0]))
    min_y = float(np.min(points[:, 1]))
    max_x = float(np.max(points[:, 0]))
    max_y = float(np.max(points[:, 1]))

    # Keep bounds strictly non-zero even for degenerate test data.
    if max_x <= min_x:
        max_x = min_x + padding
    if max_y <= min_y:
        max_y = min_y + padding

    return min_x, min_y, max_x, max_y


def count_used_points(grid: BucketGrid) -> int:
    """Count persistent used flags across every bucket."""
    total = 0

    for key in grid.return_all_bucket_keys():
        records = grid.load_bucket(key)
        if len(records) == 0:
            continue

        total += int(np.count_nonzero(records["used"]))

    return total


def dump_buckets(grid: BucketGrid, output_path: Path) -> None:
    """Write a labeled human-readable dump of all buckets after simplification."""
    with output_path.open("w", encoding="utf-8") as f:
        for key in grid.return_all_bucket_keys():
            records = grid.load_bucket(key)
            bounds = grid.get_bucket_bounds(key)

            f.write("=" * 80 + "\n")
            f.write(f"BUCKET {key}\n")
            f.write(f"BOUNDS: {bounds}\n")
            f.write(f"POINT COUNT: {len(records)}\n")
            f.write("=" * 80 + "\n")

            if len(records) == 0:
                f.write("(empty)\n\n")
                continue

            for local_index, record in enumerate(records):
                f.write(
                    f"[{local_index:6d}] "
                    f"X={record['x']:.6f}, "
                    f"Y={record['y']:.6f}, "
                    f"Z={record['z']:.6f}, "
                    f"USED={bool(record['used'])}\n"
                )

            f.write("\n")


def run_test(
    name: str,
    points: np.ndarray,
    *,
    bucket_size: float,
    tolerance: float,
    root_directory: Path,
) -> None:
    """Create a fresh grid, simplify it, and print useful diagnostics."""

    safe_name = name.lower().replace(" ", "_").replace("+", "plus")
    bucket_directory = root_directory / safe_name

    # Bucket files are append-only, so every test must start from a clean directory.
    if bucket_directory.exists():
        shutil.rmtree(bucket_directory)

    bounds = get_xy_bounds(points)

    grid = BucketGrid(
        bounds=bounds,
        directory=bucket_directory,
        bucket_size=bucket_size,
    )

    # Store the generated point cloud in the exact same disk-backed format that
    # the simplifier will operate on.
    grid.add_points(points)

    before_used = count_used_points(grid)

    simplifier = SurfaceSimplifier(
        bucket_grid=grid,
        tolerance=tolerance,
    )

    triangles = simplifier.simplify()

    after_used = count_used_points(grid)

    # Triangle.indices are global indices in the simplifier's loaded point array.
    vertex_indices = {
        int(index)
        for triangle in triangles
        for index in triangle.indices
    }

    dump_path = root_directory / f"{safe_name}_bucket_dump.txt"
    dump_buckets(grid, dump_path)

    print(f"\n{name}")
    print("-" * len(name))
    print(f"Input points:       {len(points)}")
    print(f"Bucket grid:        {grid.shape[0]} x {grid.shape[1]}")
    print(f"Triangles:          {len(triangles)}")
    print(f"Unique vertices:    {len(vertex_indices)}")
    print(f"Used before:        {before_used}")
    print(f"Used after:         {after_used}")
    print(f"Unused after:       {len(points) - after_used}")

    if len(vertex_indices) > 0:
        print(
            "Point/vertex ratio: "
            f"{len(points) / len(vertex_indices):.2f}"
        )
    else:
        print("Point/vertex ratio: n/a")

    print(
        "Coverage:            "
        f"{100.0 * after_used / len(points):.2f}%"
    )
    print(f"Bucket dump:        {dump_path}")


# ---------------------------------------------------------------------------
# Run tests
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    rng = np.random.default_rng(0)

    output_root = Path("simplifier_test_output")
    output_root.mkdir(parents=True, exist_ok=True)

    # Smaller than the old 100-unit bucket size so these synthetic clouds
    # actually exercise spatial partitioning across multiple buckets.
    bucket_size = 10.0
    tolerance = 0.03

    for name, generator in TESTS:
        points = np.asarray(generator(rng), dtype=np.float64)

        run_test(
            name,
            points,
            bucket_size=bucket_size,
            tolerance=tolerance,
            root_directory=output_root,
        )