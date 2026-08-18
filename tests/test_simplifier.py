from __future__ import annotations

import shutil
import sys
from pathlib import Path
import time

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from bucket_handler import *
from simplifier import SurfaceSimplifier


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
    lazpath,
    bucket_size:float,
    tolerance: float,
    output_path: Path,
) -> None:
    """Create a fresh grid, simplify it, and print useful diagnostics."""

    # Bucket files are append-only, so every test must start from a clean directory.
    if output_path.exists():
        shutil.rmtree(output_path)

    grid = BucketGrid(
        bounds=get_laz_bounds(lazpath),
        directory=output_path,
        bucket_size=bucket_size
    )

    laz_to_bucket(grid, lazpath)

    total_points = 0
    nonempty_buckets = 0
    largest_bucket = 0

    for key in grid.return_all_bucket_keys():
        records = grid.load_bucket(key)
        count = len(records)

        total_points += count

        if count > 0:
            nonempty_buckets += 1
            largest_bucket = max(largest_bucket, count)

    print("Total points:", total_points)
    print("Total buckets:", grid.shape[0] * grid.shape[1])
    print("Non-empty buckets:", nonempty_buckets)
    print("Largest bucket:", largest_bucket)

    input("Press Enter to continue...")

    simplifier = SurfaceSimplifier(
        bucket_grid=grid,
        tolerance=tolerance,
    )

    before_used = count_used_points(grid)

    print("starting simplifier")
    start_time = time.perf_counter()

    triangles = simplifier.simplify()

    end_time = time.perf_counter()
    elapsed = end_time - start_time
    print(f"done! in {elapsed:.4f} seconds")
    after_used = count_used_points(grid)

    # Triangle.indices are global indices in the simplifier's loaded point array.
    vertex_indices = {
        int(index)
        for triangle in triangles
        for index in triangle.indices
    }

    dump_path = Path(f"{output_path}/bucket_dump.txt")
    dump_buckets(grid, dump_path)

    print(f"\n{name}")
    print("-" * len(name))
    print(f"Bucket grid:        {grid.shape[0]} x {grid.shape[1]}")
    print(f"Triangles:          {len(triangles)}")
    print(f"Unique vertices:    {len(vertex_indices)}")
    print(f"Used before:        {before_used}")
    print(f"Used after:         {after_used}")
    print(f"Bucket dump:        {dump_path}")





if __name__ == "__main__":
    rng = np.random.default_rng(0)

    output_path = Path("simplifier_test_output")
    output_path.mkdir(parents=True, exist_ok=True)

    run_test(
        name="simple laz test",
        lazpath="./tests/simple.laz",
        tolerance=0.03,
        bucket_size=500.0,
        output_path=output_path,
    )