from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from bucket_handler import *

output_path="./bucket_test_output"
lazpath = "./tests/simple.laz"
grid = BucketGrid(
    bucket_size=100.0,
    bounds=(get_laz_bounds(lazpath)),
    directory=output_path,
)

for chunk in laz_to_bucket(
    grid,
    lazpath,
):
    print(f"\nloaded {len(chunk)} points\n")

# ------------------------------------------------------------------
# Export all bucket contents for inspection
# ------------------------------------------------------------------

output_path = Path(output_path + "/bucket_dump.txt")

with output_path.open("w") as f:
    for key in grid.return_all_bucket_keys():
        points = grid.load_bucket(key)
        bounds = grid.get_bucket_bounds(key)

        f.write("=" * 70 + "\n")
        f.write(f"BUCKET {key}\n")
        f.write(f"BOUNDS: {bounds}\n")
        f.write(f"POINT COUNT: {len(points)}\n")
        f.write("=" * 70 + "\n")

        if len(points) == 0:
            f.write("(empty)\n\n")
            continue

        for index, record in enumerate(points):
            f.write(
                f"[{index:6d}] "
                f"X={record['x']:.6f}, "
                f"Y={record['y']:.6f}, "
                f"Z={record['z']:.6f}, "
                f"USED={bool(record['used'])}\n"
            )

        f.write("\n")

print(f"Bucket dump written to: {output_path.resolve()}")