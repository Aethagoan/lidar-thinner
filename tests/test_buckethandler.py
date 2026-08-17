from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from bucket_handler import *


lazpath = "./tests/simple.laz"
grid = BucketGrid(
    bucket_size=100.0,
    bounds=(get_laz_bounds(lazpath)),
    directory="buckets",
)

for chunk in laz_to_bucket(
    grid,
    lazpath,
):
    print(f"\nloaded {len(chunk)} points\n")