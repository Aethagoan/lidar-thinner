import laspy

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

lazpath = "./tests/simple.laz"

with laspy.open(lazpath) as reader:
    print("LAZ point count:", reader.header.point_count)
    print("LAZ mins:", reader.header.mins)
    print("LAZ maxs:", reader.header.maxs)