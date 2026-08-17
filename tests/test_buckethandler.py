import BucketGrid

lazpath = "./simple.laz"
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