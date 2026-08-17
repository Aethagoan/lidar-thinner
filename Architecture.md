# Tin/Tinning
The tin.py will contain a schema compliant LandXML exporter, it's input is a set of triangle objects.
First it takes all of the triangles and gets all verticies and puts all of those points into a list at the top of the schema,
then it passes the triangles again and makes the triangle list below in the schema for export.
Finally it should save a LandXML file.

# Spacial Partitioning
we will define grid geometry for partitioning points into buckets to reduce the amount of unneccessary point and plane-checks. The partitioning should load points into temporary bucket files which can be reloaded into memory.

# Simplifier: Triangle Creation Algorithm
## abstract:
- triangles begin with a baseline, this is because the neighboring triangles we look for after we find a valid triangle will use the sides of the triangle as a starting point.
- from the baseline of any triangle, we also need to define a 'normal vector'/direction away from the line that we are searching, because given a baseline, we should not search backwards into triangles *behind* this one, as they are likely already defined.
- using the baseline, we find the furthest point in then baseline's searchable direction (normal vector) and begin a triangle check using the 2 baseline points and this furthest point.
#### triangle check:
- We calculate the plane of the new triangle.
- We look at points and determine if the point we are looking at is inside the triangle. if it is not inside the triangle, we skip it.
- If it is inside the triangle, we calculate the distance of the point to the plane. If the point is inside the tolerance of the plane, we check the next point.
- If the point is outside of a tolerance, this triangle would contain a point that is outside of geometry, so we must shift gears. Choose this point as a new corner for a triangle (adjust the nearest corner to this point), and start a new triangle check.

## practical starting points:

- find the southmost-then-westmost point.
- find the southmost-then-eastmost point.
- use these two points as a starting baseline, and then pick the northmost-then-eastmost point.
(probably should use buckets for this so you don't have to check every single point)


## optimizations
- spacial partitioning into square buckets.
- create a function that takes in the corners of a triangle and returns (references or names of) buckets that overlap the geometry of the triangle, and then go through the buckets one at a time from that list, checking the points inside them against the triangle.

