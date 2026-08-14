# Development Plan

## integration points
[X] Numpy: Planes 

[X] PDAL: heavy point-cloud I/O and filtering

[ ] SciPy: KD-tree / neighborhood searches (cKDTree?)

[ ] LandXML →  We can write a very small, schema-compliant TIN exporter around points and triangle faces. 

## steps

[X] integrate PDAL for LAS/LAZ input. (import, ready file for integrated use.)
[X] import SciPy.
[X] Review algorithm, brainstorm effective TIN generation.
[X] compare python to pseudocode 1.md.
[ ] fix code.
[ ] create schema-compliant tin exporter for LandXML. Make it clean.
[ ] make considerations around converting from polygons to triangles, as regular LandXML won't have a polygon exporter that works based on points, I think.
[ ] Tell the dev to look up landXML again.
[ ] make computation considerations. what happens if we load the thing with billions of points? will it handle that? if not we need to think of a paging solution that won't break our ideal triangle/polygon building.
[ ] 
[ ] 
[ ] 

# 
