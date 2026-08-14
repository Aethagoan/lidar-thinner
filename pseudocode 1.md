

spatial partion pass

start at a point, grow outwards trying to find things in the same plane.

do best to not look over a point twice.

```psuedocode

create plane, consider first three points.

look at next nearest point to previously considered point in what could be described as a branching breadth-first search.

if the point is in the plane, it is 'accepted' towards the goal of building a bounded plane.

organize the points into various regions (polygon or triangle bounded planes) that share tolerance of a plane.

do this until the whole tree, graph, or structure is parsed by the algorithm into different regions.

```

