# Quickstart

## 1. Install dependencies

```bash
pip install numpy pdal
```

* `numpy` – for array math.
* `pdal` – the C++ library wrapped by the Python package.

## 2. Run the demo

```bash
python lidarthinner.py
```

It will generate a synthetic point cloud, simplify it, and print:

```
Original points      N
Representative points M
Regions             K
Compression ratio   N/M
```

## 3. Load an actual LAS/LAZ file

```python
from pdal_loader import load_point_cloud
points = load_point_cloud("path/to/file.las")
# points is a (N,3) NumPy array
```

You can then feed `points` to `SurfaceSimplifier.simplify(points)`.

---

The project is split into small, single‑responsibility modules: `plane.py`, `cell.py`, `spatial_hash.py`, `region.py`, and `simplifier.py`. The main script `lidarthinner.py` demonstrates how to use them.
