import pdal
import json
import numpy as np

def load_point_cloud(file_path):
    """Load a LAS/LAZ file using PDAL and return points as a numpy array of shape (N,3)."""
    # Build a simple pipeline that only reads the file.
    pipeline_json = json.dumps([{
        "type": "readers.las",
        "filename": file_path
    }])
    pipeline = pdal.Pipeline(pipeline_json)
    pipeline.execute()
    arrays = pipeline.arrays
    if not arrays:
        raise ValueError("No data loaded from PDAL pipeline")
    # PDAL returns structured arrays with fields X, Y, Z (and others).
    # We extract only the spatial coordinates.
    arr = arrays[0]
    if set(["X", "Y", "Z"]).issubset(arr.dtype.names):
        points = arr["X"], arr["Y"], arr["Z"]
        return np.vstack(points).T
    else:
        raise ValueError("PDAL output missing X,Y,Z fields")
