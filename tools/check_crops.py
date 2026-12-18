"""Find crops with twin face centres (< 1e-3 mm) or near-zero-area faces."""
import os
import glob, json, sys
from multiprocessing import Pool
import numpy as np, vtk
from vtk.util.numpy_support import vtk_to_numpy
from scipy.spatial import cKDTree

BASE = os.environ.get("TOOTHLD_DATA_ROOT", os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "dataset", "dataset")))


def check(p):
    r = vtk.vtkXMLPolyDataReader(); r.SetFileName(p); r.Update(); m = r.GetOutput()
    v = vtk_to_numpy(m.GetPoints().GetData()).astype(np.float32)
    f = vtk_to_numpy(m.GetPolys().GetConnectivityArray()).reshape(-1, 3)
    c = v[f].mean(1)
    twins = len(cKDTree(c).query_pairs(1e-3))
    a = np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1) / 2
    return p, twins, int((a < 1e-4).sum()), len(f)


if __name__ == "__main__":
    files = sorted(glob.glob(BASE + r"\tooth_crops_paper\*\tooth_*.vtp"))
    with Pool(12) as pool:
        res = pool.map(check, files, chunksize=50)
    bad = [r for r in res if r[1] or r[2]]
    scans = sorted({r[0].split("\\")[-2] for r in bad})
    faces = np.array([r[3] for r in res])
    print("crops", len(res), "| bad crops", len(bad), "| scans affected", len(scans),
          "| faces min/max", faces.min(), faces.max())
    for r in bad[:5]:
        print(r)
    json.dump(scans, open(sys.argv[1], "w"))
