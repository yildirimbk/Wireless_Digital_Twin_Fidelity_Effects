"""
campaign1_common.py
===================
Settings and helpers shared by the Manuscript 1 metric scripts.

Data layout (Zenodo release, unzipped into data/campaign1/):
    paths/{Loc1,Loc2,Loc3}/C{1..6}/{band}/rx{id:04d}_seed{s}.npz
    paths/MapWide/C{1..6}/{band}/link{id:05d}_seed{s}.npz
"""

import os
import re
import glob
from multiprocessing import Pool

REGIONS = ["Loc1", "Loc2", "Loc3", "MapWide"]
REGION_NAME = {"Loc1": "R1", "Loc2": "R2", "Loc3": "R3", "MapWide": "Map-wide"}
REGION_TEX = {"Loc1": r"$\mathrm{R_1}$", "Loc2": r"$\mathrm{R_2}$",
              "Loc3": r"$\mathrm{R_3}$", "MapWide": "Map-wide"}

CONDITIONS = ["C1", "C2", "C3", "C4", "C5", "C6"]
SCEN_NAME = {f"C{i}": f"S{i}" for i in range(1, 7)}
SCEN_TEX = {f"C{i}": rf"$\mathrm{{S_{i}}}$" for i in range(1, 7)}

BANDS = ["3p5GHz", "13GHz", "28GHz", "60GHz"]
BAND_LABEL = {"3p5GHz": "3.5 GHz", "13GHz": "13 GHz", "28GHz": "28 GHz", "60GHz": "60 GHz"}

# Link budget for the detection threshold T_f = P_noise,f + SNR_req - EIRP_f
EIRP_DBM = {"3p5GHz": 30.0, "13GHz": 43.9, "28GHz": 52.0, "60GHz": 59.0}
SNR_REQ_DB = 0.0

ID_RE = re.compile(r"(?:rx|link)(\d+)_seed(\d+)\.npz$")


def add_common_args(ap):
    """Arguments shared by every script."""
    ap.add_argument("--data-root", default="data/campaign1/paths",
                    help="folder holding Loc1, Loc2, Loc3, MapWide")
    ap.add_argument("--out-root", default="manuscript1_outputs",
                    help="main output folder shared by all scripts")
    ap.add_argument("--workers", type=int, default=os.cpu_count(),
                    help="parallel processes for reading the files")


def link_files(folder):
    """(link id, seed, file path) for every NPZ in one region/scenario/band folder."""
    out = []
    for f in sorted(glob.glob(os.path.join(folder, "*.npz"))):
        m = ID_RE.search(os.path.basename(f))
        if m:
            out.append((int(m.group(1)), int(m.group(2)), f))
    if not out:
        raise FileNotFoundError(f"no NPZ files in {folder}")
    return out


def threshold_db(meta, band):
    """Absolute detection threshold T_f (dB) of one link."""
    return float(meta["noise_floor_dbm"]) + SNR_REQ_DB - EIRP_DBM[band]


def jobs(data_root, bands, regions=REGIONS, conditions=CONDITIONS):
    """One job per region/scenario/band folder."""
    return [(r, b, c, os.path.join(data_root, r, c, b))
            for r in regions for b in bands for c in conditions]


def run_parallel(func, job_list, workers):
    with Pool(workers) as pool:
        return pool.map(func, job_list)


def out_dir(out_root, name):
    d = os.path.join(out_root, name)
    os.makedirs(d, exist_ok=True)
    return d
