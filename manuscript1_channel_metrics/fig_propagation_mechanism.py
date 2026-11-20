"""
fig_propagation_mechanism.py
============================
Share of links whose dominant (strongest) path is LoS, reflection, diffraction,
or scattering, per scenario (S1 to S6), region, and band.

Reads the released Campaign 1 path data directly (no intermediate files).

Classification of the dominant path, from its interaction codes
(0 none, 1 specular reflection, 2 diffuse reflection, 8 diffraction):
    no interaction           -> LoS
    any diffraction          -> Diff
    else any diffuse bounce  -> Scat
    else (reflections only)  -> Refl
The type of a link is the majority vote over its seeds. A tie (all seeds
differ) is resolved by the seed with the strongest dominant path.
Links without any path are excluded from the shares and reported.

Usage
-----
    python fig_propagation_mechanism.py --data-root campaign1/paths
    python fig_propagation_mechanism.py --data-root campaign1/paths --freqs 3p5GHz 13GHz 28GHz 60GHz

Outputs (in --out-root/propagation_mechanism)
----------------------
    propagation_mechanism.png / .eps    the figure
    propagation_mechanism_shares.csv    the plotted shares (%)
"""

import os
import re
import glob
import argparse
from collections import Counter
from multiprocessing import Pool

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe

# ------------------------------------------------------------------------------
# Settings
# ------------------------------------------------------------------------------
REGIONS = ["Loc1", "Loc2", "Loc3", "MapWide"]
REGION_LABEL = {"Loc1": r"$\mathrm{R_1}$", "Loc2": r"$\mathrm{R_2}$",
                "Loc3": r"$\mathrm{R_3}$", "MapWide": "Map-wide"}

CONDITIONS = ["C1", "C2", "C3", "C4", "C5", "C6"]
SCEN_LABEL = {f"C{i}": rf"$\mathrm{{S_{i}}}$" for i in range(1, 7)}

BAND_LABEL = {"3p5GHz": "3.5 GHz", "13GHz": "13 GHz", "28GHz": "28 GHz", "60GHz": "60 GHz"}

MECH_ORDER = ["LoS", "Refl", "Diff", "Scat"]
MECH_COLOR = {"LoS": "#66C2A5", "Refl": "#FC8D62", "Diff": "#8DA0CB", "Scat": "#E78AC3"}

CODE_SPEC, CODE_DIFFUSE, CODE_DIFFRACTION = 1, 2, 8
MIN_LABEL_PCT = 4.0          # segments below this share are not labeled
FIG_NAME = "propagation_mechanism"   # subfolder inside the main output folder

ID_RE = re.compile(r"(?:rx|link)(\d+)_seed(\d+)\.npz$")


# ------------------------------------------------------------------------------
# Dominant-path type
# ------------------------------------------------------------------------------
def classify(codes):
    """Mechanism of one path from its interaction codes (array of length depth)."""
    codes = codes[codes != 0]
    if codes.size == 0:
        return "LoS"
    if (codes == CODE_DIFFRACTION).any():
        return "Diff"
    if (codes == CODE_DIFFUSE).any():
        return "Scat"
    if (codes == CODE_SPEC).all():
        return "Refl"
    raise ValueError(f"unexpected interaction codes {codes}")


def dominant_type(npz_path):
    """Returns (type, dominant path power) for one link and seed."""
    d = np.load(npz_path, allow_pickle=True)
    a = np.asarray(d["a"])
    if a.size == 0:
        return None, -np.inf
    p = np.abs(a) ** 2
    i = int(np.argmax(p))
    return classify(np.asarray(d["interactions"])[:, i]), float(p[i])


def link_types(folder):
    """Seed-majority dominant type per link in one region/scenario/band folder."""
    per_link = {}
    for f in glob.glob(os.path.join(folder, "*.npz")):
        m = ID_RE.search(os.path.basename(f))
        if m is None:
            continue
        per_link.setdefault(int(m.group(1)), []).append(dominant_type(f))

    types = {}
    for link, seeds in per_link.items():
        valid = [(t, p) for t, p in seeds if t is not None]
        if not valid:
            types[link] = None
            continue
        counts = Counter(t for t, _ in valid)
        top = max(counts.values())
        tied = {t for t, c in counts.items() if c == top}
        types[link] = max((x for x in valid if x[0] in tied), key=lambda x: x[1])[0]
    return types


# ------------------------------------------------------------------------------
# Main
# ------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default="data/campaign1/paths",
                    help="folder holding Loc1, Loc2, Loc3, MapWide")
    ap.add_argument("--freqs", nargs="+", default=["3p5GHz", "60GHz"],
                    choices=list(BAND_LABEL), help="bands to plot, one row each")
    ap.add_argument("--out-root", default="manuscript1_outputs",
                    help="main output folder shared by all figure scripts")
    ap.add_argument("--workers", type=int, default=os.cpu_count(),
                    help="parallel processes for reading the files")
    args, _ = ap.parse_known_args()          # parse_known_args: also runs in Jupyter

    jobs = [(r, b, c, os.path.join(args.data_root, r, c, b))
            for r in REGIONS for b in args.freqs for c in CONDITIONS]
    with Pool(args.workers) as pool:
        results = pool.map(link_types, [j[3] for j in jobs])

    rows = []
    for (region, band, cond, folder), types in zip(jobs, results):
        if not types:
            raise FileNotFoundError(f"no NPZ files in {folder}")
        valid = [t for t in types.values() if t is not None]
        n_empty = len(types) - len(valid)
        if n_empty:
            print(f"  {region}/{cond}/{band}: {n_empty} link(s) without paths excluded")
        counts = Counter(valid)
        rows.append(dict(region=region, band=band, condition=cond, n_links=len(valid),
                         **{m: 100.0 * counts.get(m, 0) / len(valid) for m in MECH_ORDER}))

    shares = pd.DataFrame(rows)
    out_dir = os.path.join(args.out_root, FIG_NAME)
    os.makedirs(out_dir, exist_ok=True)
    shares.round(2).to_csv(os.path.join(out_dir, "propagation_mechanism_shares.csv"), index=False)

    # Figure: one row per band, one column per region.
    n_r, n_c = len(args.freqs), len(REGIONS)
    fig, axes = plt.subplots(n_r, n_c, figsize=(2.9 * n_c, 2.3 * n_r),
                             sharex=True, sharey=True, squeeze=False)
    x = np.arange(len(CONDITIONS))

    for i, band in enumerate(args.freqs):
        for j, region in enumerate(REGIONS):
            ax = axes[i, j]
            df = (shares[(shares.region == region) & (shares.band == band)]
                  .set_index("condition").loc[CONDITIONS])
            bottom = np.zeros(len(CONDITIONS))
            for m in MECH_ORDER:
                vals = df[m].to_numpy()
                ax.bar(x, vals, bottom=bottom, width=0.65, color=MECH_COLOR[m], edgecolor="none")
                for xi, (v, b) in enumerate(zip(vals, bottom)):
                    if v >= MIN_LABEL_PCT:
                        ax.text(xi, b + v / 2.0, f"{v:.0f}", ha="center", va="center",
                                fontsize=5.5, color="white", fontweight="bold",
                                path_effects=[pe.withStroke(linewidth=1.2, foreground="black")])
                bottom += vals
            ax.set_xticks(x)
            ax.set_xticklabels([SCEN_LABEL[c] for c in CONDITIONS], fontsize=7)
            ax.set_ylim(0, 100)
            ax.tick_params(axis="y", labelsize=7)
            ax.grid(axis="y", color="0.85", linestyle="--", linewidth=0.6)
            if j == 0:
                ax.set_ylabel(f"{BAND_LABEL[band]}\nShare (%)", fontsize=8)
            if i == 0:
                ax.set_title(REGION_LABEL[region], fontsize=9)
            if i == n_r - 1:
                ax.set_xlabel("Scenario", fontsize=8)

    handles = [mpatches.Patch(color=MECH_COLOR[m], label=m) for m in MECH_ORDER]
    fig.legend(handles=handles, loc="lower center", ncol=len(MECH_ORDER),
               bbox_to_anchor=(0.5, -0.015), fontsize=9, frameon=False)
    plt.tight_layout(rect=[0, 0.02, 1, 1])

    for ext in ("png", "eps"):
        fig.savefig(os.path.join(out_dir, f"propagation_mechanism.{ext}"),
                    format=ext, bbox_inches="tight", dpi=300)
    print(f"saved -> {out_dir}/propagation_mechanism.{{png,eps}} and shares CSV")

if __name__ == "__main__":
    main()
