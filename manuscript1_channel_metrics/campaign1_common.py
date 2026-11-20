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


# ------------------------------------------------------------------------------
# Tables (booktabs-style PNG of a region x [band x scenario] table)
# ------------------------------------------------------------------------------
BAND_PAIRS = [("3p5GHz", "13GHz"), ("28GHz", "60GHz")]
ROW_TEX = {"Loc1": r"$\mathrm{R_1}$ (Open LoS)", "Loc2": r"$\mathrm{R_2}$ (Foliage)",
           "Loc3": r"$\mathrm{R_3}$ (NLoS)", "MapWide": "Map-wide"}


def render_table_png(cells, path, band_pairs=BAND_PAIRS, width=13.0):
    """cells[(region, band, cond)] = text (mathtext allowed). One block per band pair."""
    import matplotlib
    import matplotlib.pyplot as plt

    def block(ax, b1, b2):
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
        wl, wc = 0.13, (1.0 - 0.13) / 12
        xc = [wl + wc * (k + 0.5) for k in range(12)]
        h = 1.0 / (2 + len(REGIONS) + 0.6)
        y = lambda i: 1.0 - h * (i + 0.8)
        rule = lambda yy, xa=0.0, xb=1.0, lw=0.8: ax.plot([xa, xb], [yy, yy], color="k",
                                                          lw=lw, clip_on=False)
        rule(1.0 - h * 0.25, lw=1.2)
        for k, b in enumerate((b1, b2)):
            ax.text(wl + wc * (6 * k + 3), y(0), BAND_LABEL[b], ha="center", va="center")
            rule(y(0) - h * 0.45, wl + wc * 6 * k + 0.01, wl + wc * 6 * (k + 1) - 0.01, 0.6)
        ax.text(0, y(1), "Region", ha="left", va="center")
        for k in range(12):
            ax.text(xc[k], y(1), rf"$\mathrm{{S_{k % 6 + 1}}}$", ha="center", va="center")
        rule(y(1) - h * 0.5)
        for i, r in enumerate(REGIONS):
            yi = y(2 + i) - (h * 0.25 if r == "MapWide" else 0)
            if r == "MapWide":
                rule(yi + h * 0.5)
            ax.text(0, yi, ROW_TEX[r], ha="left", va="center")
            for k, (b, c) in enumerate([(b, c) for b in (b1, b2) for c in CONDITIONS]):
                ax.text(xc[k], yi, cells[(r, b, c)], ha="center", va="center")
        rule(y(1 + len(REGIONS)) - h * 0.75, lw=1.2)

    with matplotlib.rc_context({"font.family": "serif", "mathtext.fontset": "stix",
                                "font.serif": ["STIXGeneral", "DejaVu Serif"], "font.size": 8}):
        fig, axes = plt.subplots(len(band_pairs), 1, figsize=(width, 1.8 * len(band_pairs)),
                                 squeeze=False)
        for ax, (b1, b2) in zip(axes[:, 0], band_pairs):
            block(ax, b1, b2)
        fig.subplots_adjust(left=0.01, right=0.99, top=0.97, bottom=0.03, hspace=0.25)
        fig.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(fig)


def cohens_d(xa, xb):
    """(mean_b - mean_a) / pooled standard deviation."""
    import numpy as np
    na, nb = len(xa), len(xb)
    if na < 2 or nb < 2:
        return float("nan")
    s = np.sqrt(((na - 1) * np.var(xa, ddof=1) + (nb - 1) * np.var(xb, ddof=1)) / (na + nb - 2))
    return float((np.mean(xb) - np.mean(xa)) / s) if s > 0 else float("nan")


# ------------------------------------------------------------------------------
# Per-link strip plot and fidelity-step statistics (shared by the metric scripts)
# ------------------------------------------------------------------------------
SET2 = ["#66C2A5", "#FC8D62", "#8DA0CB", "#E78AC3", "#A6D854", "#E5C494"]
SCEN_COLOR = dict(zip(CONDITIONS, SET2))

STEPS = {"S1->S2": ("C1", "C2"), "S3->S4": ("C3", "C4"), "S5->S6": ("C5", "C6"),
         "S1->S3": ("C1", "C3"), "S3->S5": ("C3", "C5"), "S4->S6": ("C4", "C6"),
         "S1->S6": ("C1", "C6")}


def _blend(c, a=0.85):
    import matplotlib.colors as mc
    r, g, b = mc.to_rgb(c)
    return (1 - a * (1 - r), 1 - a * (1 - g), 1 - a * (1 - b))


def strip_figure(per_link, col, ylabel, bands, path, panel=2.6, ylim=None, ystep=None):
    """Per-link values (jittered points) and the mean per scenario.
    One row per band, one column per region. Saves path.png and path.eps.
    ylim / ystep fix the y-axis range and tick step (default: automatic)."""
    import numpy as np
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    from matplotlib.ticker import MaxNLocator, MultipleLocator

    rng = np.random.default_rng(0)
    x = np.arange(1, len(CONDITIONS) + 1)
    fig, axes = plt.subplots(len(bands), len(REGIONS),
                             figsize=(panel * len(REGIONS), panel * len(bands)),
                             sharex=True, squeeze=False)
    for i, band in enumerate(bands):
        for j, region in enumerate(REGIONS):
            ax = axes[i, j]
            cell = per_link[(per_link.region == region) & (per_link.band == band)]
            mus = []
            for xi, c in zip(x, CONDITIONS):
                v = cell.loc[cell.condition == c, col].dropna().to_numpy()
                mus.append(v.mean() if len(v) else np.nan)
                ax.plot(xi + rng.uniform(-0.2, 0.2, len(v)), v, "o", ms=1.8,
                        mfc=_blend(SCEN_COLOR[c]), mec="none", zorder=2)
            ax.plot(x, mus, color="k", marker="o", ms=3.8, lw=2.0, zorder=5)
            top = cell[col].max()
            ax.set_ylim(*(ylim or (0, top * 1.02 if np.isfinite(top) and top > 0 else 1)))
            ax.set_xlim(0.4, len(CONDITIONS) + 0.6)
            ax.yaxis.set_major_locator(MultipleLocator(ystep) if ystep else
                                       MaxNLocator(nbins=8, steps=[1, 2, 5, 10]))
            ax.set_xticks(x)
            ax.set_xticklabels([SCEN_TEX[c] for c in CONDITIONS], fontsize=7)
            ax.tick_params(axis="y", labelsize=7)
            ax.grid(axis="y", color="0.85", linestyle="--", linewidth=0.6)
            ax.set_axisbelow(True)
            ax.set_box_aspect(1)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            if j == 0:
                ax.set_ylabel(f"{BAND_LABEL[band]}\n{ylabel}", fontsize=8)
            if i == 0:
                ax.set_title(REGION_TEX[region], fontsize=9)
            if i == len(bands) - 1:
                ax.set_xlabel("Scenario", fontsize=8)
    handles = [mpatches.Patch(color=_blend(SCEN_COLOR[c]), label=SCEN_TEX[c]) for c in CONDITIONS]
    handles.append(plt.Line2D([0], [0], color="k", marker="o", ms=3.8, lw=2.0, label="Mean"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles),
               bbox_to_anchor=(0.5, -0.015), fontsize=8, frameon=False)
    plt.tight_layout(rect=[0, 0.03, 1, 1])
    for ext in ("png", "eps"):
        fig.savefig(f"{path}.{ext}", format=ext, dpi=300, bbox_inches="tight")
    plt.close(fig)


def cell_stats(per_link, metrics):
    """Mean, median, quartiles, 95th percentile, and n per region/band/scenario."""
    import pandas as pd
    grp = per_link.groupby(["region", "band", "condition"])
    out = []
    for m in metrics:
        s = grp[m].agg(mean="mean", median="median", q25=lambda v: v.quantile(.25),
                       q75=lambda v: v.quantile(.75), p95=lambda v: v.quantile(.95), n="count")
        out.append(s.reset_index().assign(metric=m))
    return pd.concat(out, ignore_index=True)


def step_table(per_link, metrics):
    """Per fidelity step: cell means and % change (all links where the metric is
    defined), and Cohen's d (links where it is defined in both scenarios)."""
    import pandas as pd
    rows = []
    for (region, band), g in per_link.groupby(["region", "band"]):
        for m in metrics:
            w = g.pivot(index="link", columns="condition", values=m)
            mu = g.groupby("condition")[m].mean()
            for step, (a, b) in STEPS.items():
                ww = w[[a, b]].dropna()
                rows.append(dict(region=region, band=band, metric=m, step=step,
                                 mean_a=mu[a], mean_b=mu[b],
                                 change_pct=100 * (mu[b] - mu[a]) / abs(mu[a]),
                                 d=cohens_d(ww[a].values, ww[b].values), n_d=len(ww)))
    return pd.DataFrame(rows)
