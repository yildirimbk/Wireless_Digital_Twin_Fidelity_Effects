"""
fig_rms_ds_dpr.py
=================
RMS delay spread (RMS-DS) and dominant-path power ratio (DPR) over all paths
of each link.

RMS-DS  power-weighted standard deviation of the path delays (ns).
DPR     10 log10( P_max / sum of the remaining path powers ) (dB).
Both are undefined for links with fewer than two paths. Values are averaged
over the seeds of a link, then over the links where they are defined.

Usage
-----
    python manuscript1_channel_metrics/fig_rms_ds_dpr.py
    python manuscript1_channel_metrics/fig_rms_ds_dpr.py --freqs 3p5GHz 13GHz 28GHz 60GHz

Outputs (in --out-root/rms_ds_dpr)
----------------------------------
    rms_ds_strip.png / .eps     per-link RMS-DS and mean, one row per band in --freqs
    dpr_table_latex.txt         the DPR table of the manuscript (all bands)
    dpr_table.png               rendered DPR table
    rms_ds_dpr_stats.csv        mean, median, quartiles, 95th percentile, n per cell
    rms_ds_dpr_cohens_d.csv     Cohen's d of the fidelity steps
"""

import argparse

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.ticker import MaxNLocator

import campaign1_common as cc

NAME = "rms_ds_dpr"

# Scenario colors (ColorBrewer Set2) and plot style
SET2 = ["#66C2A5", "#FC8D62", "#8DA0CB", "#E78AC3", "#A6D854", "#E5C494"]
SCEN_COLOR = dict(zip(cc.CONDITIONS, SET2))
ALPHA, JITTER, PT_SIZE, PANEL = 0.85, 0.20, 1.8, 2.6
MARKER, LINE = 3.8, 2.0

STEPS = {"S1->S2": ("C1", "C2"), "S3->S4": ("C3", "C4"), "S5->S6": ("C5", "C6"),
         "S1->S3": ("C1", "C3"), "S3->S5": ("C3", "C5"), "S4->S6": ("C4", "C6"),
         "S1->S6": ("C1", "C6")}


# ------------------------------------------------------------------------------
# Metrics
# ------------------------------------------------------------------------------
def rms_ds_ns(tau, p):
    if len(p) < 2 or p.sum() <= 0:
        return np.nan
    w = p / p.sum()
    return float(np.sqrt(np.sum(w * (tau - np.sum(w * tau)) ** 2)) * 1e9)


def dpr_db(p):
    if len(p) < 2:
        return np.nan
    ps = np.sort(p)[::-1]
    rest = ps[1:].sum()
    return float(10.0 * np.log10(ps[0] / rest)) if rest > 0 else np.nan


def folder_metrics(job):
    region, band, cond, folder = job
    rows = []
    for link, seed, f in cc.link_files(folder):
        d = np.load(f, allow_pickle=True)
        p = np.abs(np.asarray(d["a"])) ** 2
        tau = np.asarray(d["tau"], dtype=np.float64)
        rows.append((region, band, cond, link, seed, rms_ds_ns(tau, p), dpr_db(p)))
    return rows


# ------------------------------------------------------------------------------
# Outputs
# ------------------------------------------------------------------------------
def blend(c, a=ALPHA):
    r, g, b = plt.matplotlib.colors.to_rgb(c)
    return (1 - a * (1 - r), 1 - a * (1 - g), 1 - a * (1 - b))


def strip_figure(per_link, col, ylabel, bands, path):
    rng = np.random.default_rng(0)
    x = np.arange(1, len(cc.CONDITIONS) + 1)
    fig, axes = plt.subplots(len(bands), len(cc.REGIONS),
                             figsize=(PANEL * len(cc.REGIONS), PANEL * len(bands)),
                             sharex=True, squeeze=False)
    for i, band in enumerate(bands):
        for j, region in enumerate(cc.REGIONS):
            ax = axes[i, j]
            cell = per_link[(per_link.region == region) & (per_link.band == band)]
            mus = []
            for xi, c in zip(x, cc.CONDITIONS):
                v = cell.loc[cell.condition == c, col].dropna().to_numpy()
                mus.append(v.mean() if len(v) else np.nan)
                ax.plot(xi + rng.uniform(-JITTER, JITTER, len(v)), v, "o", ms=PT_SIZE,
                        mfc=blend(SCEN_COLOR[c]), mec="none", zorder=2)
            ax.plot(x, mus, color="k", marker="o", ms=MARKER, lw=LINE, zorder=5)
            top = cell[col].max()
            ax.set_ylim(0, top * 1.02 if np.isfinite(top) and top > 0 else 1)
            ax.set_xlim(0.4, len(cc.CONDITIONS) + 0.6)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=8, steps=[1, 2, 5, 10]))
            ax.set_xticks(x)
            ax.set_xticklabels([cc.SCEN_TEX[c] for c in cc.CONDITIONS], fontsize=7)
            ax.tick_params(axis="y", labelsize=7)
            ax.grid(axis="y", color="0.85", linestyle="--", linewidth=0.6)
            ax.set_axisbelow(True)
            ax.set_box_aspect(1)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            if j == 0:
                ax.set_ylabel(f"{cc.BAND_LABEL[band]}\n{ylabel}", fontsize=8)
            if i == 0:
                ax.set_title(cc.REGION_TEX[region], fontsize=9)
            if i == len(bands) - 1:
                ax.set_xlabel("Scenario", fontsize=8)
    handles = [mpatches.Patch(color=blend(SCEN_COLOR[c]), label=cc.SCEN_TEX[c]) for c in cc.CONDITIONS]
    handles.append(plt.Line2D([0], [0], color="k", marker="o", ms=MARKER, lw=LINE, label="Mean"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles),
               bbox_to_anchor=(0.5, -0.015), fontsize=8, frameon=False)
    plt.tight_layout(rect=[0, 0.03, 1, 1])
    for ext in ("png", "eps"):
        fig.savefig(f"{path}.{ext}", format=ext, dpi=300, bbox_inches="tight")
    plt.close(fig)


def dpr_latex(mean):
    scen = " & ".join(rf"$\mathrm{{S_{i}}}$" for i in range(1, 7))
    num = {"3p5GHz": "3.5", "13GHz": "13", "28GHz": "28", "60GHz": "60"}
    L = [r"\begin{table*}[t]", r"\centering",
         r"\caption{Average dominant-path power ratio ($\rho_{\mathrm{dom}}$, in dB) across all "
         r"fidelity scenarios, frequency bands, and regions.}",
         r"\label{table:kg_values}", r"\footnotesize"]
    for k, (b1, b2) in enumerate(cc.BAND_PAIRS):
        if k:
            L.append(r"\vspace{6pt}")
        L += [r"\resizebox{0.85\linewidth}{!}{%",
              r"\begin{tabular}{l c c c c c c c c c c c c}", r"\toprule",
              rf"& \multicolumn{{6}}{{c}}{{${num[b1]}$~GHz}} & \multicolumn{{6}}{{c}}{{${num[b2]}$~GHz}}  \\",
              r" \cmidrule(lr){2-7} \cmidrule(lr){8-13}",
              rf"Region & {scen} & {scen}  \\", r"\midrule"]
        for r in cc.REGIONS:
            if r == "MapWide":
                L.append(r"\midrule")
            vals = " & ".join(f"{mean[(r, b, c)]:.1f}" for b in (b1, b2) for c in cc.CONDITIONS)
            L.append(rf"{cc.ROW_TEX[r]} & {vals} \\")
        L += [r"\bottomrule", r"\end{tabular}", "}"]
    L.append(r"\end{table*}")
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------------------
# Main
# ------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    cc.add_common_args(ap)
    ap.add_argument("--freqs", nargs="+", default=["3p5GHz", "60GHz"], choices=cc.BANDS,
                    help="bands in the RMS-DS figure, one row each")
    args, _ = ap.parse_known_args()

    results = cc.run_parallel(folder_metrics, cc.jobs(args.data_root, cc.BANDS), args.workers)
    df = pd.DataFrame([r for res in results for r in res],
                      columns=["region", "band", "condition", "link", "seed", "RMS_DS_ns", "DPR_dB"])
    keys = ["region", "band", "condition", "link"]
    per_link = df.groupby(keys)[["RMS_DS_ns", "DPR_dB"]].mean().reset_index()
    d = cc.out_dir(args.out_root, NAME)

    # Figure
    strip_figure(per_link, "RMS_DS_ns", "RMS-DS (ns)", args.freqs, f"{d}/rms_ds_strip")

    # DPR table
    grp = per_link.groupby(["region", "band", "condition"])
    dpr_mean = grp["DPR_dB"].mean().to_dict()
    with open(f"{d}/dpr_table_latex.txt", "w") as f:
        f.write(dpr_latex(dpr_mean))
    cc.render_table_png({k: f"{v:.1f}" for k, v in dpr_mean.items()}, f"{d}/dpr_table.png")

    # Statistics behind the text
    stats = []
    for m in ("RMS_DS_ns", "DPR_dB"):
        s = grp[m].agg(mean="mean", median="median", q25=lambda v: v.quantile(.25),
                       q75=lambda v: v.quantile(.75), p95=lambda v: v.quantile(.95), n="count")
        stats.append(s.reset_index().assign(metric=m))
    pd.concat(stats).to_csv(f"{d}/rms_ds_dpr_stats.csv", index=False)

    rows = []
    for (region, band), g in per_link.groupby(["region", "band"]):
        for m in ("RMS_DS_ns", "DPR_dB"):
            w = g.pivot(index="link", columns="condition", values=m)
            mu = g.groupby("condition")[m].mean()
            for step, (a, b) in STEPS.items():
                ww = w[[a, b]].dropna()
                rows.append(dict(region=region, band=band, metric=m, step=step,
                                 mean_a=mu[a], mean_b=mu[b],
                                 change_pct=100 * (mu[b] - mu[a]) / abs(mu[a]),
                                 d=cc.cohens_d(ww[a].values, ww[b].values), n_d=len(ww)))
    pd.DataFrame(rows).to_csv(f"{d}/rms_ds_dpr_cohens_d.csv", index=False)

    print(open(f"{d}/dpr_table_latex.txt").read())
    print(f"saved -> {d}/")


if __name__ == "__main__":
    main()
