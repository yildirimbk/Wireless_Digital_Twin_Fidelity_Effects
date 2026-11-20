"""
fig_dom_phase.py
================
Dominant-path phase deviation |dtheta_dom|: absolute phase difference,
wrapped to [0, 180] deg, between the strongest path of a test scenario and
that of S6 for the same link. The phase is the native angle of the path
coefficient a, which excludes the propagation term 2 pi f tau. It is averaged
over seeds as a circular mean (angle of the mean resultant vector).

Compared steps: S1->S6 (full fidelity gap), S4->S6 (foliage), S5->S6 (HF materials).

Usage
-----
    python manuscript1_channel_metrics/fig_dom_phase.py
    python manuscript1_channel_metrics/fig_dom_phase.py --freqs 3p5GHz 13GHz 28GHz 60GHz

Outputs (in --out-root/dom_phase)
---------------------------------
    dom_phase_cdf.png / .eps      CDF of |dtheta_dom|, one row per band in --freqs
    dom_phase_cdf_values.csv      share of links at 0 deg and within 30, 60, ... 180 deg,
                                  median and mean, for all links ("all") and for links
                                  whose dominant path has no diffuse bounce in either
                                  scenario ("no_scat")
"""

import argparse

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import campaign1_common as cc

NAME = "dom_phase"
REF = "C6"
CURVES = [("C1", r"$\mathrm{S_1}\to\mathrm{S_6}$", "-", "#8D9FCA"),
          ("C4", r"$\mathrm{S_4}\to\mathrm{S_6}$", ":", "#68C3A6"),
          ("C5", r"$\mathrm{S_5}\to\mathrm{S_6}$", "--", "#F68D64")]
TICKS = np.arange(0, 181, 30)
ZERO_TOL = 1e-6                     # deg, "no deviation"
CODE_DIFFUSE = 2


def folder_phase(job):
    """Native phase and diffuse flag of the dominant path, per link and seed."""
    region, band, cond, folder = job
    rows = []
    for link, seed, f in cc.link_files(folder):
        d = np.load(f, allow_pickle=True)
        a = np.asarray(d["a"])
        if a.size == 0:
            rows.append((region, band, cond, link, seed, np.nan, np.nan)); continue
        i = int(np.argmax(np.abs(a) ** 2))
        scat = int((np.asarray(d["interactions"])[:, i] == CODE_DIFFUSE).any())
        rows.append((region, band, cond, link, seed, float(np.angle(a[i])), scat))
    return rows


def deviations(per_link, region, band, cond, mode):
    """|dtheta_dom| (deg) of one scenario against S6 over the matched links."""
    g = per_link[(per_link.region == region) & (per_link.band == band)]
    lo = g[g.condition == cond].set_index("link")
    rf = g[g.condition == REF].set_index("link")
    m = lo.join(rf, how="inner", lsuffix="_lo", rsuffix="_rf")
    if mode == "no_scat":
        m = m[(m.has_scat_lo == 0) & (m.has_scat_rf == 0)]
    dd = np.abs(np.degrees(np.angle(np.exp(1j * (m.phase_lo.to_numpy() - m.phase_rf.to_numpy())))))
    return dd[np.isfinite(dd)]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    cc.add_common_args(ap)
    ap.add_argument("--freqs", nargs="+", default=["3p5GHz", "60GHz"], choices=cc.BANDS,
                    help="bands in the figure, one row each")
    args, _ = ap.parse_known_args()

    results = cc.run_parallel(folder_phase, cc.jobs(args.data_root, cc.BANDS), args.workers)
    df = pd.DataFrame([r for res in results for r in res],
                      columns=["region", "band", "condition", "link", "seed", "phase", "scat"])
    df["c"], df["s"] = np.cos(df.phase), np.sin(df.phase)
    per_link = df.groupby(["region", "band", "condition", "link"])[["c", "s", "scat"]].mean().reset_index()
    per_link["phase"] = np.arctan2(per_link.s, per_link.c)          # circular mean over seeds
    per_link["has_scat"] = per_link.scat                           # 0: no seed has a diffuse dominant path
    d = cc.out_dir(args.out_root, NAME)

    # Figure
    n_r, n_c = len(args.freqs), len(cc.REGIONS)
    fig, axes = plt.subplots(n_r, n_c, figsize=(2.6 * n_c, 2.6 * n_r),
                             sharex=True, sharey=True, squeeze=False)
    for i, band in enumerate(args.freqs):
        for j, region in enumerate(cc.REGIONS):
            ax = axes[i, j]
            for cond, label, ls, color in CURVES:
                x = np.sort(deviations(per_link, region, band, cond, "all"))
                if len(x):
                    ax.plot(x, np.arange(1, len(x) + 1) / len(x), color=color, linestyle=ls,
                            linewidth=1.6, label=label)
            ax.set_xlim(0, 180); ax.set_ylim(0, 1)
            ax.set_xticks(TICKS)
            ax.grid(color="0.85", linestyle="--", linewidth=0.6)
            ax.tick_params(labelsize=7)
            ax.set_box_aspect(1)
            if j == 0:
                ax.set_ylabel(f"{cc.BAND_LABEL[band]}\nCDF", fontsize=8)
            if i == 0:
                ax.set_title(cc.REGION_TEX[region], fontsize=9)
            if i == n_r - 1:
                ax.set_xlabel(r"$|\Delta\vartheta_{\mathrm{dom}}|$ (deg)", fontsize=8)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(CURVES),
               bbox_to_anchor=(0.5, -0.015), fontsize=8, frameon=False)
    plt.tight_layout(rect=[0, 0.03, 1, 1])
    for ext in ("png", "eps"):
        fig.savefig(f"{d}/dom_phase_cdf.{ext}", format=ext, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Values behind the text
    rows = []
    for mode in ("all", "no_scat"):
        for region in cc.REGIONS:
            for band in cc.BANDS:
                for cond, _, _, _ in CURVES:
                    x = deviations(per_link, region, band, cond, mode)
                    if not len(x):
                        continue
                    r = dict(links=mode, region=region, band=band,
                             step=f"{cc.SCEN_NAME[cond]}->S6", n=len(x),
                             at_0deg=float(np.mean(x <= ZERO_TOL)),
                             median_deg=float(np.median(x)), mean_deg=float(x.mean()))
                    for t in TICKS[1:]:
                        r[f"within_{t}deg"] = float(np.mean(x <= t))
                    rows.append(r)
    pd.DataFrame(rows).to_csv(f"{d}/dom_phase_cdf_values.csv", index=False)
    print(f"saved -> {d}/")


if __name__ == "__main__":
    main()
