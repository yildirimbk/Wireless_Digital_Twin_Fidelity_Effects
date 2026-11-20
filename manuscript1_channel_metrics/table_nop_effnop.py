"""
table_nop_effnop.py
===================
Average number of paths (NoP) and effective number of paths (EffNoP) per
region, scenario, and band (Table "mean_nop_effnop_counts" of the manuscript).

NoP     all deduplicated paths of a link.
EffNoP  paths whose isotropic path gain exceeds the absolute detection
        threshold T_f = P_noise,f + SNR_req - EIRP_f.

Averaging: seeds first, then links. NoP is averaged over all links. For
EffNoP, a seed without any path above T_f is a link outage and is excluded
before the seed average, so links in outage in every seed drop out.

Usage
-----
    python manuscript1_channel_metrics/table_nop_effnop.py

Outputs (in --out-root/nop_effnop)
----------------------------------
    nop_effnop_means.csv            full-precision means (long format)
    nop_effnop_table_latex.txt      the LaTeX table of the manuscript
    nop_effnop_table.png            rendered table
"""

import argparse

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt

import campaign1_common as cc

NAME = "nop_effnop"
BAND_PAIRS = [("3p5GHz", "13GHz"), ("28GHz", "60GHz")]
BAND_TEX = {"3p5GHz": "$3.5$~GHz", "13GHz": "$13$~GHz", "28GHz": "$28$~GHz", "60GHz": "$60$~GHz"}
ROW_TEX = {"Loc1": r"$\mathrm{R_1}$ (Open LoS)", "Loc2": r"$\mathrm{R_2}$ (Foliage)",
           "Loc3": r"$\mathrm{R_3}$ (NLoS)", "MapWide": "Map-wide"}


# ------------------------------------------------------------------------------
# Counting
# ------------------------------------------------------------------------------
def count_folder(job):
    """NoP and EffNoP of every link and seed in one folder."""
    region, band, cond, folder = job
    rows = []
    for link, seed, f in cc.link_files(folder):
        d = np.load(f, allow_pickle=True)
        p_db = 10.0 * np.log10(np.abs(np.asarray(d["a"])) ** 2 + 1e-30)
        thr = cc.threshold_db(d["meta"].item(), band)
        rows.append((region, band, cond, link, seed, len(p_db), int((p_db >= thr).sum())))
    return rows


# ------------------------------------------------------------------------------
# LaTeX table
# ------------------------------------------------------------------------------
def latex_table(m):
    """m[(region, band, cond)] = (NoP, EffNoP). Returns the manuscript table."""
    def cell(r, b, c):
        n, e = m[(r, b, c)]
        return f"{n / 1e3:.1f} / $\\mathbf{{{e:.1f}}}$"

    scen = " & ".join(rf"$\mathrm{{S_{i}}}$" for i in range(1, 7))
    blocks = []
    for b1, b2 in BAND_PAIRS:
        lines = [r"\resizebox{\linewidth}{!}{%",
                 r"\begin{tabular}{l c c c c c c c c c c c c}",
                 r"\toprule",
                 rf"& \multicolumn{{6}}{{c}}{{{BAND_TEX[b1]}}} & \multicolumn{{6}}{{c}}{{{BAND_TEX[b2]}}} \\",
                 r"\cmidrule(lr){2-7} \cmidrule(lr){8-13}",
                 rf"Region & {scen} & {scen} \\",
                 r"\midrule"]
        for r in cc.REGIONS:
            if r == "MapWide":
                lines.append(r"\midrule")
            vals = " & ".join(cell(r, b, c) for b in (b1, b2) for c in cc.CONDITIONS)
            lines.append(rf"{ROW_TEX[r]} & {vals} \\")
        lines += [r"\bottomrule", r"\end{tabular}", "}"]
        blocks.append("\n".join(lines))

    head = [r"\begin{table*}[t]",
            r"\centering",
            r"\caption{Average NoP ($\times 10^{3}$) and EffNoP, reported as \ac{nop}~/~$\mathbf{EffNoP}$. "
            r"Relative changes in the text are computed from the full-precision averages.}",
            r"\label{table:mean_nop_effnop_counts}",
            r"\small",
            r"\setlength{\tabcolsep}{2pt}",
            r"\renewcommand{\arraystretch}{1.15}"]
    return "\n".join(head + [blocks[0], r"\vspace{6pt}", blocks[1], r"\end{table*}"]) + "\n"


# ------------------------------------------------------------------------------
# PNG rendering (booktabs style)
# ------------------------------------------------------------------------------
def draw_block(ax, m, b1, b2):
    x0, wl, wc = 0.0, 0.13, (1.0 - 0.13) / 12
    xc = [x0 + wl + wc * (k + 0.5) for k in range(12)]
    n_rows = 2 + len(cc.REGIONS)
    h = 1.0 / (n_rows + 0.6)
    y = lambda i: 1.0 - h * (i + 0.8)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    line = lambda yy, xa=0.0, xb=1.0, lw=0.8: ax.plot([xa, xb], [yy, yy], color="k", lw=lw,
                                                      clip_on=False)
    line(1.0 - h * 0.25, lw=1.2)
    for k, b in enumerate((b1, b2)):
        ax.text(x0 + wl + wc * (6 * k + 3), y(0), BAND_LABEL_PNG[b], ha="center", va="center")
        line(y(0) - h * 0.45, x0 + wl + wc * 6 * k + 0.01, x0 + wl + wc * 6 * (k + 1) - 0.01, 0.6)
    ax.text(x0, y(1), "Region", ha="left", va="center")
    for k in range(12):
        ax.text(xc[k], y(1), rf"$\mathrm{{S_{k % 6 + 1}}}$", ha="center", va="center")
    line(y(1) - h * 0.5)
    for i, r in enumerate(cc.REGIONS):
        yi = y(2 + i) - (h * 0.25 if r == "MapWide" else 0)
        if r == "MapWide":
            line(yi + h * 0.5)
        ax.text(x0, yi, ROW_PNG[r], ha="left", va="center")
        for k, (b, c) in enumerate([(b, c) for b in (b1, b2) for c in cc.CONDITIONS]):
            n, e = m[(r, b, c)]
            ax.text(xc[k], yi, f"{n / 1e3:.1f} / " + rf"$\mathbf{{{e:.1f}}}$", ha="center", va="center")
    line(y(1 + len(cc.REGIONS)) - h * 0.75, lw=1.2)
    ax.axis("off")


BAND_LABEL_PNG = {"3p5GHz": "3.5 GHz", "13GHz": "13 GHz", "28GHz": "28 GHz", "60GHz": "60 GHz"}
ROW_PNG = {"Loc1": r"$\mathrm{R_1}$ (Open LoS)", "Loc2": r"$\mathrm{R_2}$ (Foliage)",
           "Loc3": r"$\mathrm{R_3}$ (NLoS)", "MapWide": "Map-wide"}


def render_png(m, path):
    with matplotlib.rc_context({"font.family": "serif", "mathtext.fontset": "stix",
                                "font.serif": ["STIXGeneral", "DejaVu Serif"], "font.size": 8}):
        fig, axes = plt.subplots(2, 1, figsize=(13, 3.6))
        for ax, (b1, b2) in zip(axes, BAND_PAIRS):
            draw_block(ax, m, b1, b2)
        fig.subplots_adjust(left=0.01, right=0.99, top=0.97, bottom=0.03, hspace=0.25)
        fig.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(fig)


# ------------------------------------------------------------------------------
# Main
# ------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    cc.add_common_args(ap)
    args, _ = ap.parse_known_args()

    results = cc.run_parallel(count_folder, cc.jobs(args.data_root, cc.BANDS), args.workers)
    df = pd.DataFrame([r for res in results for r in res],
                      columns=["region", "band", "condition", "link", "seed", "NoP", "EffNoP"])

    df["EffNoP"] = df["EffNoP"].where(df["EffNoP"] > 0)          # outage seeds excluded
    per_link = df.groupby(["region", "band", "condition", "link"])[["NoP", "EffNoP"]].mean()
    means = per_link.groupby(["region", "band", "condition"]).mean().reset_index()

    d = cc.out_dir(args.out_root, NAME)
    means.to_csv(f"{d}/nop_effnop_means.csv", index=False)

    m = {(r.region, r.band, r.condition): (r.NoP, r.EffNoP) for r in means.itertuples()}
    tex = latex_table(m)
    with open(f"{d}/nop_effnop_table_latex.txt", "w") as f:
        f.write(tex)
    render_png(m, f"{d}/nop_effnop_table.png")

    print(tex)
    print(f"saved -> {d}/")


if __name__ == "__main__":
    main()
