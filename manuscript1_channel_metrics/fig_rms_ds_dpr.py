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

import campaign1_common as cc

NAME = "rms_ds_dpr"
METRICS = ["RMS_DS_ns", "DPR_dB"]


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
# DPR table
# ------------------------------------------------------------------------------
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
                      columns=["region", "band", "condition", "link", "seed"] + METRICS)
    per_link = df.groupby(["region", "band", "condition", "link"])[METRICS].mean().reset_index()
    d = cc.out_dir(args.out_root, NAME)

    cc.strip_figure(per_link, "RMS_DS_ns", "RMS-DS (ns)", args.freqs, f"{d}/rms_ds_strip")

    dpr_mean = per_link.groupby(["region", "band", "condition"])["DPR_dB"].mean().to_dict()
    with open(f"{d}/dpr_table_latex.txt", "w") as f:
        f.write(dpr_latex(dpr_mean))
    cc.render_table_png({k: f"{v:.1f}" for k, v in dpr_mean.items()}, f"{d}/dpr_table.png")

    cc.cell_stats(per_link, METRICS).to_csv(f"{d}/rms_ds_dpr_stats.csv", index=False)
    cc.step_table(per_link, METRICS).to_csv(f"{d}/rms_ds_dpr_cohens_d.csv", index=False)

    print(open(f"{d}/dpr_table_latex.txt").read())
    print(f"saved -> {d}/")


if __name__ == "__main__":
    main()
