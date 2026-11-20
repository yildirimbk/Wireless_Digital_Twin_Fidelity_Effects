"""
fig_angular_spread.py
=====================
RMS angular spread of the azimuth angles of departure (AoD) over all paths of
each link: power-weighted standard deviation of the wrapped deviations from
the power-weighted circular mean (deg). Undefined for links with fewer than
two paths. Values are averaged over the seeds of a link, then over the links
where they are defined.

Usage
-----
    python manuscript1_channel_metrics/fig_angular_spread.py
    python manuscript1_channel_metrics/fig_angular_spread.py --freqs 3p5GHz 13GHz 28GHz 60GHz

Outputs (in --out-root/angular_spread)
--------------------------------------
    aod_spread_strip.png / .eps         per-link AoD spread and mean, one row per band
    angular_spread_stats.csv            mean, median, quartiles, 95th percentile, n per cell
    angular_spread_cohens_d.csv         cell means, % change, and Cohen's d of the fidelity steps
"""

import argparse

import numpy as np
import pandas as pd

import campaign1_common as cc

NAME = "angular_spread"
METRICS = ["AoD_AS_deg"]


def rms_angular_spread_deg(ang_rad, p):
    if len(p) < 2 or p.sum() <= 0:
        return np.nan
    w = p / p.sum()
    mean_ang = np.angle(np.sum(w * np.exp(1j * ang_rad)))
    dev = np.degrees(np.angle(np.exp(1j * (ang_rad - mean_ang))))
    return float(np.sqrt(np.sum(w * dev ** 2)))


def folder_metrics(job):
    region, band, cond, folder = job
    rows = []
    for link, seed, f in cc.link_files(folder):
        d = np.load(f, allow_pickle=True)
        p = np.abs(np.asarray(d["a"])) ** 2
        aod = np.asarray(d["aod"], dtype=np.float64)
        rows.append((region, band, cond, link, seed, rms_angular_spread_deg(aod, p)))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    cc.add_common_args(ap)
    ap.add_argument("--freqs", nargs="+", default=["3p5GHz", "60GHz"], choices=cc.BANDS,
                    help="bands in the figure, one row each")
    args, _ = ap.parse_known_args()

    results = cc.run_parallel(folder_metrics, cc.jobs(args.data_root, cc.BANDS), args.workers)
    df = pd.DataFrame([r for res in results for r in res],
                      columns=["region", "band", "condition", "link", "seed"] + METRICS)
    per_link = df.groupby(["region", "band", "condition", "link"])[METRICS].mean().reset_index()
    d = cc.out_dir(args.out_root, NAME)

    cc.strip_figure(per_link, "AoD_AS_deg", "AoD spread (deg)", args.freqs, f"{d}/aod_spread_strip")
    cc.cell_stats(per_link, METRICS).to_csv(f"{d}/angular_spread_stats.csv", index=False)
    cc.step_table(per_link, METRICS).to_csv(f"{d}/angular_spread_cohens_d.csv", index=False)
    print(f"saved -> {d}/")


if __name__ == "__main__":
    main()
