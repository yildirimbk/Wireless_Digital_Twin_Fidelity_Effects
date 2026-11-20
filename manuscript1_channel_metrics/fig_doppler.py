"""
fig_doppler.py
==============
RMS Doppler spread over all paths of each link, for a receiver moving in the
horizontal plane with a static transmitter and static scatterers.

Path l has the Doppler shift f_l = (v / lambda) r_l . v_hat, where r_l is the
unit vector toward its direction of arrival (azimuth and zenith). The RMS
Doppler spread is the power-weighted standard deviation of f_l, averaged over
the motion directions 0, 45, 90, and 135 deg, and is undefined for links with
fewer than two paths. Values are averaged over the seeds of a link, then over
the links where they are defined.

Every shift scales linearly with the speed, so the spread is computed once at
V_REF = 30 km/h and the mean curves are scaled to the other speeds.

Usage
-----
    python manuscript1_channel_metrics/fig_doppler.py
    python manuscript1_channel_metrics/fig_doppler.py --freqs 3p5GHz 13GHz 28GHz 60GHz

Outputs (in --out-root/doppler)
-------------------------------
    doppler_vs_speed.png / .eps   mean RMS Doppler spread vs speed, one row per band in --freqs
    doppler_stats.csv             mean, median, quartiles, 95th percentile, n per cell (30 km/h)
    doppler_cohens_d.csv          cell means, % change, and Cohen's d of the fidelity steps
"""

import argparse

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

import campaign1_common as cc

NAME = "doppler"
METRICS = ["Doppler_Hz"]
C_LIGHT = 299792458.0
V_REF_KMH = 30.0
HEADINGS_DEG = (0.0, 45.0, 90.0, 135.0)       # v and -v give the same spread
SPEEDS_KMH = np.linspace(0.0, 120.0, 121)
SCEN_LINE = {"C1": "#24439B", "C2": "#E42E25", "C3": "#45BEAC",
             "C4": "#F19D1F", "C5": "#5A4FA1", "C6": "#414141"}


def doppler_spread_hz(aoa, zoa, p, freq_hz, v_kmh=V_REF_KMH):
    if len(p) < 2 or p.sum() <= 0:
        return np.nan
    fmax = (v_kmh / 3.6) * freq_hz / C_LIGHT
    w = p / p.sum()
    r = np.stack([np.sin(zoa) * np.cos(aoa), np.sin(zoa) * np.sin(aoa), np.cos(zoa)], axis=-1)
    spreads = []
    for h in np.radians(HEADINGS_DEG):
        fn = r @ np.array([np.cos(h), np.sin(h), 0.0])          # f_l / f_max
        spreads.append(fmax * np.sqrt(np.sum(w * (fn - np.sum(w * fn)) ** 2)))
    return float(np.mean(spreads))


def folder_metrics(job):
    region, band, cond, folder = job
    rows = []
    for link, seed, f in cc.link_files(folder):
        d = np.load(f, allow_pickle=True)
        p = np.abs(np.asarray(d["a"])) ** 2
        ds = doppler_spread_hz(np.asarray(d["aoa"], dtype=np.float64),
                               np.asarray(d["zoa"], dtype=np.float64), p,
                               float(d["meta"].item()["frequency_hz"]))
        rows.append((region, band, cond, link, seed, ds))
    return rows


def speed_figure(per_link, bands, path, panel=2.6):
    fig, axes = plt.subplots(len(bands), len(cc.REGIONS),
                             figsize=(panel * len(cc.REGIONS), panel * len(bands)),
                             sharex=True, squeeze=False)
    for i, band in enumerate(bands):
        for j, region in enumerate(cc.REGIONS):
            ax = axes[i, j]
            cell = per_link[(per_link.region == region) & (per_link.band == band)]
            top = 0.0
            for c in cc.CONDITIONS:
                mean_ref = cell.loc[cell.condition == c, "Doppler_Hz"].mean()
                y = mean_ref * SPEEDS_KMH / V_REF_KMH
                top = max(top, np.nanmax(y))
                ax.plot(SPEEDS_KMH, y, color=SCEN_LINE[c], linewidth=2.2,
                        linestyle="--" if int(c[1]) % 2 == 0 else "-", label=cc.SCEN_TEX[c])
            ax.set_xlim(0, SPEEDS_KMH.max())
            ax.set_ylim(0, top * 1.02 if top > 0 else 1)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 3, 5, 10]))
            ax.tick_params(labelsize=7)
            ax.grid(color="0.85", linestyle="--", linewidth=0.6)
            ax.set_axisbelow(True)
            ax.set_box_aspect(1)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            if j == 0:
                ax.set_ylabel(f"{cc.BAND_LABEL[band]}\nMean RMS Doppler spread (Hz)", fontsize=8)
            if i == 0:
                ax.set_title(cc.REGION_TEX[region], fontsize=9)
            if i == len(bands) - 1:
                ax.set_xlabel("Speed (km/h)", fontsize=8)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels),
               bbox_to_anchor=(0.5, -0.03), fontsize=8, frameon=False)
    plt.tight_layout(rect=[0, 0.04, 1, 1])
    for ext in ("png", "eps"):
        fig.savefig(f"{path}.{ext}", format=ext, dpi=300, bbox_inches="tight")
    plt.close(fig)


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

    speed_figure(per_link, args.freqs, f"{d}/doppler_vs_speed")
    cc.cell_stats(per_link, METRICS).to_csv(f"{d}/doppler_stats.csv", index=False)
    cc.step_table(per_link, METRICS).to_csv(f"{d}/doppler_cohens_d.csv", index=False)
    print(f"saved -> {d}/  (values at {V_REF_KMH:g} km/h)")


if __name__ == "__main__":
    main()
