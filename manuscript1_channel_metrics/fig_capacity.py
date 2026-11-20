"""
fig_capacity.py
===============
SISO wideband capacity over all paths of each link.

    h[k] = sum_l a_l exp(-j 2 pi f_c tau_l) exp(-j 2 pi f_k tau_l),
    f_k  = (k - K/2) B / K,  k = 0, ..., K-1,  K = 512
    C    = (1/K) sum_k log2(1 + EIRP |h[k]|^2 / P_noise)   (bit/s/Hz)

The propagation phase exp(-j 2 pi f_c tau) is applied explicitly because the
stored path coefficients a do not include it. A link without paths has zero
capacity. Values are averaged over the seeds of a link, then over the links.

Usage
-----
    python manuscript1_channel_metrics/fig_capacity.py
    python manuscript1_channel_metrics/fig_capacity.py --freqs 3p5GHz 13GHz 28GHz 60GHz

Outputs (in --out-root/capacity)
--------------------------------
    capacity_strip.png / .eps     per-link capacity and mean, one row per band in --freqs
    capacity_stats.csv            mean, median, quartiles, 95th percentile, n per cell
    capacity_cohens_d.csv         cell means, % change, and Cohen's d of the fidelity steps
"""

import argparse

import numpy as np
import pandas as pd

import campaign1_common as cc

NAME = "capacity"
METRICS = ["cap_bpHz"]
K_SUB = 512
CHUNK = 8192
BW_HZ = {"3p5GHz": 100e6, "13GHz": 200e6, "28GHz": 400e6, "60GHz": 400e6}


def dbm2w(x):
    return 10.0 ** ((x - 30.0) / 10.0)


def wideband_capacity(a, tau, fc_hz, bw_hz, eirp_dbm, noise_dbm):
    if len(a) == 0:
        return 0.0
    a_c = np.asarray(a, dtype=np.complex128) * np.exp(-1j * 2.0 * np.pi * fc_hz * tau)
    f = ((np.arange(K_SUB) - K_SUB // 2) * (bw_hz / K_SUB)).astype(np.float32)
    a32, tau32 = a_c.astype(np.complex64), tau.astype(np.float32)
    h = np.zeros(K_SUB, dtype=np.complex64)
    for s in range(0, len(a32), CHUNK):
        ph = np.float32(-2.0 * np.pi) * np.outer(tau32[s:s + CHUNK], f)
        e = np.empty(ph.shape, dtype=np.complex64)
        e.real, e.imag = np.cos(ph), np.sin(ph)
        h += a32[s:s + CHUNK] @ e
    snr = dbm2w(eirp_dbm) / dbm2w(noise_dbm)
    return float(np.mean(np.log2(1.0 + snr * np.abs(h.astype(np.complex128)) ** 2)))


def folder_metrics(job):
    region, band, cond, folder = job
    rows = []
    for link, seed, f in cc.link_files(folder):
        d = np.load(f, allow_pickle=True)
        meta = d["meta"].item()
        cap = wideband_capacity(np.asarray(d["a"]), np.asarray(d["tau"], dtype=np.float64),
                                float(meta["frequency_hz"]), BW_HZ[band],
                                cc.EIRP_DBM[band], float(meta["noise_floor_dbm"]))
        rows.append((region, band, cond, link, seed, cap))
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

    cc.strip_figure(per_link, "cap_bpHz", "Capacity (bit/s/Hz)", args.freqs,
                    f"{d}/capacity_strip", ylim=(0, 18), ystep=2)
    cc.cell_stats(per_link, METRICS).to_csv(f"{d}/capacity_stats.csv", index=False)
    cc.step_table(per_link, METRICS).to_csv(f"{d}/capacity_cohens_d.csv", index=False)
    print(f"saved -> {d}/")


if __name__ == "__main__":
    main()
