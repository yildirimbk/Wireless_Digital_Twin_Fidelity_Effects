"""
fig_crt.py
==========
Chamfer ray-tracing (CRT) distance and truncated CRT (T-CRT) of each scenario
against the reference S6, per link and seed.

Path features: power (path gain in dB), delay, and departure and arrival
directions as Cartesian unit vectors. Power and delay are z-score normalized
with statistics pooled over all scenarios, links, and seeds of a region at a
given band. The distance between two paths is
    d(a, b) = |P_a - P_b| + |tau_a - tau_b| + (1 - u_D,a . u_D,b) + (1 - u_A,a . u_A,b),
and the CRT is the bidirectional Chamfer distance between the two path sets.

CRT    on the 512 strongest paths of each set (undefined below two paths).
T-CRT  on the EffNoP subsets, with statistics pooled over these subsets. If both
       subsets are empty, T-CRT = 0. If only one is empty (outage mismatch),
       T-CRT is set to the largest value observed in the region and band.

Values are averaged over the seeds of a link, then over the links.

Usage
-----
    python manuscript1_channel_metrics/fig_crt.py

Outputs (in --out-root/crt)
---------------------------
    crt_tcrt.png / .eps     mean CRT (top row) and T-CRT (bottom row) vs scenario, all bands
    crt_stats.csv           per cell: mean, median, n, outage-mismatch share, and mean T-CRT
                            over the links without mismatch
    crt_diagnostics.csv     per region and band: T-CRT penalty, median power share of the
                            512 strongest paths, links whose EffNoP exceeds 512
"""

import argparse

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

import campaign1_common as cc

NAME = "crt"
REF = "C6"
CAP_FULL, GUARD_EFF, BLOCK = 512, 8192, 1024
REGION_COLOR = {"Loc1": "#1C9E77", "Loc2": "#D76227", "Loc3": "#7671B3", "MapWide": "#666666"}
ROWS = [("CRT", "CRT (512 strongest paths)", (0.0, 0.6), 0.1),
        ("T_CRT", "T-CRT (EffNoP paths)", (0.0, 3.0), 0.5)]


# ------------------------------------------------------------------------------
# Chamfer distance
# ------------------------------------------------------------------------------
def unit_vec(az_deg, zen_deg):
    az, zen = np.radians(az_deg), np.radians(zen_deg)
    return np.stack([np.sin(zen) * np.cos(az), np.sin(zen) * np.sin(az), np.cos(zen)], axis=-1)


def pair_dist(ma, mb, mu_p, sig_p, mu_t, sig_t):
    zp = lambda m: (m[:, 0].astype(np.float64) - mu_p) / (sig_p + 1e-30)
    zt = lambda m: (m[:, 1].astype(np.float64) - mu_t) / (sig_t + 1e-30)
    d_p = np.abs(zp(ma)[:, None] - zp(mb)[None, :])
    d_t = np.abs(zt(ma)[:, None] - zt(mb)[None, :])
    d_dod = 1.0 - np.clip(unit_vec(ma[:, 2], ma[:, 3]) @ unit_vec(mb[:, 2], mb[:, 3]).T, -1, 1)
    d_doa = 1.0 - np.clip(unit_vec(ma[:, 4], ma[:, 5]) @ unit_vec(mb[:, 4], mb[:, 5]).T, -1, 1)
    return d_p + d_t + d_dod + d_doa


def chamfer(ma, mb, min_paths, stats):
    if ma.shape[0] < min_paths or mb.shape[0] < min_paths:
        return np.nan
    min_ab = np.empty(ma.shape[0])
    min_ba = np.full(mb.shape[0], np.inf)
    for s in range(0, ma.shape[0], BLOCK):
        dm = pair_dist(ma[s:s + BLOCK], mb, *stats)
        min_ab[s:s + BLOCK] = dm.min(axis=1)
        np.minimum(min_ba, dm.min(axis=0), out=min_ba)
    return float((min_ab.mean() + min_ba.mean()) / 2.0)


def pooled_stats(mats):
    p = [m[:, 0].astype(np.float64) for m in mats if m.shape[0]]
    t = [m[:, 1].astype(np.float64) for m in mats if m.shape[0]]
    if not p:
        return (0.0, 1.0, 0.0, 1.0)
    p, t = np.concatenate(p), np.concatenate(t)
    sp, st = float(p.std()), float(t.std())
    return (float(p.mean()), sp if sp > 1e-12 else 1.0, float(t.mean()), st if st > 1e-12 else 1.0)


def features(power_db, tau, aod, zod, aoa, zoa, p, cap):
    """Strongest paths up to `cap`, as rows [power_dB, tau, aod, zod, aoa, zoa]."""
    if len(p) == 0:
        return np.zeros((0, 6), dtype=np.float32), np.nan
    order = np.argsort(-p.astype(np.float64), kind="stable")
    keep = order[:min(len(p), cap)]
    frac = float(p[keep].astype(np.float64).sum() / p.astype(np.float64).sum()) if p.sum() > 0 else np.nan
    return (np.column_stack([power_db[keep], tau[keep], aod[keep], zod[keep],
                             aoa[keep], zoa[keep]]).astype(np.float32), frac)


# ------------------------------------------------------------------------------
# One region and band (all scenarios, links, seeds)
# ------------------------------------------------------------------------------
def region_band(job):
    region, band, data_root = job
    fa, fe, kept, n_eff_over = {}, {}, [], 0
    for cond in cc.CONDITIONS:
        for link, seed, f in cc.link_files(f"{data_root}/{region}/{cond}/{band}"):
            d = np.load(f, allow_pickle=True)
            a = np.asarray(d["a"]); tau = np.asarray(d["tau"], dtype=np.float64)
            aoa, zoa = np.degrees(d["aoa"]), np.degrees(d["zoa"])
            aod, zod = np.degrees(d["aod"]), np.degrees(d["zod"])
            p = np.abs(a) ** 2
            pdb = 10.0 * np.log10(p + 1e-30)
            eff = pdb >= cc.threshold_db(d["meta"].item(), band)
            fa[(cond, link, seed)], frac = features(pdb, tau, aod, zod, aoa, zoa, p, CAP_FULL)
            fe[(cond, link, seed)], _ = features(pdb[eff], tau[eff], aod[eff], zod[eff],
                                                 aoa[eff], zoa[eff], p[eff], GUARD_EFF)
            if len(p):
                kept.append(frac)
            n_eff_over += int(eff.sum() > CAP_FULL)

    g_full, g_eff = pooled_stats(fa.values()), pooled_stats(fe.values())
    rows = []
    for (cond, link, seed), ff in fa.items():
        rk = (REF, link, seed)
        if rk not in fa:
            continue
        crt = chamfer(ff, fa[rk], 2, g_full)
        n_i, n_r = fe[(cond, link, seed)].shape[0], fe[rk].shape[0]
        if n_i and n_r:
            tcrt, mism = chamfer(fe[(cond, link, seed)], fe[rk], 1, g_eff), 0
        elif not n_i and not n_r:
            tcrt, mism = 0.0, 0
        else:
            tcrt, mism = np.nan, 1
        rows.append([region, band, cond, link, seed, crt, tcrt, mism])
    df = pd.DataFrame(rows, columns=["region", "band", "condition", "link", "seed",
                                     "CRT", "T_CRT", "mismatch"])
    ok = (df.mismatch == 0) & np.isfinite(df.T_CRT)
    pen = float(df.loc[ok, "T_CRT"].max()) if ok.any() else np.nan
    df.loc[df.mismatch == 1, "T_CRT"] = pen
    diag = dict(region=region, band=band, tcrt_penalty=pen, n_mismatch_rows=int(df.mismatch.sum()),
                median_power_share_top512=float(np.median(kept)) if kept else np.nan,
                min_power_share_top512=float(np.min(kept)) if kept else np.nan,
                files_effnop_over_512=n_eff_over)
    return df, diag


# ------------------------------------------------------------------------------
# Main
# ------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    cc.add_common_args(ap)
    args, _ = ap.parse_known_args()

    jobs = [(r, b, args.data_root) for r in cc.REGIONS for b in cc.BANDS]
    results = cc.run_parallel(region_band, jobs, args.workers)
    df = pd.concat([r[0] for r in results], ignore_index=True)
    diag = pd.DataFrame([r[1] for r in results])
    d = cc.out_dir(args.out_root, NAME)
    df.to_csv(f"{d}/crt_per_link_seed.csv", index=False)

    per_link = (df.groupby(["region", "band", "condition", "link"])[["CRT", "T_CRT", "mismatch"]]
                .agg({"CRT": "mean", "T_CRT": "mean", "mismatch": "max"}).reset_index())
    grp = per_link.groupby(["region", "band", "condition"])
    stats = grp.agg(CRT_mean=("CRT", "mean"), CRT_median=("CRT", "median"), CRT_n=("CRT", "count"),
                    T_CRT_mean=("T_CRT", "mean"), T_CRT_median=("T_CRT", "median"),
                    T_CRT_n=("T_CRT", "count"),
                    links_with_mismatch=("mismatch", "mean")).reset_index()
    clean = (df[df.mismatch == 0].groupby(["region", "band", "condition", "link"])["T_CRT"].mean()
             .groupby(["region", "band", "condition"]).mean())
    stats = stats.merge(clean.rename("T_CRT_mean_no_mismatch").reset_index(),
                        on=["region", "band", "condition"], how="left")
    stats.to_csv(f"{d}/crt_stats.csv", index=False)
    diag.to_csv(f"{d}/crt_diagnostics.csv", index=False)

    # Figure: rows CRT / T-CRT, columns bands, one curve per region
    x = np.arange(1, len(cc.CONDITIONS) + 1)
    fig, axes = plt.subplots(len(ROWS), len(cc.BANDS), figsize=(2.6 * len(cc.BANDS), 2.6 * len(ROWS)),
                             sharex=True, squeeze=False)
    for i, (col, ylabel, ylim, ystep) in enumerate(ROWS):
        for j, band in enumerate(cc.BANDS):
            ax = axes[i, j]
            for region in cc.REGIONS:
                s = stats[(stats.region == region) & (stats.band == band)].set_index("condition")
                ax.plot(x, s.loc[cc.CONDITIONS, f"{col}_mean"], color=REGION_COLOR[region],
                        marker="o", ms=4.0, lw=1.6, label=cc.REGION_TEX[region])
            ax.set_xlim(0.6, len(cc.CONDITIONS) + 0.4)
            ax.set_ylim(*ylim)
            ax.yaxis.set_major_locator(MultipleLocator(ystep))
            ax.set_xticks(x)
            ax.set_xticklabels([cc.SCEN_TEX[c] for c in cc.CONDITIONS], fontsize=7)
            ax.tick_params(axis="y", labelsize=7, labelleft=(j == 0))
            ax.grid(axis="y", color="0.85", linestyle="--", linewidth=0.6)
            ax.set_axisbelow(True)
            ax.set_box_aspect(1)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            if j == 0:
                ax.set_ylabel(ylabel, fontsize=8)
            if i == 0:
                ax.set_title(cc.BAND_LABEL[band], fontsize=9)
            if i == len(ROWS) - 1:
                ax.set_xlabel(r"Scenario (vs $\mathrm{S_6}$)", fontsize=8)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels),
               bbox_to_anchor=(0.5, -0.02), fontsize=8, frameon=False)
    plt.tight_layout(rect=[0, 0.04, 1, 1])
    for ext in ("png", "eps"):
        fig.savefig(f"{d}/crt_tcrt.{ext}", format=ext, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"saved -> {d}/")


if __name__ == "__main__":
    main()
