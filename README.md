# Wireless Digital Twin Fidelity Effects

Code to reproduce the results and figures of two companion studies on how the
geometric and material fidelity of a ray-tracing wireless digital twin (DT)
affects the radio channel and downstream wireless tasks.

- **Manuscript 1** (channel metrics, Campaign 1): *Disentangling Material and Geometric Fidelity in Ray-Tracing-Based Wireless Digital Twins*
<!--
- **Manuscript 2** (downstream tasks, Campaign 2): *[title, to be added]*
-->
The ray-traced data are archived on Zenodo. This repository contains the code
that computes every metric, figure, and table of the manuscripts from these data.

---

## Contents

```
Wireless_Digital_Twin_Fidelity_Effects/
├── README.md
├── LICENSE                          MIT (code)
├── requirements.txt
├── manuscript1_channel_metrics/     scripts for Manuscript 1
│   ├── campaign1_common.py          shared settings and helpers
│   ├── fig_propagation_mechanism.py
│   ├── table_nop_effnop.py
│   ├── fig_rms_ds_dpr.py
│   ├── fig_angular_spread.py
│   ├── fig_dom_phase.py
│   ├── fig_capacity.py
│   ├── fig_doppler.py
│   └── fig_crt.py
```

---

## Requirements

Python 3.10 or newer with NumPy, pandas, and matplotlib. The analysis does not
need Sionna RT or a GPU.

```bash
pip install -r requirements.txt
```

---

## Manuscript 1: channel metrics (Campaign 1)

### 1. Download the data

The data are available at **https://doi.org/10.5281/zenodo.24313625**
(license CC BY 4.0, about 32 GB in total):

| File | Content | Size |
|---|---|---|
| `campaign1_R1_paths.zip` | region R1 (open LoS street) | 3.4 GB |
| `campaign1_R2_paths.zip` | region R2 (links obstructed by foliage) | 7.2 GB |
| `campaign1_R3_paths.zip` | region R3 (reflection-dominated NLoS corner) | 1.5 GB |
| `campaign1_mapwide_paths.zip` | map-wide grid of 620 links | 22.3 GB |
| `campaign1_positions.zip` | RX positions and map-wide link list | < 1 MB |
| `campaign1_README.txt` | data layout and field definitions | < 1 MB |

Download them from the record page, or from a terminal:

```bash
mkdir -p data/campaign1_zips && cd data/campaign1_zips
for f in campaign1_R1_paths.zip campaign1_R2_paths.zip campaign1_R3_paths.zip \
         campaign1_mapwide_paths.zip campaign1_positions.zip campaign1_README.txt; do
    wget -c "https://zenodo.org/records/24313625/files/$f?download=1" -O "$f"
done
cd ../..
```

### 2. Unzip

Unzip all archives into `data/campaign1/`. The archives already contain the
`paths/` and `positions/` folders, so no folder needs to be created or renamed.

```bash
mkdir -p data/campaign1
for z in data/campaign1_zips/*.zip; do unzip -q "$z" -d data/campaign1; done
```

The result must look like this:

```
data/campaign1/
├── paths/
│   ├── Loc1/C1/3p5GHz/rx0000_seed1.npz ...
│   ├── Loc2/ ...
│   ├── Loc3/ ...
│   └── MapWide/C1/3p5GHz/link00000_seed1.npz ...
└── positions/
    ├── positions_Loc1.csv, positions_Loc2.csv, positions_Loc3.csv
    └── mapwide_links.csv
```

The zip files in `data/campaign1_zips/` can be deleted afterwards.

### 3. Run the scripts

Run every script **from the repository root**. With the layout above, no path
needs to be changed:

```bash
python manuscript1_channel_metrics/fig_propagation_mechanism.py
python manuscript1_channel_metrics/table_nop_effnop.py
python manuscript1_channel_metrics/fig_rms_ds_dpr.py
python manuscript1_channel_metrics/fig_angular_spread.py
python manuscript1_channel_metrics/fig_dom_phase.py
python manuscript1_channel_metrics/fig_capacity.py
python manuscript1_channel_metrics/fig_doppler.py
python manuscript1_channel_metrics/fig_crt.py
```

Options shared by all scripts:

| Option | Default | Use |
|---|---|---|
| `--data-root` | `data/campaign1/paths` | set it if the data are stored elsewhere, e.g. `--data-root /mnt/disk/campaign1/paths` |
| `--out-root` | `manuscript1_outputs` | main output folder |
| `--workers` | all CPU cores | number of parallel processes |
| `--freqs` | `3p5GHz 60GHz` | bands shown in the figures (not available in `table_nop_effnop.py` and `fig_crt.py`, which always use all four bands) |

Example with all four bands in the figure:

```bash
python manuscript1_channel_metrics/fig_rms_ds_dpr.py --freqs 3p5GHz 13GHz 28GHz 60GHz
```

`fig_crt.py` takes the longest, since it computes pairwise path distances for every link.

### 4. Outputs

Each script writes to its own subfolder of `manuscript1_outputs/`:

| Script | Manuscript item | Output subfolder |
|---|---|---|
| `fig_propagation_mechanism.py` | dominant propagation mechanism figure | `propagation_mechanism/` |
| `table_nop_effnop.py` | NoP / EffNoP table (LaTeX and PNG) | `nop_effnop/` |
| `fig_rms_ds_dpr.py` | RMS delay spread figure and DPR table | `rms_ds_dpr/` |
| `fig_angular_spread.py` | AoD angular spread figure | `angular_spread/` |
| `fig_dom_phase.py` | dominant-path phase deviation CDF figure | `dom_phase/` |
| `fig_capacity.py` | wideband capacity figure | `capacity/` |
| `fig_doppler.py` | RMS Doppler spread vs RX speed figure | `doppler/` |
| `fig_crt.py` | CRT and T-CRT figure | `crt/` |

Figures are saved as PNG and EPS. The CSV files next to them hold the values
quoted in the text: means, medians, percentiles, percentage changes, and
Cohen's d of the fidelity steps.

### Naming

The data and code use the simulation names; the manuscript uses the paper names.

| Data / code | Manuscript |
|---|---|
| `Loc1`, `Loc2`, `Loc3`, `MapWide` | R1, R2, R3, map-wide |
| `C1` ... `C6` | S1 ... S6 |
| `3p5GHz`, `13GHz`, `28GHz`, `60GHz` | 3.5, 13, 28, 60 GHz |

| Scenario | Geometry | Materials |
|---|---|---|
| S1 | buildings only | all concrete |
| S2 | buildings only | high-fidelity (HF) |
| S3 | buildings and street-level objects | all concrete |
| S4 | buildings and street-level objects | HF |
| S5 | full scene with foliage | all concrete |
| S6 | full scene with foliage | HF (reference) |

### Scope

The scene files used for ray tracing are not part of this release. All results
are computed from the released path data, which contain the deduplicated paths
of every link, scenario, band, and seed (see `campaign1_README.txt` in the
Zenodo record for the field definitions).

<!--
---

## Manuscript 2: downstream tasks (Campaign 2)

To be added.
-->
---

## License

Code: MIT (see `LICENSE`). Data: CC BY 4.0 (Zenodo record).

## Citation

Please cite the following source:
```python

  @misc{yildirim2026disentanglingmaterialgeometricfidelity,
      title={Disentangling Material and Geometric Fidelity in Ray-Tracing-Based Wireless Digital Twins}, 
      author={Bumin K. Yildirim and Asmaa Abdallah and Abdulkadir Celik and Ahmed M. Eltawil},
      year={2026},
      eprint={2612.09180},
      archivePrefix={arXiv},
      primaryClass={cs.NI},
      url={https://arxiv.org/abs/2612.09180}, 
}

```
