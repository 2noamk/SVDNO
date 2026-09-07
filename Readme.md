# Reworked SFO experiment code and results

This branch contains the full deep revised SFO, the FNO/SVD-NO/MambaGalerkin adapters, shared data and training code, the eight configurations actually benchmarked, and the final results. The original baseline model implementations remain unchanged; fixes to the original experiment drivers and evaluation utilities are included.

- [Final 32-run comparison](docs/BENCHMARK_RESULTS_20260907.md)
- [Dataset contracts, hyperparameters, model sizes, and provenance](docs/EXPERIMENT_PROTOCOL.md)
- [Revised filter specification and mathematical limits](docs/FILTER_THEORY.md)
- [Original-repository bugs and required fixes](docs/ORIGINAL_REPO_BUGS_AND_FIXES.md)
- [Machine-readable final results](research_audit/four_model_cluster_20260906/final_results_20260907.json)

All 32 experiments completed: **8 datasets × 4 models, seed 0, 500 epochs each**. This is an exploratory comparison using source settings where recoverable and documented fallbacks otherwise; parameter counts are not tightly matched. Darcy, compressible flow, and corrected 2D reaction–diffusion use independent test splits. The original five tasks have validation-only results, labelled separately.

## Run an experiment

From the repository root, using Python 3.11 or newer and an appropriate PyTorch environment:

```bash
python -m pip install -e '.[test,legacy]'
python -m pytest -q
python -m sfo.train --config configs/viability/darcy_2d.json \
  --data-path /path/to/2D_DarcyFlow_beta1.0_Train.hdf5 \
  --output runs/darcy_2d/sfo/seed_0 --seed 0 --device cuda --variant sfo
```

Use `--variant fno`, `--variant svdno`, or `--variant mamba` with the same dataset configuration to select a baseline. The driver applies the per-model overrides stored in that configuration. Pass `--resume` only to continue a matching unfinished run. `--dry-run` checks real-data shapes and a forward/backward pass.

Dataset sources and filenames are recorded in `configs/datasets.json`; `python -m sfo.acquire --help` describes download/hash verification. Datasets and trained checkpoint files remain external to Git. All completed metrics are included.

MNO requires its compiled CUDA selective-scan environment in addition to the general dependencies above. The completed runs used PyTorch 2.6.0+cu126 on H100 GPUs. The original model files and license are in `sfo/vendor/mamba_galerkin/`, with byte-level provenance in `PROVENANCE.json`. The additional numerical verifier is `python -m scripts.verify_mamba --original-root /path/to/original/MambaGalerkin --output /path/to/check.json`. General CPU tests do not replace the archived GPU MNO verification.

The experiment package is in `sfo/`, the actual benchmark settings are in `configs/viability/`, and final JSON data is in `research_audit/four_model_cluster_20260906/`. Cluster schedulers, job-launch templates, queue-management code, and intermediate cluster logs are deliberately omitted.

## Original SVD-NO documentation

# **Singular-Value-Decomposed Neural Operator (SVD-NO)**  
Learning PDE solution operators via an explicit, trainable SVD kernel layer  

---

## 🗺️ Repository layout
```text
SVDNO/
├── svd1d.py # 1-D core
├── svd2d.py # 2-D core
├── svd3d.py # 3-D core
│
├── allen_cahn/
│ └── svd1d_ac.py # driver
├── darcy/
│ └── svd2d_darcy.py # driver
└── … (other PDE folders)
```

### Core files
| File | Purpose |
|------|---------|
| `svd1d.py` | End-to-end 1-D operator (`SVD1d`) plus backbones (`MLP/LSTM/TCN`) and kernel layer. |
| `svd2d.py / svd3d.py` | Same idea for 2-D / 3-D grids (MLP backbone). |
---

## 📊  Paper results

| PDE                     | Driver script                     | Test 100 * rel. L₂ error (%) |
|-------------------------|-----------------------------------|-----------------------|
| 2-D Darcy Flow          | `darcy/svd2d_darcy.py`            | **3.33** |
| 1-D Diffusion–Reaction  | `diffusion_reaction/svd1d_dr.py`  | **0.36** |
| 1-D Diffusion–Sorption  | `diffusion_sorption/svd1d_ds.py`  | **0.10** |
| 1-D Allen–Cahn          | `allen_cahn/svd1d_ac.py`          | **0.07** |
| 2-D Shallow Water       | `shallow_water/svd2d_sw.py`       | **0.33** |

---

## 📥  Datasets

All benchmark data are publicly available.  
The first four can be downloaded from the **PDENNEval** collection on DaRUS  
<https://doi.org/10.18419/darus-2986>.

| PDE & Dim.               | Filename (DaRUS)                         | Size |
|--------------------------|------------------------------------------|------|
| 1-D Diffusion–Reaction   | `ReacDiff_Nu0.5_Rho1.0.hdf5`             | 3.9 GB |
| 1-D Diffusion–Sorption   | `1D_diff-sorp_NA_NA.h5`                  | 4.0 GB |
| 2-D Darcy Flow           | `2D_DarcyFlow_beta1.0_Train.hdf5`        | 1.3 GB |
| 2-D Shallow Water        | `2D_rdb_NA_NA.h5`                        | 6 GB |
| 1-D Allen-Cahn           | — see <http://aisccc.cn/database/data-details?id=52&type=resource> / <https://drive.google.com/uc?id=10Ee3EqcZyAE0s1Q_rO5XbrRwYZDYKf-o>| 3.9 GB |


