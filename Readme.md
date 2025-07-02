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


