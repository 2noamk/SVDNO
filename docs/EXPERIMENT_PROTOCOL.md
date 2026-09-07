# Four-model viability run — September 6, 2026

This describes the completed 32-run experiment protocol. See [the final results](BENCHMARK_RESULTS_20260907.md).

## Frozen scope

Train the **full deep SFO, original FNO, Noam's published SVD-NO and original MambaGalerkin MNO** on eight existing datasets. Each combination receives **500 epochs, including shallow water**, with seed 0: 32 full-length runs. This is an exploratory viability screen. It does not establish a statistically reliable ranking, reproduce every historical paper result, or constitute a final parameter-matched publication comparison.

No shear, additional Navier–Stokes dataset, Maxwell, 3D task or U-Net is included. The original experiment outputs remain untouched. New outputs are under `/scratch/gpfs/EHAZAN/gm3460/SFO_four_model_20260906/runs`.

| Dataset | Spatial grid | Input → output | Epochs | Batch |
|---|---:|---|---:|---:|
| Allen–Cahn | 256 | Initial field → 101 frames | 500 | 50 |
| 1D diffusion–reaction | 256 | Initial field → 101 frames | 500 | 50 |
| Diffusion–sorption | 256 | Initial field → 101 frames | 500 | 50 |
| Cahn–Hilliard | 256 | Initial field → 101 frames | 500 | 50 |
| Shallow water | 128 × 128 | Initial height → 101 frames | **500** | 1 |
| Darcy | 128 × 128 | Coefficient → steady solution | 500 | 20 |
| Compressible flow, random Mach 0.1 | 256 × 256 | Four initial fields → 20 future frames | 500 | 1 |
| Coupled 2D reaction–diffusion | 128 × 128 | Ten frames of both fields → 91 future frames | 500 | 1 |

The original five tasks retain the existing 101-frame target contract, which includes reconstruction of the observed initial frame. The runner additionally records future-only errors; these should be used when discussing forecasting. The corrected reaction–diffusion task uses released frames 0–9 as inputs and 10–100 as targets. It is a different, explicitly labelled task from the earlier one-frame experiment. Cahn–Hilliard retains the previously agreed reduction to 256 spatial points. Compressible flow retains the agreed cell-average reduction to 256².

## Why FNO was unnecessarily large

The earlier rerun set the 2D FNO to width 64 and 16 Fourier modes per axis. The supplied original 2D drivers use width 20 and 12 modes. The four Fourier layers each contain two complex weight tensors of shape `(width, width, modes, modes)`, so their spectral tensor-entry count is

\[
8w^2m^2.
\]

Counting real and imaginary parts separately doubles that spectral contribution. In 1D there is one complex tensor per layer, giving `4*w*w*m` complex entries. These are elementary parameter-count identities, not theoretical contributions.

For one input field and 101 outputs:

| FNO configuration | Stored tensor entries | Real scalar degrees of freedom |
|---|---:|---:|
| Original 1D: width 64, modes 16 | **300,325** | 562,469 |
| Original 2D: width 20, modes 12 | **478,277** | 939,077 |
| Previous rerun 2D: width 64, modes 16 | 8,426,853 | 16,815,461 |

The first two stored-entry counts exactly match the manuscript's reported FNO counts. The large rerun was therefore not necessary to reproduce those settings. The new configurations restore **64/16 in 1D and 20/12 in 2D**, without changing FNO's implementation. Report real scalar counts consistently across methods; do not compare a complex-tensor entry count to a real-parameter count without explaining the convention.

## Model provenance and settings

SFO retains the revised fixed filter bank and its complete lifting, four residual operator/MLP blocks and output head. Only the basic filter convolution has the mathematical guarantees studied in the theory work. Those results do not automatically prove guarantees for the complete nonlinear trained network.

FNO's source is `baselines/fno/fno.py`. SVD-NO's sources are `svd1d.py` and `svd2d.py`. These three files are byte-for-byte unchanged from their original repository versions; their hashes are recorded in `research_audit/baseline_sources.json`.

The eleven MambaGalerkin library files in `sfo/vendor/mamba_galerkin` are byte-for-byte copies of the user's original `IWS26/MambaGalerkinTransformerOg/libs`, with the original license retained and hashes in `PROVENANCE.json`. The active model uses **two scans, forward and reverse along the flattened spatial sequence**, followed by its original spectral decoder. The original decoder already supports 1D through `spacial_dim=1`; no new 1D architecture or artificial square reshaping was introduced. All current 2D grids are square, as required by the original decoder. Neither the modified MambaGalerkin folder nor the separate alias-free MNO repository is used.

| Dataset | SFO width/rank | SVD-NO width/rank; function network | MNO width |
|---|---|---|---:|
| Allen–Cahn | 64 / 16 | 128 / 8; LSTM hidden 32, layers 4 | 80 |
| 1D diffusion–reaction | 64 / 20 | 512 / 3; LSTM hidden 128, layers 3 | 80 |
| Diffusion–sorption | 32 / 20 | 128 / 8; MLP hidden 32, layers 6 | 80 |
| Cahn–Hilliard | 64 / 20 | 64 / 8; MLP hidden 5, layers 2 | 80 |
| Shallow water | 64 / 20 | 512 / 4; MLP hidden 64, layers 3 | 96 |
| Darcy | 64 / 20 | 128 / 9; MLP hidden 128, layers 2 | 96 |
| Compressible flow | 64 / 20 | 192 / 8; MLP hidden 64, layers 3 | 96 |
| Coupled 2D reaction–diffusion | 64 / 20 | 192 / 8; MLP hidden 64, layers 3 | 96 |

SVD-NO has four operator layers. Its AC, DR1D, DS, SW and Darcy choices follow Table 1 of the [SVD-NO paper](https://arxiv.org/html/2511.10025v1); CH follows the supplied CH driver defaults. The two newer coupled-field tasks use a documented moderate-size fallback. These choices intentionally prioritize recovered source settings for this first screen.

MNO uses four original encoder layers, state size 16 and a two-layer spectral decoder of width 16; Fourier modes are 16 in 1D and 12 in 2D. The inspected original RD2D default, width 256/depth 6/decoder width 32, constructs about 4.9 million parameters, and does not reproduce the manuscript's approximately 0.72-million-parameter MNO column. The new settings are consequently labelled a moderate-size fallback, **not a reconstruction of that historical column**. [MNO paper](https://arxiv.org/abs/2410.02113).

Actual real scalar counts measured in the cluster environment:

| Dataset | SFO | FNO | SVD-NO declared | MNO |
|---|---:|---:|---:|---:|
| Allen–Cahn | 335,845 | 562,469 | 269,737 | 305,877 |
| 1D diffusion–reaction | 401,381 | 562,469 | 3,003,542 | 305,877 |
| Diffusion–sorption | 102,437 | 562,469 | 222,697 | 305,877 |
| Cahn–Hilliard | 401,381 | 562,469 | 48,959 | 305,877 |
| Shallow water | 401,445 | 939,077 | 1,973,289 | 697,525 |
| Darcy | 394,945 | 926,177 | 464,457 | 691,025 |
| Compressible flow | 400,272 | 936,428 | 480,276 | 696,448 |
| Coupled 2D reaction–diffusion | 407,926 | 949,906 | 524,666 | 704,614 |

These are **not tightly parameter-matched configurations**. In particular, SVD-NO's recovered DR1D and SW settings are much larger, its CH defaults are much smaller, and SFO's DS setting is small. Any promising ranking must be followed by controlled size/tuning comparisons before publication. Do not describe the present screen as establishing superior accuracy at equal parameter budgets.

Original 1D SVD-NO declares an unused kernel module. It remains present to preserve the source, but its unused real parameter counts are separately recorded: AC/DS 16,576, DR1D 262,665, CH 4,224. All other expected parameters must receive finite gradients in the preflight.

## Corrections retained and implementation limits

The SVD wrapper moves the original unregistered quadrature tensors with the model, retains their values, extracts its prediction tensor and includes its original two Gram penalties with weight 1. Output, auxiliary loss and gradients were compared against fresh instances of the unmodified source.

The user permits mathematically correct fixes. Nonetheless, **no internal Gram rearrangement, Gaussian-envelope reinterpretation or coordinate rewrite is currently applied**. The original SVD-NO choices remain: 2D internally generated coordinates on `[0,3]`, quadrature on `[0,grid_range]` with default 1; envelope indexing `x[...,1]`; unconstrained sigma; and a full learned rank-by-rank matrix. The coordinate and envelope interpretations are ambiguous, especially with multiple fields/history. Their retention is a source-faithfulness choice, not an assertion that they are ideal or mathematically consistent with the paper's intended description. MNO and FNO internals are likewise unchanged.

Common driver corrections apply the same dataset, split, target and supervised objective to each method. CFD and coupled RD2D use **training-standardized MSE**, and checkpoint selection minimizes validation standardized MSE. This prevents large-unit fields from dominating the optimization solely because of scale. Physical aggregate, per-field and future-only relative errors remain reported. The other tasks retain the existing relative-L2 objective. This loss change addresses the observed CFD field imbalance; five-step preflights alone cannot establish that the eventual velocity predictions will improve.

Normalization, when configured, is fitted only on training trajectories, and the real training run uses the entire training subset rather than the pilot's four-example timing sample. The original five datasets retain their paper-style 90/10 **validation-only** screen; Darcy, CFD and corrected RD2D use fixed train/validation/test splits. Validation-selected scores on the first five must not be called independent test results.

All methods share the existing Adam/StepLR recipe and per-dataset batch/epoch budget. SVD-NO additionally retains its auxiliary penalty; MNO has gradient clipping at 0.99. This is a common training protocol, not each method's complete original optimization recipe. Convergence and method-appropriate tuning remain necessary before a final comparison.

## Reproducibility evidence

All 32 runs completed with seed 0 and 500 epochs. The final JSON preserves per-example, per-field, and temporal metrics as produced by the training driver. The original MNO selective scan and adapter passed forward/backward comparisons on an H100; the numerical report is in `research_audit/four_model_cluster_20260906/mamba_check_h100.json`.

The original deployed training fingerprint was `69bb308fe00058b9e64864b1827e1277dae9c41fdf719a893e8a1ee1b4258731`; its 33-file manifest is in `research_audit/four_model_deployment_manifest_20260906.json`. All deployed files match this branch byte-for-byte. The full repository also retains unused legacy STU files, so its whole-checkout fingerprint differs from the smaller deployment. Strict checkpoint resume requires the original source file set and matching data/configuration; this branch starts new experiments normally.
