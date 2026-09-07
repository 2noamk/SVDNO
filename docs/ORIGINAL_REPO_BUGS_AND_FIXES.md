# Original SVDNO repository: bugs and required fixes

**Handoff for repairing the existing experiments.** Prepared 5 September 2026.

**Source version:** [`2noamk/SVDNO`, commit `32211868a30c78401913158da27b837a4339105c`](https://github.com/2noamk/SVDNO/tree/32211868a30c78401913158da27b837a4339105c). All source links and line numbers below refer to this original commit, before the local fixes. Check whether an item has already been corrected on your branch before implementing it.

**Scope:** existing SFO and baseline code, preprocessing, metrics, and experiment reporting. This document does not prescribe a replacement architecture, new datasets, or the newly added training package. The main audit covered Allen–Cahn, diffusion–reaction, diffusion–sorption, Cahn–Hilliard, scalar shallow water, and their shared utilities. Additional defects directly observed in shared code are identified explicitly. Maxwell experiments and every historical baseline variant have not been exhaustively audited.

A confirmed source defect does **not** establish that a published number used that version or code path. Run logs, source versions, data files, and checkpoints are needed to determine which results are affected.

**Priority:** P0 means resolve before accepting results from the affected experiment; P1 means repair before treating the repository as reproducible. Items labeled **architecture/protocol decision** describe mismatches or unsupported claims, rather than inherently invalid modeling choices.

## A. Confirmed implementation defects

### 01. FNO and SFO use different temporal sampling — P0

**Locations:**

| Original FNO driver | Extra temporal factor in loader call |
|---|---:|
| [`allen_cahn/fno1d_ac.py:65`](https://github.com/2noamk/SVDNO/blob/32211868a30c78401913158da27b837a4339105c/allen_cahn/fno1d_ac.py#L65) | ×8 |
| [`dr/fno1d_dr.py:62`](https://github.com/2noamk/SVDNO/blob/32211868a30c78401913158da27b837a4339105c/dr/fno1d_dr.py#L62) | ×6 |
| [`ds/fno1d_ds.py:58`](https://github.com/2noamk/SVDNO/blob/32211868a30c78401913158da27b837a4339105c/ds/fno1d_ds.py#L58) | ×6, hardcoded |
| [`cahn_hilliard/fno1d_ch1.py:70`](https://github.com/2noamk/SVDNO/blob/32211868a30c78401913158da27b837a4339105c/cahn_hilliard/fno1d_ch1.py#L70) | ×8 |
| [`sallow_water/fno2d_sw.py:69`](https://github.com/2noamk/SVDNO/blob/32211868a30c78401913158da27b837a4339105c/sallow_water/fno2d_sw.py#L69) | ×6 |

**Problem:** the corresponding SFO drivers do not apply these extra factors. The models can therefore predict different numbers of frames and be evaluated at different physical times. For example, striding a 101-frame trajectory by eight yields 13 frames and omits its final frame.

**Required fix:** define one explicit time-index selection per PDE and use it for every compared method. Remove unexplained method-specific factors. Verify the paper's claimed 101-frame horizon against the actual source; removing the extra factors alone does not establish that a 201-frame file becomes a 101-frame task. Derive output dimensions from the agreed selection and assert them.

**Acceptance check:** for the same trajectory ID, SFO and each baseline load identical target tensors, time indices, and physical times. Save those indices in the run record.

**Historical results:** different target tasks require matched reruns, unless original logs prove that the published runs already used the same task.

### 02. Baseline coordinate construction changes at evaluation — P0

**Location:** [`baselines/train_baseline.py::train_and_test_grid`](https://github.com/2noamk/SVDNO/blob/32211868a30c78401913158da27b837a4339105c/baselines/train_baseline.py#L65), especially training lines 74–78 and evaluation lines 178–182.

**Problem:** the 2D training grid spans `[0,3]`, while its evaluation grid spans `[0,1]`. In addition, training handles `in_channels == 1` in its 1D grid branch, but evaluation handles only `in_channels == 2`; the former can reuse a stale training grid, including its batch size. Spatial dimension is also being inferred from channel-count conventions.

**Required fix:** use one grid-building function for both phases, based on explicit spatial dimension and the input batch shape. Either consistently normalize coordinates or consistently use physical coordinates. Define that transformation once; pass physical spacings separately to PDE residuals.

**Acceptance check:** instrument a model to capture its coordinate input. Identical samples must receive identical coordinates in training and evaluation. Exercise the `in_channels == 1` case, rectangular grids, and a smaller final batch.

**Historical results:** for the 2D mismatch, correcting evaluation on an old checkpoint is a useful diagnostic, but does not substitute for training and evaluating under a consistent representation.

### 03. A prediction tensor with three examples is unpacked as auxiliary outputs — P1

**Location:** [`train_model.py:306–312`](https://github.com/2noamk/SVDNO/blob/32211868a30c78401913158da27b837a4339105c/train_model.py#L306).

**Problem:** evaluation checks `len(model_output) == 3`. A tensor with batch size three satisfies this condition, so its three examples are mistaken for `(out, gramm_phi, gramm_psi)`.

**Required fix:** unpack only when the result is a list/tuple of the expected length. Use the same return-handling function in training and evaluation, and validate output/target shapes before calculating loss.

**Acceptance check:** a normal tensor prediction works for batches of sizes one, three, and a larger size. A genuine three-item auxiliary return also works.

**Historical results:** reevaluate affected checkpoints if the training path was otherwise correct. Removing dropped evaluation batches can expose this bug, so fix it together with item 04.

### 04. Evaluation drops examples and still divides by the complete sample count — P0 when a remainder exists

**Location:** [`read_data.py::read_single_data`, lines 458–461](https://github.com/2noamk/SVDNO/blob/32211868a30c78401913158da27b837a4339105c/read_data.py#L458); also the other evaluation loaders using `drop_last=True`. Shared trainers divide by `ntest`.

**Problem:** the final incomplete batch is omitted. The accumulated loss is then divided by a count that includes omitted examples, biasing the mean downward. A small evaluation partition can produce no batches. This defect has no effect when the sample count is divisible by the batch size.

**Required fix:** retain every validation/test example. Accumulate per-example loss sums and the actual number seen; assert that this count equals the partition size. Reject an empty partition.

**Acceptance check:** use 103 examples with batch size 50 and known per-example relative error one. The reported mean must be one, with all 103 examples evaluated. Repeat with fewer than 50 examples.

**Historical results:** reevaluation is sufficient if a complete, correctly trained checkpoint exists and the omitted examples are available.

### 05. Unrestricted `squeeze()` can remove semantic axes — P1

**Location:** [`read_data.py:451`](https://github.com/2noamk/SVDNO/blob/32211868a30c78401913158da27b837a4339105c/read_data.py#L451), and `read_ds_data` around line 367.

**Problem:** bare `squeeze()` removes every singleton dimension, potentially including the sample, time, or spatial axis. Shapes then depend on sample count or horizon rather than on the declared data layout.

**Required fix:** remove only the specific singleton variable axis, after checking its meaning. Keep time, variable, sample, and spatial ordering explicit. Do not silently discard a variable when the file has multiple fields.

**Acceptance check:** loader fixtures with one sample, one input frame, and multiple variables preserve the documented axes. Unsupported layouts fail with a clear error before model construction.

### 06. An accepted `l1` option can produce no training updates — P0 for that option

**Locations:** the five SFO argument parsers, for example [`allen_cahn/stu_ac_mlp.py:142`](https://github.com/2noamk/SVDNO/blob/32211868a30c78401913158da27b837a4339105c/allen_cahn/stu_ac_mlp.py#L142), and [`train_model.py:268–275`](https://github.com/2noamk/SVDNO/blob/32211868a30c78401913158da27b837a4339105c/train_model.py#L268).

**Problem:** the command line accepts `l1`, but backward is called only for `l2` or `mse`. An unsupported option can reach `optimizer.step()` with no gradients.

**Required fix:** either implement and document the intended L1 objective, or reject it in both argument validation and the trainer. Make the advertised loss choices match the implementation.

**Acceptance check:** every accepted loss produces finite, nonzero gradients and changes parameters on a nontrivial fixture. Unsupported names fail immediately.

**Historical results:** any run that skipped backward must be rerun; ordinary `l2` runs are not affected by this specific branch.

### 07. PINO uses incorrect physical spacings and has additional objective defects — P0

**Locations:** [`baselines/train_baseline.py:142–149`](https://github.com/2noamk/SVDNO/blob/32211868a30c78401913158da27b837a4339105c/baselines/train_baseline.py#L142) and [`baselines/fno/pino_loss.py::pde_loss`, lines 412–415](https://github.com/2noamk/SVDNO/blob/32211868a30c78401913158da27b837a4339105c/baselines/fno/pino_loss.py#L412).

**Confirmed problems:**

- Downsampling integers are assigned directly to `dx` and `dt`. A factor-four spatial stride is not a physical spacing of four.
- With `pino=True, loss_type='mse'`, the physics terms are added to `l2`, but backward uses `mse`. The optimized objective silently omits physics.
- [`swe_2d_loss`](https://github.com/2noamk/SVDNO/blob/32211868a30c78401913158da27b837a4339105c/baselines/fno/pino_loss.py#L133) assumes separate height and velocity components. This contract is incompatible with an ordinary scalar-height trajectory tensor; a last time axis can be mistaken for a variable axis, or a genuine singleton variable axis leaves empty velocity slices.
- An additional existing-repository defect, outside the five main audited paper tasks: [`burger_1d_loss`, lines 13–16](https://github.com/2noamk/SVDNO/blob/32211868a30c78401913158da27b837a4339105c/baselines/fno/pino_loss.py#L7), computes the time derivative as `pred - pred`, identically zero. Its term named initial-condition loss compares the entire trajectory.

**Required fix:** obtain physical coordinate/time differences after downsampling; support separate axis spacings where needed. Separate data loss, initial-condition loss, and PDE residual, then compose the actual optimized objective once. Validate field names and axes before dispatching to a residual. Reject incompatible scalar SWE use unless a mathematically justified formulation is implemented. Correct the Burgers time slices and initial-time selection. Check every residual actually used by a reported PINO experiment against that dataset's coefficients, units, boundary treatment, and variable layout. Passing correct spacings alone does not validate the whole residual.

**Acceptance check:** use analytic function fixtures to verify temporal and spatial derivatives, their shapes, and convergence under grid refinement. A time-linear field must have the correct nonzero time derivative. Check that changing a physics weight changes parameter gradients for every supported loss mode. Scalar SWE input must not enter a three-field residual silently. These are unit checks, not replacement benchmark datasets.

**Historical results:** a run optimized with an incorrect or omitted physics term generally requires retraining. A guard that refuses invalid inputs is useful, but is not completion of the PINO repair.

### 08. `MaxError` does not compute the reported per-example maximum error — P1

**Location:** [`utils.py::MaxError`, lines 213–222](https://github.com/2noamk/SVDNO/blob/32211868a30c78401913158da27b837a4339105c/utils.py#L213), called by both shared trainers.

**Problem:** examples and other axes are flattened together before taking a maximum, and remaining coordinates/channels are averaged. The trainer then divides this batch statistic by `ntest`. The result depends on how examples are grouped into batches.

**Required fix:** compute each example's maximum absolute error over all intended spatial/time/variable axes, sum across examples, then divide once by the number evaluated. If a different quantity is intended, name it and define it explicitly. Keep absolute-error units distinct from percentages.

**Acceptance check:** for absolute errors `[[1,3],[4,0]]`, the per-example maxima are three and four, and their mean is 3.5. The result must be invariant to evaluating together or separately.

**Historical results:** recompute this metric from saved predictions/checkpoints. This defect alone does not invalidate relative-L2 scores.

### 09. Boundary-error width differs from the manuscript — P1

**Location:** [`train_model.py:368`](https://github.com/2noamk/SVDNO/blob/32211868a30c78401913158da27b837a4339105c/train_model.py#L368), calling `boundary_interior_l2_rel` with its default three-cell width.

**Problem:** the manuscript specifies a strip of approximately 10% of the grid, but the call uses three cells. The diagnostic is also calculated even when it is not requested.

**Required fix:** implement the stated strip definition explicitly. For multidimensional grids, define the rule per axis and the union of boundary strips. Compute the diagnostic only when enabled. Specify how a region with zero target norm is reported.

**Acceptance check:** at 256 points, the floor-rounded 10% rule uses 25 cells at each end. Test a rectangular grid and check that boundary/interior masks partition the spatial grid without overlap.

**Historical results:** recompute the boundary/interior table; this does not require retraining if suitable predictions/checkpoints exist.

### 10. Reported epoch MSE is an unweighted mean of batch means — P1 for that diagnostic

**Locations:** `train_model.py:276,377`; `baselines/train_baseline.py:152,237`.

**Problem:** each batch's mean MSE receives equal weight, including a smaller final batch. With unequal batch sizes this differs from the mean across examples for fixed-size trajectories.

**Required fix:** weight each batch MSE by its example count, then divide by the total. If variable-sized examples are supported, explicitly choose whether the desired statistic weights examples or scalar observations.

**Acceptance check:** the reported epoch MSE is unchanged by repartitioning the same predictions into different batches. This is a logging defect; the backward pass on batch MSE is a separate, valid training choice.

## B. Experiment and manuscript mismatches requiring a decision

### 11. The shallow-water driver does not implement the task stated in the paper — P0

**Locations:** [`sallow_water/stu_sw_mlp.py:197–208`](https://github.com/2noamk/SVDNO/blob/32211868a30c78401913158da27b837a4339105c/sallow_water/stu_sw_mlp.py#L197) and [`read_data.py::read_mult_data`](https://github.com/2noamk/SVDNO/blob/32211868a30c78401913158da27b837a4339105c/read_data.py#L563). **Classification: confirmed interface/manuscript mismatch; historical data contents still need inspection.**

**Problem:** the paper describes initial height and bathymetry as inputs and height plus two velocities as outputs. The driver requires four-axis arrays `(N,X,Y,C)` and treats the last axis as time channels. A multivariable trajectory retained by the loader has an additional axis and is rejected. The driver does not provide the described bathymetry/three-field interface.

**Required fix:** inspect the actual historical HDF5 fields. If the experiment was scalar height prediction, state that accurately in the paper and compare all methods on that task. If the intended experiment truly has bathymetry and velocities, explicitly implement and validate those inputs/outputs using the actual supplied fields, then rerun the affected comparison. A reshape cannot create missing physical variables.

**Acceptance check:** one inspected sample has a recorded field list, input shape, output shape, and channel ordering consistent across file, loader, model, loss, and manuscript.

### 12. Cahn–Hilliard's default reduction disagrees with the advertised resolution on the supplied file — P0

**Location:** [`cahn_hilliard/stu_ch_mlp.py:57–59`](https://github.com/2noamk/SVDNO/blob/32211868a30c78401913158da27b837a4339105c/cahn_hilliard/stu_ch_mlp.py#L57). **Classification: confirmed specification discrepancy; actual historical resolution unverified.**

**Problem:** the paper states 1024 spatial outputs. The driver defaults to reduction by four. Subsequent DELLA inspection found that the supplied `1D_Cahn-Hilliard_10e-6_0.01.hdf5` contains `(10000,101,1024)` solution arrays. The default therefore produces **256 spatial points on this file**. Actual historical file identity and command-line overrides still need to be recovered before assigning a resolution to every old result. See the retained [source headers](../research_audit/dataset_headers.json).

**Required fix:** record the raw spatial shape, actual command-line reduction, and resulting shape. Decide the intended existing task and align all methods and manuscript tables with it. Assert both input and target resolution.

**Acceptance check:** the saved experiment record demonstrates the advertised resolution from the actual source array and exact slicing operation. Do not change the reduction blindly before examining the file.

### 13. Final-epoch reporting is being confused with validation selection — P0

**Locations:** [`train_model.py:401`](https://github.com/2noamk/SVDNO/blob/32211868a30c78401913158da27b837a4339105c/train_model.py#L401), [`baselines/train_baseline.py:249–252`](https://github.com/2noamk/SVDNO/blob/32211868a30c78401913158da27b837a4339105c/baselines/train_baseline.py#L249), and [`files/create_excel.py:45–63`](https://github.com/2noamk/SVDNO/blob/32211868a30c78401913158da27b837a4339105c/files/create_excel.py#L45). **Classification: confirmed reporting/protocol mismatch.**

**Problem:** the manuscript describes validation-based selection. The trainers return the final epoch's held-out score, and the extraction script selects the largest epoch index. The partition is called “test” in code even though the manuscript's 90/10 protocol uses it for validation/model selection. These shared paths do not save the complete best model needed to verify selected-checkpoint results.

**Required fix:** define one selection rule per comparison. Save the complete model whenever validation improves, plus the last model. Return and export the selected epoch, best validation score, and final-epoch score as separate fields. Call the held-out partition validation when it participates in tuning or epoch selection. Only label another untouched partition an independent test set if one actually exists. Do not silently create a new split while claiming reproduction of the old table.

**Acceptance check:** use a fixture whose validation minimum precedes the last epoch. Reloading the saved best model reproduces the best score, and the export identifies the correct epoch. A final-only or incomplete log must not masquerade as a completed best-checkpoint experiment.

### 14. Batch size and objective scaling contradict the unified training claim — P0 for comparisons and timing

**Locations:** [`sallow_water/stu_sw_mlp.py:110–112`](https://github.com/2noamk/SVDNO/blob/32211868a30c78401913158da27b837a4339105c/sallow_water/stu_sw_mlp.py#L110), [`sallow_water/fno2d_sw.py:45`](https://github.com/2noamk/SVDNO/blob/32211868a30c78401913158da27b837a4339105c/sallow_water/fno2d_sw.py#L45), and `LpLoss(size_average=False)` in both shared trainers. **Classification: protocol mismatch, not inherently invalid hyperparameters.**

**Problem:** shallow-water SFO defaults to batch one and FNO to batch ten, despite the manuscript's identical-batch/update/runtime setup. The manuscript writes a mean relative-loss objective, whereas training sums the per-example ratios within a batch.

**Required fix:** recover the settings actually used for each table entry. Define and record a common comparison budget, batch size, optimizer, scheduler, epochs, and updates. Decide whether the objective is a sum or mean and describe it accurately. A sum is legitimate; switching to a mean is not an exact reproduction, particularly with weight decay and finite optimizer epsilon.

**Acceptance check:** compare machine-readable settings and update counts across methods. Recompute runtime under the agreed setup, on the same hardware with the same timing boundaries. Do not relabel old unequal-setup timings as an identical-setup comparison.

## C. Existing SFO implementation versus its stated mathematical description

### 15. The 2D filter builder constructs only tied-index products — P1, architecture decision

**Location:** [`stu2d_mlp.py::build_stu_basis_rfft_2d`, lines 30–38 and 71–78](https://github.com/2noamk/SVDNO/blob/32211868a30c78401913158da27b837a4339105c/stu2d_mlp.py#L30). The same pattern is visible in [`stu3d_mlp_vars.py:79`](https://github.com/2noamk/SVDNO/blob/32211868a30c78401913158da27b837a4339105c/stu3d_mlp_vars.py#L79).

**Problem:** the description says products indexed by `(i,j)`, but the loop constructs only `Vx[i] ⊗ Vy[i]`. Off-diagonal products are absent. This is a valid restricted architecture if intended, but it is not the full tensor-product dictionary described by the comments or covered by a theorem requiring that full space.

**Required fix:** settle the intended existing architecture. If tied products are intended, correct the description and restrict claims accordingly. If independent products are intended, explicitly define the selected index pairs/triples and total filter budget, implement them, and update parameter counts. Do not silently expand 20 total filters into 20² or 20³ filters while claiming the same model budget.

**Acceptance check:** inspect the actual index list. A claimed full product dictionary must contain off-diagonal modes such as `Vx[0] ⊗ Vy[1]`, have the declared dimension, and agree with the implemented coefficient tensor. Changing the dictionary requires retraining.

### 16. The Fourier operation is correlation, while the layer is described as convolution — P1, convention decision

**Locations:** [`stu1d_mlp.py:103`](https://github.com/2noamk/SVDNO/blob/32211868a30c78401913158da27b837a4339105c/stu1d_mlp.py#L103) and [`stu2d_mlp.py:147`](https://github.com/2noamk/SVDNO/blob/32211868a30c78401913158da27b837a4339105c/stu2d_mlp.py#L147).

**Problem:** multiplying by `Phi_f.conj()` applies circular correlation with the stored real filter. Convolution with that same stored filter uses `Phi_f`. They differ for asymmetric filters, including general grid Hilbert eigenvectors.

**Required fix:** define zero lag, displacement direction, and the intended operation explicitly. Either implement convolution or describe/prove the correlation convention actually used. Preserve the original convention for historical checkpoint evaluation; removing the conjugate can change model behavior.

**Acceptance check:** compare the linear filtering part and its gradients against an explicit spatial sum using an asymmetric filter and an impulse away from the origin. A symmetric-filter check alone cannot distinguish the conventions.

### 17. Resolution and boundary claims exceed what the original layer implements — P1, claim/implementation mismatch

**Locations:** the Hilbert basis builders and FFT forwards in `stu1d_mlp.py` and `stu2d_mlp.py`.

**Problem:** the basis is recomputed from a grid-sized Hilbert matrix. Same-numbered coefficients on another grid do not automatically refer to the same physical kernel. The FFTs also implement circular interactions, including when the PDE's physical boundary conditions are nonperiodic. Neither behavior is intrinsically a training bug, but both limit the mathematical interpretation.

**Required fix for the existing experiments:** specify the discrete filter normalization, physical/normalized coordinate convention, and circular boundary convention actually used. Evaluate each historical checkpoint with its original filters. Remove unsupported resolution-transfer or exact-boundary-enforcement claims. If those guarantees are required, define a consistent continuous-kernel/discretization or boundary construction and validate it as a separately documented architecture change.

**Acceptance check:** the manuscript and code give the same discrete operator formula. An edge impulse verifies the documented wraparound behavior. Any retained cross-resolution claim has a test of the same physical operator and coefficient meaning, not merely a forward pass that accepts a different array size. Raw Hilbert matrices are not being declared invalid solely because they are raw Hilbert matrices.

### 18. The 2D lift is 5×5 although the paper describes pointwise lifting — P1, architecture decision

**Location:** [`stu2d_mlp.py:414–421`](https://github.com/2noamk/SVDNO/blob/32211868a30c78401913158da27b837a4339105c/stu2d_mlp.py#L414).

**Problem:** the 5×5 spatial convolution changes receptive field and parameter count relative to a pointwise lift.

**Required fix:** either describe and count the actual 5×5 lift, or implement the intended 1×1 lift and retrain. Do not attribute a comparison's difference entirely to filters if its lifting operation also changed.

**Acceptance check:** the instantiated architecture, reported parameter count, and paper description agree. A change of lifting kernel is recorded as an architecture change.

## D. Numerical reliability and reproducibility problems

### 19. Forced precision conversion and insufficient basis-cache provenance — P1

**Locations:** [`stu1d_mlp.py:39–61,97–98`](https://github.com/2noamk/SVDNO/blob/32211868a30c78401913158da27b837a4339105c/stu1d_mlp.py#L39) and [`stu2d_mlp.py:49–88,137–138`](https://github.com/2noamk/SVDNO/blob/32211868a30c78401913158da27b837a4339105c/stu2d_mlp.py#L49).

**Problems:** inputs are forced to float32 and cached filter spectra to complex64. Calling `.double()` does not produce a consistent double-precision implementation and can create mixed-dtype failures. Cache identity lacks a construction-version fingerprint. Eigenvector sign and near-degenerate eigenspace conventions are not controlled. Concurrent first-time jobs can write the same cache path without atomic publication. The latter are reproducibility risks; no historical cache corruption has been demonstrated.

**Required fix:** define supported precision explicitly and preserve it throughout, or fail clearly for unsupported precision. Version and validate cache metadata, including grid, basis construction, ordering, normalization, and precision. Save the exact basis buffers with full model checkpoints. Use atomic cache writes and a lock or equivalent coordination. Record eigenvalues and inspect the retained subspace's numerical conditioning before interpreting individual high-index coefficients; a deterministic sign rule alone cannot stabilize a numerically unresolved eigenspace.

**Acceptance check:** supported precision modes work consistently; saved/reloaded predictions agree without relying on an unrelated cache. A stale-version cache is rejected. Concurrent construction cannot expose a partially written file. Verify retained basis orthogonality and eigensolver residuals at the actual configured ranks.

### 20. Run records, seeds, and exported tables are insufficient to establish reproducibility — P1

**Locations:** the experiment drivers, shared trainers, `files/create_excel.py`, and `results/results.ipynb`. One concrete example is [`ds/fno1d_ds.py:22`](https://github.com/2noamk/SVDNO/blob/32211868a30c78401913158da27b837a4339105c/ds/fno1d_ds.py#L22), with seed five hardcoded.

**Problem:** hardcoded or inconsistently exposed seeds, final-epoch log parsing, and incomplete model artifacts do not establish the paper's ten independent completed runs. Exact entry points/run lineage for every reported Transolver and MPNN result were not identified. This is missing evidence, not proof those experiments did not happen. The inspected notebook's Student-t formula itself is not the issue.

**Required fix:** expose seeds uniformly and record Python/NumPy/PyTorch/device RNG configuration. For every run, retain data identity, split IDs, preprocessing, variables, model settings, software/source versions, completion status, and full best/last checkpoints. Save optimizer/scheduler/RNG state if resume is supported. Export from structured per-run results; refuse duplicate seeds, incomplete runs, or mixed task settings. Recover the actual entry points and records for all methods retained in the paper.

**Acceptance check:** a table cell traces to ten distinct completed runs of the same declared experiment. For seed errors `e_i`, report the mean and Student-t half-width `t_(0.975,n-1) * s / sqrt(n)`, with sample standard deviation `s` using `n-1`. Apply percentage conversion, and any diffusion–sorption display scaling, exactly once. A restart from a saved checkpoint reproduces the expected continuation within the documented determinism guarantees.

### 21. Hardcoded paths and whole-corpus loading make the original entry points fragile — P1

**Locations:** `/u/noamkoren/SVDNO/...` imports/data/output paths across drivers and utilities; [`read_data.py:398`](https://github.com/2noamk/SVDNO/blob/32211868a30c78401913158da27b837a4339105c/read_data.py#L398) loads a complete tensor; [`read_mult_data`, lines 636–665](https://github.com/2noamk/SVDNO/blob/32211868a30c78401913158da27b837a4339105c/read_data.py#L636) collects the whole corpus before stacking.

**Problem:** copied absolute paths can import the wrong checkout or fail on another machine. Full-corpus loading creates avoidable memory pressure. Loaders do not comprehensively validate every trajectory's coordinate/time schema against the first one. These are portability, scalability, and input-validation gaps; they do not alone prove wrong numerical results on a valid, sufficiently small source file.

**Required fix:** use package/repository-relative imports and explicit data/output/cache arguments. Provide one documented authoritative entry point per existing experiment. Load trajectories or selected slices lazily with safe worker-local HDF5 access. Validate shapes, field names, coordinates, and selected times, and fail if a trajectory does not fit the declared task. Keep the original preprocessing identical while making loading lazy.

**Acceptance check:** the documented entry point runs from a second checkout without editing source paths; it reports the module/data paths actually used. The lazy loader agrees with the original slicing on a small valid fixture and does not allocate memory proportional to the entire corpus. Each malformed-schema fixture fails before entering optimization.

### 22. Diffusion–sorption's stated physical horizon disagrees with the existing data — P0 for physics-based claims

**Evidence:** the original manuscript's diffusion–sorption description specifies time interval `(0,1]` and diffusion coefficient `D=5e-4`. The existing DELLA `1D_diff-sorp_NA_NA.h5` has 101 stored frames with physical times **0 through 500**. Its complete-file MD5 matches the official PDEBench record (`9d466d1213065619d087319e16d9a938`). See [inspected headers](../research_audit/dataset_headers.json) and the [manuscript source](../../paper_source/SFO.tex). **Classification: confirmed paper/data specification discrepancy for the supplied file; historical run lineage still requires confirmation.**

**Required fix:** state the actual physical horizon, or explicitly introduce a normalized time variable and transform the PDE consistently. If `tau=t/500`, then `u_tau=(500 D/R(u)) u_xx`; relabelling the time interval while leaving this coefficient unchanged describes a different equation. Derivative spacings and PINO residual coefficients must follow the chosen units. Record source times and the exact selected frame indices for every method. The separate extra-coordinate entry in the 1D reaction–diffusion source must also be handled explicitly when validating metadata, rather than confused with an extra solution frame.

**Acceptance check:** the declared time interval, stored coordinates, selected targets and any PDE residual all describe the same evolution. This reporting repair alone does not require retraining a supervised model whose input/target frame tensors are unchanged. An incorrect time-conditioned input or physics residual does require correction and rerunning the affected training.

## E. Required closeout before accepting corrected results

For each affected existing experiment, complete the following repair record:

| Field | Required evidence |
|---|---|
| Task identity | Source file/hash, raw shapes, variables, physical coordinates/times, exact spatial/time selection, input/target shapes, whether the input frame appears in the target |
| Partition identity | Explicit training/validation/test membership and its role in tuning or selection |
| Model identity | Source commit, entry point, architecture settings, actual filter/boundary convention, exact saved basis, parameter-count convention |
| Training identity | Seed, loss definition/reduction, optimizer, schedule, batch size, epochs, update count, selected epoch |
| Evaluation identity | Every held-out example evaluated once, metric definitions and units, best versus last checkpoint, completion status |
| Repair evidence | Applicable issue IDs, regression checks, comparison of old/corrected behavior, and the reason for reevaluation or retraining |

**Reevaluate when the model was trained correctly and the defect is confined to evaluation or reporting**, such as dropped examples, the batch-three return bug, maximum-error aggregation, or boundary-strip width. This requires a complete checkpoint or saved predictions adequate for the corrected metric.

**Retrain when the training task, input representation, architecture, or optimized objective changes**, including unmatched temporal targets, inconsistent training/evaluation coordinates, missing physical variables, incorrect PINO residuals, or a changed filter/lifting construction. Missing best checkpoints can also require rerunning if best-model evaluation is the agreed protocol.

**Retain an old result when its recorded source version and run settings demonstrate that the relevant defect did not affect it.** Do not invalidate every result automatically, but do not assume comparability from a matching dataset name. Resolve items 01, 02, 07, and 11–14 first, because they determine what the remaining fixes and reruns must reproduce.
