# Completed seed-0 benchmark — September 07, 2026, 12:52 EDT

All 32 experiments completed successfully at 500 epochs. Every final result has been verified against the frozen source, effective configuration and seed 0. The queue is empty, there are no active failure records, and all work in this sweep is finished. The final Darcy MNO job, 13567938, completed at 12:50:11 EDT in 1:16:40, within its 1:53:00 walltime.

## Completion

| Dataset | SFO | FNO | SVD-NO | MNO |
|---|---:|---:|---:|---:|
| Allen–Cahn | 500 ✓ | 500 ✓ | 500 ✓ | 500 ✓ |
| 1D diffusion–reaction | 500 ✓ | 500 ✓ | 500 ✓ | 500 ✓ |
| Diffusion–sorption | 500 ✓ | 500 ✓ | 500 ✓ | 500 ✓ |
| Cahn–Hilliard | 500 ✓ | 500 ✓ | 500 ✓ | 500 ✓ |
| Shallow water | 500 ✓ | 500 ✓ | 500 ✓ | 500 ✓ |
| Darcy | 500 ✓ | 500 ✓ | 500 ✓ | 500 ✓ |
| Compressible flow | 500 ✓ | 500 ✓ | 500 ✓ | 500 ✓ |
| 2D reaction–diffusion | 500 ✓ | 500 ✓ | 500 ✓ | 500 ✓ |

## Independent-test relative-L2 errors (%)

Physical-unit mean per-example relative-L2 percentages, evaluated at the checkpoint selected using validation data. Lower is better. Bold marks the lowest error within each dataset.

| Dataset | SFO | FNO | SVD-NO | MNO |
|---|---:|---:|---:|---:|
| Darcy | **1.9202** | 2.3586 | 2.6578 | 2.2577 |
| Compressible flow | 19.7955 | 14.5196 | **13.2383** | 13.8943 |
| 2D reaction–diffusion | **1.7487** | 4.7252 | 19.4727 | 3.7461 |

## Validation-only relative-L2 errors (%)

The five original-paper protocols use a 90/10 train/validation split, with no independent test set. These values were used for checkpoint selection and must not be presented as independent test errors.

| Dataset | SFO | FNO | SVD-NO | MNO |
|---|---:|---:|---:|---:|
| Allen–Cahn | 0.0672 | **0.0620** | 0.0636 | 0.1906 |
| 1D diffusion–reaction | **0.2515** | 0.3813 | 0.3508 | 0.4534 |
| Diffusion–sorption | 0.1087 | 0.1083 | **0.1060** | 0.1121 |
| Cahn–Hilliard | **0.1002** | 0.1076 | 9.8249 | 0.3796 |
| Shallow water | 0.3517 | 0.3261 | 0.3495 | **0.2695** |

## What this screen establishes

SFO has the lowest independent-test error on Darcy and corrected 2D reaction–diffusion, and the highest on compressible flow. In the validation-only comparisons, SFO is lowest on 1D diffusion–reaction and Cahn–Hilliard; FNO is lowest on Allen–Cahn, SVD-NO on diffusion–sorption, and MNO on shallow water. There is no uniform winner. The results support further investigation of SFO, especially on Darcy and RD2D, without supporting a broad superiority claim.

This is a single-seed screen using source-paper hyperparameters where recoverable and documented fallbacks otherwise. It is not tightly parameter matched and has no across-seed uncertainty estimate. The original five tasks have validation-only scores. These limits remain relevant before using the table as a final paper comparison. The large SVD-NO errors on Cahn–Hilliard and RD2D are completed measured results under the current documented settings, not evidence by themselves of a coding failure.

Darcy MNO selected epoch 202 and achieved independent-test relative-L2 error 2.2576582%; training nevertheless completed all 500 epochs. Selecting an earlier best validation checkpoint is the common evaluation protocol for all models.

## Selected checkpoints and model sizes

The size below is the number of trainable real scalar degrees of freedom; a complex parameter contributes two. This makes the remaining parameter differences explicit.

| Dataset | Model | Selected epoch | Trainable real scalars |
|---|---|---:|---:|
| Allen–Cahn | SFO | 475 | 335,845 |
| Allen–Cahn | FNO | 452 | 562,469 |
| Allen–Cahn | SVD-NO | 481 | 269,737 |
| Allen–Cahn | MNO | 499 | 305,877 |
| 1D diffusion–reaction | SFO | 476 | 401,381 |
| 1D diffusion–reaction | FNO | 403 | 562,469 |
| 1D diffusion–reaction | SVD-NO | 498 | 3,003,542 |
| 1D diffusion–reaction | MNO | 472 | 305,877 |
| Diffusion–sorption | SFO | 403 | 102,437 |
| Diffusion–sorption | FNO | 475 | 562,469 |
| Diffusion–sorption | SVD-NO | 492 | 222,697 |
| Diffusion–sorption | MNO | 499 | 305,877 |
| Cahn–Hilliard | SFO | 475 | 401,381 |
| Cahn–Hilliard | FNO | 488 | 562,469 |
| Cahn–Hilliard | SVD-NO | 499 | 48,959 |
| Cahn–Hilliard | MNO | 493 | 305,877 |
| Shallow water | SFO | 500 | 401,445 |
| Shallow water | FNO | 493 | 939,077 |
| Shallow water | SVD-NO | 489 | 1,973,289 |
| Shallow water | MNO | 459 | 697,525 |
| Darcy | SFO | 464 | 394,945 |
| Darcy | FNO | 427 | 926,177 |
| Darcy | SVD-NO | 479 | 464,457 |
| Darcy | MNO | 202 | 691,025 |
| Compressible flow | SFO | 495 | 400,272 |
| Compressible flow | FNO | 301 | 936,428 |
| Compressible flow | SVD-NO | 243 | 480,276 |
| Compressible flow | MNO | 305 | 696,448 |
| 2D reaction–diffusion | SFO | 469 | 407,926 |
| 2D reaction–diffusion | FNO | 489 | 949,906 |
| 2D reaction–diffusion | SVD-NO | 492 | 524,666 |
| 2D reaction–diffusion | MNO | 417 | 704,614 |

## Verification and archived output

All 32 final results match the frozen training source, effective configurations, seed 0, and 500 epochs. Each main validation/test relative-L2 score is finite. Final result data and completion accounting are in `research_audit/four_model_cluster_20260906/final_results_20260907.json` and `final_status_20260907.json`. No sweep allocation timed out, and no experiment has an active failure record.
