# Experimental protocol and statistical analysis plan

This protocol is fixed before the first experiment run and replaces the earlier "Manual Research Plan". Every run uses the project's existing code; all measurements are read from its output and all statistics are done in JASP.

## 1. Study design

**Design:** a one-factor-at-a-time comparison of five conditions against one baseline, with three independent training runs per condition (6 × 3 = 18 runs). The unit of analysis is the training run.

| Condition | Factor changed | Level | `train.py` command |
| --- | --- | --- | --- |
| E0 baseline | — | lr 1e-5, scale 0.5, transposed conv., FP32 | `-e 5 -b 2 -l 1e-5 -s 0.5 -v 10` |
| E1 | Learning rate | 1e-2 (code default) | `-e 5 -b 2 -l 1e-2 -s 0.5 -v 10` |
| E2 | Learning rate | 1e-4 (exploratory) | `-e 5 -b 2 -l 1e-4 -s 0.5 -v 10` |
| E3 | Input scale | 1.0 (full resolution) | `-e 5 -b 2 -l 1e-5 -s 1.0 -v 10` |
| E4 | Numeric precision | mixed (AMP) | `-e 5 -b 2 -l 1e-5 -s 0.5 -v 10 --amp` |
| E5 | Upsampling | bilinear (17.3 M params) | `-e 5 -b 2 -l 1e-5 -s 0.5 -v 10 --bilinear` |

**Controlled variables:** the 2,000-patch experiment subset and its 200 validation patches (fixed by `random_split` with seed 0, Datasheet §5); 5 epochs; batch size 2; RMSprop (momentum 0.999, weight decay 1e-8); cross-entropy + Dice loss; ReduceLROnPlateau scheduler; gradient clipping 1.0; 2 output classes; Colab T4 GPU; the code version at the commit that contains the two accepted fixes.

**Uncontrolled but recorded:** GPU non-determinism, Colab session load.

**Why 5 epochs on 2,000 patches:** the study compares settings, not final accuracy. A short, identical budget for every condition makes 18 runs affordable on Colab; the final model (§6) is trained longer on 18,000 patches.

## 2. Formal hypotheses

Let μₖ be the expected best validation Dice of condition Eₖ and Tₖ its expected time per epoch. Tolerances (non-inferiority margins Δ) were set from practical relevance: a loss of 0.01 Dice is about one tenth of the gap between the earlier 0.94 and the 0.80 acceptance level; 0.02 is allowed for H3 because halving resolution is expected to save far more compute than AMP or a lighter decoder.

| ID | Type | Null hypothesis H₀ | Alternative H₁ | Test (α = 0.05) | Supported when |
| --- | --- | --- | --- | --- | --- |
| H1 | Superiority vs. a threshold | μ₀ ≤ 0.80 | μ₀ > 0.80 | One-sample t-test, one-sided | p < α (Holm-adjusted) |
| H2 | Superiority | μ₀ ≤ μ₁ | μ₀ > μ₁ | Welch t-test, one-sided | p < α (Holm-adjusted) |
| H3 | Non-inferiority + efficiency | μ₃ − μ₀ ≥ 0.02 | μ₃ − μ₀ < 0.02 | Non-inferiority (one-sided TOST) Welch test, Δ = 0.02 | p < α **and** T₃ / T₀ ≥ 2 |
| H4 | Non-inferiority + efficiency | μ₀ − μ₄ ≥ 0.01 | μ₀ − μ₄ < 0.01 | Non-inferiority Welch test, Δ = 0.01 | p < α **and** T₄ / T₀ ≤ 0.75 |
| H5 | Non-inferiority | μ₀ − μ₅ ≥ 0.01 | μ₀ − μ₅ < 0.01 | Non-inferiority Welch test, Δ = 0.01 | p < α |

E2 (lr 1e-4) is **exploratory**: it is reported with its estimate and confidence interval to show the shape of the learning-rate response, but no confirmatory test is attached to it.

**Multiplicity:** the five confirmatory p-values are adjusted with the Holm–Bonferroni procedure.

**Three possible verdicts:** *Supported* (criterion met); *Not supported* (the opposite effect is clearly present, e.g. the confidence interval lies entirely beyond the margin);

**Pre-specified extension:** if H3, H4 or H5 is neither supported nor Not supported after three repeats, two more repeats of the two conditions involved are run (n = 5 each) and the test is repeated once. No further extensions are allowed.

## 3. Procedure

**Run order is randomised within blocks.** Each block contains one run of every condition, so a full block gives one complete comparison even if the GPU quota runs out. The order inside each block was drawn at random once and is now fixed, so that drift in Colab load or GPU state is not confounded with any condition.

| Block | Run order |
| --- | --- |
| 1 (repeat r1 baseline) | E3 → E0 → E5 → E1 → E4 → E2 |
| 2 (repeat r2 with kernel increase) | E4 → E2 → E0 → E5 → E3 → E1 |
| 3 (repeat r3 with kernel increase and mixed precision) | E1 → E5 → E3 → E2 → E0 → E4 |

**Per-session setup:** select a T4 GPU runtime and confirm `CUDA available: True` (notebook §0); mount Drive and copy the project (§1); place the 2,000-patch subset in `data/imgs` and `data/masks` and confirm both counts read 2000; disable W&B.

**Per run:**

1. Run `!nvidia-smi` and note the GPU name.
2. Start the condition's command (§1 table) in the training cell.
3. When it ends, save the complete cell output as `logs/<condition>_r<k>.txt` on Drive. This raw log is the primary record; every number in the results log must be traceable to it.
4. Rename `biopsy_checkpoints/` on Drive to `ckpt_<condition>_r<k>/` so the next run cannot overwrite it; keep only the checkpoint of the best epoch.
5. Fill the run's row in the results log (§5) from the raw log.

**Deviations** (crash, disconnect, out-of-memory, a different GPU) are written in the Notes column. A run interrupted before its last epoch is discarded and repeated from the start; the discarded log is kept.

## 4. Operational definitions

| Measure | Definition | Where it comes from | Unit |
| --- | --- | --- | --- |
| Best validation Dice (primary outcome) | Highest of the `Validation Dice score:` values printed during the run (about 5 per epoch, 25 per run) | Raw log | 0–1 |
| Epoch of best | Epoch in which that value was printed | Raw log | 1–5 |
| Final validation Dice | Last `Validation Dice score:` value of the run; a large gap to the best value indicates unstable training | Raw log | 0–1 |
| Time per epoch (cost outcome) | Mean of the elapsed times shown by the progress bar for epochs 2–5; epoch 1 is excluded because it includes start-up and caching | Raw log, progress bar `[mm:ss<…]` | seconds |
| Parameters | Trainable parameters of the model, counted from the layer definitions in `unet/unet_model.py` | Fixed: 31.0 M (E0–E4), 17.3 M (E5) | millions |
| Test Dice (final model only) | Dice of the final checkpoint on all 2,000 test-block patches, background excluded, averaged per image (batch size 1) | Notebook §3 output | 0–1 |

The validation Dice printed by `train.py` is the nucleus-class Dice with background excluded, averaged over validation batches of 2 images. This averaging rule is reported with every result, as recommended by Metrics Reloaded (Literature review \[19\]).

## 5. Statistical analysis plan

All inference is done in JASP on run-level data. Estimates are reported as mean, standard deviation and 95% confidence interval; tests are reported with the test statistic, degrees of freedom, Holm-adjusted p-value and effect size.

**Step 1 — Build the data file.** Keep the results log below in Google Sheets, export it as CSV, and open the CSV in JASP. One row per run; columns `run, block, condition, best_dice, final_dice, epoch_time_s, gpu`.

**Step 2 — Describe.** *Descriptives* with `best_dice` and `epoch_time_s` as variables, split by `condition`: N, mean, SD, 95% CI of the mean. Add the interval plot (or raincloud plot) to show every run, not only the mean.

**Step 3 — Test the hypotheses.** Use JASP's filter to keep only the conditions involved in each test.

| ID | JASP analysis | Settings |
| --- | --- | --- |
| H1 | *T-Tests → One Sample T-Test* on `best_dice`, condition E0 | Test value 0.80; alternative "> test value"; effect size Cohen's d; 95% CI |
| H2 | *T-Tests → Independent Samples T-Test*, E0 vs E1 | Welch; one-sided alternative E0 > E1; effect size; 95% CI of the difference |
| H3 | *Equivalence T-Tests → Independent Samples*, E3 vs E0 | Raw bound Δ = 0.02; read the one-sided test for the bound μ₃ − μ₀ < 0.02 |
| H4 | Same, E0 vs E4 | Raw bound Δ = 0.01 for μ₀ − μ₄ |
| H5 | Same, E0 vs E5 | Raw bound Δ = 0.01 for μ₀ − μ₅ |

A cross-check that needs no extra module: run the Welch test with a **90%** confidence interval for the mean difference. Non-inferiority at one-sided α = 0.05 holds exactly when the upper limit of that interval is below Δ.

**Step 4 — Cost criteria.** For H3 and H4, compute the ratio of mean epoch times (E3/E0 and E4/E0) and report a Welch test on `epoch_time_s` alongside it. Times are compared only between runs on the same GPU type.

**Step 5 — Holm–Bonferroni adjustment.** Sort the five confirmatory p-values from smallest to largest; compare the i-th smallest with 0.05 / (6 − i). Stop at the first that fails; it and all larger p-values are not significant.

**Assumptions and their limits.** With three runs per condition, normality cannot be checked meaningfully; Welch's test is used because it does not assume equal variances. A rank test is not an alternative here: with 3 vs 3 runs the smallest attainable one-sided p-value of a Mann–Whitney test is exactly 0.05, so it can never reject at α = 0.05.

**Results log** (fill from the raw logs, in run order)

| Run | Block | Condition | Date | GPU | Best val Dice | Epoch of best | Final val Dice | Time per epoch (s) | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1 | E3 |  |  |  |  |  |  |  |
| 2 | 1 | E0 |  |  |  |  |  |  |  |
| 3 | 1 | E5 |  |  |  |  |  |  |  |
| 4 | 1 | E1 |  |  |  |  |  |  |  |
| 5 | 1 | E4 |  |  |  |  |  |  |  |
| 6 | 1 | E2 |  |  |  |  |  |  |  |
| 7 | 2 | E4 |  |  |  |  |  |  |  |
| 8 | 2 | E2 |  |  |  |  |  |  |  |
| 9 | 2 | E0 |  |  |  |  |  |  |  |
| 10 | 2 | E5 |  |  |  |  |  |  |  |
| 11 | 2 | E3 |  |  |  |  |  |  |  |
| 12 | 2 | E1 |  |  |  |  |  |  |  |
| 13 | 3 | E1 |  |  |  |  |  |  |  |
| 14 | 3 | E5 |  |  |  |  |  |  |  |
| 15 | 3 | E3 |  |  |  |  |  |  |  |
| 16 | 3 | E2 |  |  |  |  |  |  |  |
| 17 | 3 | E0 |  |  |  |  |  |  |  |
| 18 | 3 | E4 |  |  |  |  |  |  |  |

**Summary by condition** (from JASP Descriptives)

| Condition | n | Mean best Dice | SD | 95% CI | Mean time per epoch (s) | Time ratio vs E0 |
| --- | --- | --- | --- | --- | --- | --- |
| E0 baseline |  |  |  |  |  | 1.00 |
| E1 lr 1e-2 |  |  |  |  |  |  |
| E2 lr 1e-4 |  |  |  |  |  |  |
| E3 scale 1.0 |  |  |  |  |  |  |
| E4 AMP |  |  |  |  |  |  |
| E5 bilinear |  |  |  |  |  |  |

**Hypothesis results**

| ID | Estimate (difference or mean) | CI | Test statistic (df) | p (raw) | p (Holm) | Effect size | Cost criterion met? | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| H1 |  | 95% |  |  |  |  | — |  |
| H2 |  | 95% |  |  |  |  | — |  |
| H3 |  | 90% |  |  |  |  |  |  |
| H4 |  | 90% |  |  |  |  |  |  |
| H5 |  | 90% |  |  |  |  | — |  |

**Figures for the report:** (1) every run's best Dice per condition with mean and 95% CI and a reference line at 0.80; (2) mean epoch time vs. mean Dice per condition, showing the accuracy–cost trade-off; (3) image / ground truth / prediction panels from notebook §4 for three test patches.

## 6. Final model and held-out test

**Choosing the configuration.** Start from E0. Adopt a change only if its hypothesis is *Supported*: lr 1e-2 is never adopted unless H2 is reversed; AMP is adopted if H4 is supported; bilinear upsampling if H5 is supported. Scale stays at 0.5 if H3 is supported, otherwise 1.0 if memory allows.
**Training.** The 18,000-patch final training set (Datasheet §5), the chosen configuration, 10 epochs (fewer if the time estimate exceeds the Colab budget; the estimate is E0's time per epoch × 9 × 10, since the set is nine times larger). If Colab disconnects, training resumes from the last saved epoch with the existing `--load` option, and the restart is noted because the learning-rate scheduler starts fresh. The checkpoint with the highest validation Dice is copied to `final/best.pth`.

**Test evaluation — once.** In notebook §3, set `CKPT` to `final/best.pth`, point the dataset at the test-block folders, set the evaluation fraction to 1.0 so all 2,000 test patches are scored, and set `bilinear=` to match the final configuration. The printed Dice is the test Dice. It is reported once; no setting is changed afterwards on the basis of it.

**Reporting.** Test Dice next to the mean validation Dice of the same configuration (the gap shows the optimistic bias of validation-based selection), the 0.80 acceptance level, and the earlier 0.94 single-run figure, with the caveat that the latter used a different split and budget. Three test patches are shown as image / ground truth / prediction panels, chosen before looking at the predictions (the first three test files by name).

## 7. Threats to validity

| Type | Threat | How it is addressed |
| --- | --- | --- |
| Internal | Validation images also drive the LR scheduler and select the best epoch, inflating validation Dice | Identical for all conditions, so comparisons stay fair; final claim made on the test block only |
| Internal | GPU non-determinism | Measured, not removed: three repeats per condition, randomised block order |
| Internal | Session effects (Colab load, different GPU) on timing | GPU recorded per run; times compared within GPU type; randomised order spreads session drift across conditions |
| Construct | Dice measures pixel overlap, not whether touching nuclei are separated | Stated limitation; claims restricted to semantic segmentation; AJI/PQ named as future metrics |
| Construct | E3's Dice is computed on full-resolution masks, E0's on half-resolution masks | H3 is interpreted as "accuracy of each pipeline at its own resolution"; stated in the report |
| Construct | E5 changes both the upsampling operator and the model size | H5 is interpreted as "lighter bilinear decoder" rather than an isolated operator effect |
| External | One dataset, organ and staining source unknown, possibly synthetic | Datasheet documents what is known; no claim about real slides from other labs; external test proposed as next step |
| External | Short 5-epoch budget on a 2,000-patch subset | Results describe relative effects under a fixed budget; the final model is trained longer |
| Statistical conclusion | Three runs per condition give low power, especially for non-inferiority margins of 0.01 | Pre-specified extension to five runs; "inconclusive" verdict instead of "no difference"; confidence intervals always reported |
| Statistical conclusion | Five confirmatory tests inflate false positives | Holm–Bonferroni adjustment; E2 kept exploratory |
