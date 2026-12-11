# Experimental protocol and statistical analysis plan

This protocol is fixed before the first experiment run and replaces the earlier "Manual Research Plan". Every run uses the project's code; all measurements are read from its output and all statistics are done in JASP. The experiment is excuted with fixed random seed 13 so that every experiment from E0-E5 are reproducable. Batch size 8 is choosen reduce the cost time for training while calculating the loss.

## 1. Study design

**Design:** a one-factor-at-a-time comparison of five conditions against one baseline. The unit of analysis is the training run.

| Condition | Factor changed | Level | `train.py` command |
| --- | --- | --- | --- |
| E0 baseline | — | lr 1e-5, scale 0.5, transposed conv., FP32 | `-e 5 -b 8 -l 1e-5 -s 0.5 -v 10` |
| E1 | Learning rate | 1e-2 (extreme) | `-e 5 -b 8 -l 1e-2 -s 0.5 -v 10` |
| E2 | Learning rate | 1e-4 (exploratory) | `-e 5 -b 8 -l 1e-4 -s 0.5 -v 10` |
| E3 | Input scale | 1.0 (full resolution) | `-e 5 -b 8 -l 1e-5 -s 1.0 -v 10` |
| E4 | Numeric precision | mixed (AMP) | `-e 5 -b 8 -l 1e-5 -s 0.5 -v 10 --amp` |
| E5 | Upsampling | bilinear (17.3 M params) | `-e 5 -b 8 -l 1e-5 -s 0.5 -v 10 --bilinear` |

**Controlled variables:** the 20,000-patch experiment subset and its 200 validation patches (fixed by `random_split` with seed 0, Datasheet Section 5); 5 epochs; batch size 8; RMSprop (momentum 0.999, weight decay 1e-8); cross-entropy + Dice loss; ReduceLROnPlateau scheduler; gradient clipping 1.0; 2 output classes; Colab T4 GPU; the code version at the commit that contains the two accepted fixes.

**Uncontrolled but recorded:** GPU non-determinism, Colab session load.


## 2. Formal hypotheses

Let μₖ be the expected best validation Dice of condition Eₖ and Tₖ its expected time per epoch. The tolerances (non-inferiority margins Δ) were set from practical relevance:
- **Δ = 0.01** is about one twelfth of the gap between the earlier 0.92 and the 0.80 acceptance level.
- **Δ = 0.02 for H3**, because halving the resolution is expected to save far more compute than AMP or a lighter decoder.

| ID | Type | Null hypothesis H₀ | Alternative H₁ | Registered test (α = 0.05) | Supported when |
| --- | --- | --- | --- | --- | --- |
| H1 | Superiority vs. a threshold | μ₀ ≤ 0.80 | μ₀ > 0.80 | One-sample t-test, one-sided | p < α (Holm-adjusted) |
| H2 | Superiority | μ₀ ≤ μ₁ | μ₀ > μ₁ | Welch t-test, one-sided | p < α (Holm-adjusted) |
| H3 | Non-inferiority + efficiency | μ₃ − μ₀ ≥ 0.02 | μ₃ − μ₀ < 0.02 | Non-inferiority (one-sided TOST) Welch test, Δ = 0.02 | p < α **and** T₃ / T₀ ≥ 2 |
| H4 | Non-inferiority + efficiency | μ₀ − μ₄ ≥ 0.01 | μ₀ − μ₄ < 0.01 | Non-inferiority Welch test, Δ = 0.01 | p < α **and** T₄ / T₀ ≤ 0.75 |
| H5 | Non-inferiority | μ₀ − μ₅ ≥ 0.01 | μ₀ − μ₅ < 0.01 | Non-inferiority Welch test, Δ = 0.01 | p < α |

E2 (lr 1e-4) is **exploratory**: it is reported with its estimate and confidence interval to show the shape of the learning-rate response, but no confirmatory test is attached to it.

**Multiplicity:** the five confirmatory p-values are adjusted with the Holm–Bonferroni procedure.

**Two possible verdicts:** *Supported* (criterion met); *Not supported* (the opposite effect is clearly present, e.g. the confidence interval lies entirely beyond the margin);

**Pre-specified extension:** if H3, H4 or H5 is neither supported nor Not supported after the 6 condition run, two more repeats of the two conditions involved are run (with different seed other than 13, which is used for the experiment round 1) and the test is repeated once. No further extensions are allowed.

## 3. Procedure

**Run order is randomised within blocks.** block contains one run of every condition, so a full block gives one complete comparison even if the GPU quota runs out. The order inside each block was drawn at random once and is now fixed, so that drift in Colab load or GPU state is not confounded with any condition.

| Block | Run order |
| --- | --- |
| 1 (r1 baseline) | E3 → E0 → E5 → E1 → E4 → E2 |

**Per-session setup:**
1. Select a T4 GPU runtime and confirm `CUDA available: True` (notebook Section 0).
2. Mount Drive and copy the project (Section 1).
3. Place the patches in `data/imgs` and `data/masks` and confirm the counts:
   - **Block 1:** all 20,000 patches. The log reads `Creating dataset with 20000 examples`, `Training size: 18000`, `Validation size: 2000`.
   - **Final run:** see Section 6. The 2,000 test-block patches are moved out first, so both folders read 18000.
4. Disable W&B.

**Per run:**

1. Run `!nvidia-smi` and note the GPU name.
2. Start the condition's command (Section 1 table) in the training cell.
3. When it ends, save the complete cell output as `logs/E[0-9]_r1.txt` on Drive. This raw log is the primary record; every number in the results log must be traceable to it.
4. Rename `biopsy_checkpoints/` on Drive to `checkpoint_epoch[1-5].pth/` so the next run cannot overwrite it; keep only the checkpoint of the best epoch.
5. Fill the run's row in the results log (Section 5) from the raw log.

**Deviations** (crash, disconnect, out-of-memory, a different GPU) are written in the Notes column. A run interrupted before its last epoch is discarded and repeated from the start; the discarded log is kept.

## 4. Operational definitions

| Measure | Definition | Where it comes from | Unit |
| --- | --- | --- | --- |
| Best validation Dice (primary outcome) | Highest of the `Validation Dice score:` values printed during the run (about 5 per epoch, 25 per run) | Raw log | 0–1 |
| Epoch of best | Epoch in which that value was printed | Raw log | 1–5 |
| Final validation Dice | Last `Validation Dice score:` value of the run; a large gap to the best value indicates unstable training | Raw log | 0–1 |
| Time per epoch (cost outcome) | Mean of the elapsed times shown by the progress bar for epochs 2–5; epoch 1 is excluded because it includes start-up and caching | Raw log, progress bar `[mm:ss<…]` | seconds |
| Parameters | Trainable parameters of the model, counted from the layer definitions in `unet/unet_model.py` | Fixed: 31.0 M (E0–E4), 17.3 M (E5) | millions |
| Test Dice (final model only) | Dice of the final checkpoint on all 18,000 test-block patches, background excluded, averaged per image (batch size 1) | Notebook Section 3 output | 0–1 |

The validation Dice printed by `train.py` is the nucleus-class Dice with background excluded, averaged over validation batches of 8 images. This averaging rule is reported with every result, as recommended by Metrics Reloaded (Literature review \[19\]).


## 5. Statistical analysis

### 5.1 Registered plan 

The registered plan did all inference in JASP on run-level data. Estimates were to be reported as mean, standard deviation and 95% confidence interval, and tests with the test statistic, degrees of freedom, Holm-adjusted p-value and effect size.
1. **Build the data file:** one row per run, with columns `run, block, condition, best_dice, final_dice, epoch_time_s, gpu`.
2. **Describe:** Descriptives split by condition, giving N, mean, SD and 95% CI of the mean, with an interval or raincloud plot.
3. **Test the hypotheses:**
   - H1: one-sample t-test against 0.80.
   - H2: one-sided Welch t-test.
   - H3–H5: one-sided non-inferiority Welch tests with raw bounds Δ. The cross-check was a 90% confidence interval of the mean difference.
4. **Cost criteria:** ratios of mean epoch times with a Welch test on `epoch_time_s`, comparing only runs on the same GPU type.
5. **Holm–Bonferroni adjustment** of the five confirmatory p-values.

With three runs per condition, Welch's test was chosen because it does not assume equal variances. A rank test was ruled out: with 3 vs 3 runs, the smallest one-sided p-value a Mann–Whitney test can reach is exactly 0.05.

### 5.2 Analysis as carried out 

*( Section 5.6 adds the registered tests with the image as the unit of analysis. Once its results exist, they replace the single-run verdicts of this section.)*

**Why the plan changed.** With one run per condition, the standard deviation, confidence interval, t and p cannot be computed: all of them divide by n − 1 = 0. Because seed 13 makes the pipeline deterministic, each measured value is exact for this seed. What this study cannot measure is how much the results would vary under other seeds.

**Step 1: Data file.** The results log (Section 5.3), exported as `results_log_block1.csv`.

**Step 2: Describe.** For each condition, report:
- the best, epoch of best, final and checkpoint Dice
- the within-run fluctuation
- the time per epoch
- the learning curve over the 25 validation rounds
- the learning-rate reductions made by the scheduler, reconstructed from the logged Dice values with the scheduler's settings in `train.py`

**Step 3: Criteria on the point estimates.** The thresholds are the registered ones:

| ID | Accuracy criterion | Cost criterion |
| --- | --- | --- |
| H1 | μ̂₀ > 0.80 | — |
| H2 | μ̂₀ − μ̂₁ > 0 | — |
| H3 | μ̂₃ − μ̂₀ < 0.02 | T₃ / T₀ ≥ 2 |
| H4 | μ̂₀ − μ̂₄ < 0.01 | T₄ / T₀ ≤ 0.75 |
| H5 | μ̂₀ − μ̂₅ < 0.01 | — |

Every run used a T4, so the cost criteria can be evaluated as registered.

**Step 4: Verdicts.** Every verdict carries the label "(single run)". No p-values, effect sizes or Holm adjustment are reported.
- *Supported (single run):* every criterion of the hypothesis is met.
- *Not supported (single run):* at least one criterion is not met.
- *Not evaluable (single run):* a required criterion cannot be measured, and no other criterion fails.

**Step 5: Sensitivity (tipping-point SD).** Suppose three runs per condition had produced exactly these means. The tipping-point SD is the largest common run-to-run standard deviation at which the registered test would still pass:
- **H1:** σ* = (μ̂₀ − 0.80) · √3 / t₀.₉₅;₂
- **H2–H5:** σ* = m / (t₀.₉₅;₄ · √(2/3)), where m is the distance from the estimate to its threshold, measured in the direction the hypothesis requires

The table reports σ* at one-sided α = 0.05 and at α = 0.01, the strictest Holm step. σ* is compared with two noise indicators:
- the within-run fluctuation (Section 4)
- the ± that Ding et al. report for U-Nets trained on the same data (Datasheet Section 3; whether that ± is a run-to-run SD is not stated)

**Step 6: Holm–Bonferroni.** Not applicable to the single-run estimates; it is applied to the per-image tests (Section 5.6).

### 5.3 Results log

Filled in from the raw logs, in run order. Full-precision values are in `results_log_block1.csv`. Fill in the Date from each raw log or notebook.

| Run | Block | Condition | Date | GPU | Best val Dice | Epoch of best | Final val Dice | Time per epoch (s) | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1 | E3 | *9 December 2026 01∶26∶32* | T4 (Colab Pro) | 0.9648 | 5 | 0.9648 | 2262.75 |Log: 20,000 examples, training 18,000, validation 2,000; mask scan 02:32 |
| 2 | 1 | E0 | *9 December 2026 18∶37∶11* | T4 (Colab Pro) | 0.9621 | 5 | 0.9621 | 2142.25 | Log: 20,000 examples, training 18,000, validation 2,000; mask scan 7 min 34 s |
| 3 | 1 | E5 | *10 December 2026 01∶43∶19* | T4 (Colab Pro) | 0.9637 | 5 | 0.9615 | 1317.75 | Log: 20,000 examples, training 18,000, validation 2,000; mask scan 02:46|
| 4 | 1 | E1 | *10 December 2026 04∶14∶22* | T4 (Colab Pro) | 0.7147 | 4 | 0.5898 | 1738.75 | Unstable: all 25 rounds below 0.80, 8 below 0.01 |
| 5 | 1 | E4 | *10 December 2026 14∶47∶32* | T4 (Colab Pro) | 0.9494 | 4 | 0.9421 | 577.00 | Log: 20,000 examples, training 18,000, validation 2,000; mask scan 02:49 |
| 6 | 1 | E2 | *10 December 2026 17∶30∶13* | T4 (Colab Pro) | 0.9365 | 5 | 0.9080 | 1754.00 | Log: 20,000 examples, training 18,000, validation 2,000; mask scan 02:50 |

### 5.4 Summary by condition

With n = 1, the SD and the 95% CI cannot be computed.

| Condition | n | Best val Dice | SD / 95% CI | Within-run fluctuation | Time per epoch (s) | Time ratio vs E0 |
| --- | --- | --- | --- | --- | --- | --- |
| E0 baseline | 1 | 0.9621 | not computable | 0.0009 | 2142.25 | 1.00 |
| E1 lr 1e-2 | 1 | 0.7147 | not computable | 0.3196 | 1738.75 | 0.81 |
| E2 lr 1e-4 | 1 | 0.9365 | not computable | 0.0176 | 1754.00 | 0.82 |
| E3 scale 1.0 | 1 | 0.9648 | not computable | 0.0018 | 2262.75 | 1.06 |
| E4 AMP | 1 | 0.9494 | not computable | 0.0040 | 577.00 | 0.27 |
| E5 bilinear | 1 | 0.9637 | not computable | 0.0010 | 1317.75 | 0.62 |

**Hypothesis results**

| ID | Estimate | Threshold | Accuracy criterion | Cost ratio | Cost criterion | Tipping-point SD (α 0.05 / 0.01) | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| H1 | μ̂₀ = 0.9621 | > 0.80 | Met | — | — | 0.096 / 0.040 | Supported (single run) |
| H2 | μ̂₀ − μ̂₁ = 0.2475 | > 0 | Met | — | — | 0.142 / 0.081 | Supported (single run) |
| H3 | μ̂₃ − μ̂₀ = 0.0027 | < 0.02 | Met | T₃/T₀ = 1.06 | Not met (needs ≥ 2)¹ | 0.010 / 0.0057 | Not supported (single run) |
| H4 | μ̂₀ − μ̂₄ = 0.0128 | < 0.01 | Not met | T₄/T₀ = 0.27 | Met as measured (needs ≤ 0.75)¹ | none: the estimate lies beyond the margin | Not supported (single run)² |
| H5 | μ̂₀ − μ̂₅ = −0.0015 | < 0.01 | Met | — | — | 0.0066 / 0.0038 | Supported (single run) |
| E2 | μ̂₂ = 0.9365 | exploratory | — | 0.82 | — | — | no verdict |

¹ All runs used a T4, but the epoch time was limited by data loading rather than by the GPU (Section 7). The time ratios therefore describe this pipeline and its Colab sessions more than the compute cost of the settings.
² E4 differs from E0 in the size of its updates as well as in precision (Section 7), so H4 describes the code's `--amp` mode as used.

The noise indicators for comparison:
- **Within-run fluctuation:** 0.0009–0.0018 for E0, E3 and E5.
- **Ding et al.:** ± 0.12 Dice points on a 0–100 scale, which is 0.0012.

**Figures for the report:** (1) every run's best Dice per condition with mean and 95% CI and a reference line at 0.80; (2) mean epoch time vs. mean Dice per condition, showing the accuracy–cost trade-off; (3) image / ground truth / prediction panels from notebook Section 4 for three test patches.

## 6. Final model and held-out test

**Choosing the configuration.** Start from E0. Adopt a change only if its hypothesis is *Supported*: lr 1e-2 is never adopted unless H2 is reversed; AMP is adopted if H4 is supported; bilinear upsampling if H5 is supported. Scale stays at 0.5 if H3 is supported, otherwise 1.0 if memory allows.
**Training.** The 18,000-patch training set (Datasheet Section 5),learning rate and scale are adjusted according to the experiment assesment: the chosen configuration, 10 epochs (fewer if the time estimate exceeds the Colab budget; the estimate is E0's time per epoch × 9 × 10, since the set is nine times larger). If Colab disconnects, training resumes from the last saved epoch with the existing `--load` option, and the restart is noted because the learning-rate scheduler starts fresh. The checkpoint with the highest validation Dice is copied to `final/best.pth`.

**Test evaluation — once.** In notebook Section 3, set `CKPT` to `final/best.pth`, point the dataset at the test-block folders, set the evaluation fraction to 1.0 so all 2,000 test patches are scored, and set `-e 10 -b 8 -l 1e-6 -s 1.0 -v 10` to match the final configuration. The printed Dice is the test Dice. It is reported once; no setting is changed afterwards on the basis of it.

**Reporting.** Test Dice next to the mean validation Dice of the same configuration (the gap shows the optimistic bias of validation-based selection), the 0.80 acceptance level, and the earlier 0.92 single-run figure, with the caveat that the latter used a different split and budget. Three test patches are shown as image / ground truth / prediction panels, chosen before looking at the predictions (the first three test files by name).

### 6.1 Final run 
 
As carried out filled in from `logs/final.txt`
 
| Item | Registered | As run |
| --- | --- | --- |
| Configuration | Rule result `-e 10 -b 8 -l 1e-6 -s 1.0 -v 10` |  `-e 10 -b 8 -l 1e-6 -s 1.0 -v 10`, transposed convolution, FP32, seed 13. The log confirms `Learning rate: 1e-06`, `Images scaling: 1.0`, `Mixed Precision: False`, `Transposed conv upscaling` |
| Starting weights | From scratch; `--load` only to resume after a disconnect, with the restart noted | `--load /content/Biopsy/biopsy_checkpoints/checkpoint_epoch1.pth`, then a full 10 epochs. The first batch losses were 0.099 against 1.21 (E0) and 1.23 (E3) from scratch, so the loaded weights were already trained |
| Data | Test block moved out: `Creating dataset with 18000 examples`, `Training size: 16200`, `Validation size: 1800` | `Creating dataset with 20000 examples`, `Training size: 18000`, `Validation size: 2000` , the same split as block 1 |
| GPU | L4 | NVIDIA L4, from the notebook's `nvidia-smi` |
| Validation rounds | 5 per epoch | 50. First 0.9268; best 0.9723 at round 46 (epoch 10); final 0.9708 |
| Checkpoint Dice, epochs 1–10 | — | 0.9476, 0.9571, 0.9639, 0.9655, 0.9681, 0.9691, 0.9693, 0.9713, **0.9719**, 0.9708 |
| Checkpoint for `final/best.pth` | Highest validation Dice | `checkpoint_epoch9.pth` (checkpoint Dice 0.9719). The round-46 weights (0.9723) were never saved. Notebook Sections 3 and 4 used `checkpoint_epoch10.pth`, because `CKPT = ckpts[-1]` takes the latest checkpoint |
| Learning-rate cuts | — | None in 50 rounds (reconstructed as in Results Section 2) |
| Time per epoch | Mean of epochs 2–10 | 2246.11 s (epoch-to-epoch SD 1.45 s); all 10 epochs 22,466 s = 6.24 h, validation rounds included |
| Test evaluation | Once, on the 2,000 test-block patches | Test is a validation score on the 2,000 validation patches, not a test Dice. about 1,800 of the 2,000 test-block patches (the split is random) were in this model's training set, so the test block cannot give a held-out Dice for this model |


## 7. Threats to validity

| Type | Threat | How it is addressed |
| --- | --- | --- |
| Internal | Validation images also drive the LR scheduler and select the best epoch, inflating validation Dice | Identical for all conditions, so comparisons stay fair; final claim made on the test block only |
| Internal | GPU non-determinism | Measured, not removed: save the epoch repeat per condition, randomised block order |
| Internal | Session effects (Colab load, different GPU) on timing | GPU recorded per run; times compared within GPU type; randomised order spreads session drift across conditions |
| Construct | Dice measures pixel overlap, not whether touching nuclei are separated | Stated limitation; claims restricted to semantic segmentation; AJI/PQ named as future metrics |
| Construct | E3's Dice is computed on full-resolution masks, E0's on half-resolution masks | H3 is interpreted as "accuracy of each pipeline at its own resolution"; stated in the report |
| Construct | E5 changes both the upsampling operator and the model size | H5 is interpreted as "lighter bilinear decoder" rather than an isolated operator effect |
| External | Short 5-epoch budget on a 18,000-patch subset | Results describe relative effects under a fixed budget; the final model is trained longer |
| Statistical conclusion | Five confirmatory tests inflate false positives | Holm–Bonferroni adjustment; E2 kept exploratory |
