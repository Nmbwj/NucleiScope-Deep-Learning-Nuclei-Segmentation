# Results and analysis

Dec 11, 2026 · @Naol @Samuel

This tab reports Stage 3 of the NucleiScope study under Amendment A1 of the Experimental protocol: one block, one run per condition, analysed with the single-run estimation rule (Protocol Section 5.2). Stage 4, the final model and its held-out test, is still to come; Section 6 lists what remains to be filled in.

## 1. What was run

Block 1 ran the six conditions once each, in the order E3 → E0 → E5 → E1 → E4 → E2. Every run used:
- a Colab Pro T4 GPU
- seed 13, with deterministic cuDNN
- batch size 8 and 5 epochs
- all 20,000 patches, which `train.py` split at random (seed 0) into 18,000 training and 2,000 validation patches, identical in every run

The E0 log confirms the data: `Creating dataset with 20000 examples`, `Training size: 18000`, `Validation size: 2000`. Re-running block 1 with seed 13 reproduced the same values. Each number below is therefore exact for this seed, but how much it would vary under other seeds is not measured.

The raw logs are `logs/<condition>_r1.txt`, and the numbers are copied into the results log (Protocol Section 5.3; `results_log_block1.csv`).

## 2. Results per condition

| Condition | Best val Dice | Epoch of best | Final val Dice | IoU at best¹ | Within-run fluctuation² | LR cuts by the scheduler³ | Time per epoch (s) | Time vs E0 | Parameters |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E0 baseline | 0.9621 | 5 | 0.9621 | 0.927 | 0.0009 | none | 2142.25 | 1.00 | 31.0 M |
| E1 lr 1e-2 | 0.7147 | 4 | 0.5898 | 0.556 | 0.3196 | after rounds 9, 15, 24 | 1738.75 | 0.81 | 31.0 M |
| E2 lr 1e-4 | 0.9365 | 5 | 0.9080 | 0.881 | 0.0176 | after round 18 | 1754.00 | 0.82 | 31.0 M |
| E3 scale 1.0 | 0.9648 | 5 | 0.9648 | 0.932 | 0.0018 | none | 2262.75 | 1.06 | 31.0 M |
| E4 AMP | 0.9494 | 4 | 0.9421 | 0.904 | 0.0040 | after round 13 | 577.00 | 0.27 | 31.0 M |
| E5 bilinear | 0.9637 | 5 | 0.9615 | 0.930 | 0.0010 | none | 1317.75 | 0.62 | 17.3 M |

¹ IoU = Dice / (2 − Dice).
² The SD of the five validation values in epoch 5. It shows how much the measurement moves within one run; it is not a run-to-run SD.
³ Each cut divides the learning rate by 10. The cuts are not printed in the logs. They are reconstructed by applying the scheduler's settings in `train.py` (ReduceLROnPlateau, maximising validation Dice, patience 5, relative threshold 1e-4) to the logged Dice values, so they are exact as long as those settings are unchanged.

![Figure 1](figures/fig1_best_dice.png)

**Figure 1.** Best validation Dice per condition, with the 0.80 acceptance level. One run per condition, so there are no intervals.

![Figure 3](figures/fig3_learning_curves.png)

**Figure 3.** Validation Dice at each of the 25 validation rounds (5 per epoch). The grey line is E0, for reference.

What the learning curves show:
- **E0 (baseline)** trains smoothly. It is above 0.80 from the first validation round (0.836), passes 0.95 in epoch 3 and levels off around 0.962. Its best and final values differ by less than 0.0001, and the scheduler never lowered its learning rate.
- **E1 (lr 1e-2)** fails. All 25 validation rounds are below 0.80, and 8 are below 0.01, which means the model predicted almost no nucleus pixels. Three learning-rate cuts did not stabilise it within 5 epochs. Its best value is 0.715 and its final value 0.590.
- **E2 (lr 1e-4)** trains but is unstable. It drops to 0.742 in epoch 4, reaches a best of 0.9365 and ends at 0.908. Across the three learning rates, Dice falls as the rate rises: 0.962 at 1e-5, 0.937 at 1e-4 and 0.715 at 1e-2. E2 is exploratory.
- **E3 (full resolution)** starts more slowly than E0, catches up in epoch 4 and is still rising at the last round, where it reaches its best, 0.9648.
- **E4 (AMP)** is ahead of E0 at first (0.888 vs 0.836 at the first round). It stalls in epochs 2–3, the scheduler cuts its learning rate after round 13, and it then levels off at about 0.94–0.95. Its best is 0.9494, in epoch 4.
- **E5 (bilinear)** follows E0 closely throughout and reaches 0.9637 with 44% fewer parameters.

![Figure 2](figures/fig2_time_vs_dice.png)

**Figure 2.** Time per epoch against best validation Dice. All runs used a T4.

**What the epoch times measure.** All runs used a T4, but the E0 log shows that the GPU was mostly waiting for data:
- **Validation was barely faster than training.** A validation round (a forward pass over 2,000 patches) took about 127 s, which is about 16 patches/s. Training ran at about 12 patches/s. A forward pass needs roughly a third of the arithmetic of a training step, so a GPU-limited pipeline would validate much faster than it trains.
- **Start-up was slow.** The scan of 20,000 mask files took 7 min 34 s, which is 44 files/s.
- **The likely cause is in the code.** `BasicDataset` finds every image and mask with a `glob` over the whole 20,000-file folder, twice per patch.

This explains why full resolution (E3, four times the pixels) took only 1.06 times as long as E0. It also means the other differences in time come mostly from the Colab session (its CPU cores and storage speed), not from the settings:
- E0, E1 and E2 do identical arithmetic but differ by up to 23%.
- E4's 3.7-fold speed-up is larger than a loader-limited pipeline allows unless E4's session loaded data faster.

The mask-scan time at the top of each log is a check of each session's speed that the settings do not affect. Timing is stable within each run: the epoch-to-epoch SD over epochs 2–5 is 1–15 s.

## 3. Hypotheses

The verdicts follow Protocol Section 5.2. The registered thresholds and margins are applied to the single-run estimates, every verdict is labelled "(single run)", and no p-values are computed.

| ID | Estimate | Threshold | Accuracy criterion | Cost criterion | Verdict |
| --- | --- | --- | --- | --- | --- |
| H1 | μ̂₀ = 0.9621 | > 0.80 | Met | — | Supported (single run) |
| H2 | μ̂₀ − μ̂₁ = 0.2475 | > 0 | Met | — | Supported (single run) |
| H3 | μ̂₃ − μ̂₀ = 0.0027 | < 0.02 | Met | T₃/T₀ = 1.06: not met (needs ≥ 2)* | Not supported (single run) |
| H4 | μ̂₀ − μ̂₄ = 0.0128 | < 0.01 | Not met | T₄/T₀ = 0.27: met as measured (needs ≤ 0.75)* | Not supported (single run) |
| H5 | μ̂₀ − μ̂₅ = −0.0015 | < 0.01 | Met | — | Supported (single run) |

\* Measured on a data-loading-limited pipeline (Section 2), so these ratios describe this pipeline and its sessions.

![Figure 4](figures/fig4_estimates_vs_margins.png)

**Figure 4.** Dice lost by each cheaper setting against its pre-specified margin. A single run gives no interval.

**H1: the baseline reaches 0.80.** E0's best validation Dice is 0.9621, which is 0.162 above the acceptance level, and all 25 of its validation rounds are above 0.80. E0 never trained on the 2,000 validation patches, and its learning rate was never changed by the scheduler. Its epoch-5 value (0.9621) is therefore a held-out estimate for the baseline.

**H2: lr 1e-5 beats lr 1e-2.** E0 is 0.2475 ahead, and E1 never trained stably.

**H3: scale 0.5 is non-inferior to scale 1.0 and at least halves the epoch time.**
- **Accuracy:** half resolution costs 0.0027 Dice, well inside the 0.02 margin.
- **Time:** the epoch time barely changed (ratio 1.06), so the cost criterion is not met.
- **Why:** the pipeline is limited by data loading (Section 2). In this setup, the GPU saving from smaller images is hidden by the time spent loading files.

**H4: AMP cuts epoch time by at least 25% and is non-inferior within 0.01.** AMP's best Dice is 0.0128 below E0, beyond the 0.01 margin, so H4 is not supported. Its measured time ratio of 0.27 probably reflects a faster session more than AMP itself (Section 2).

Two things besides precision also differ between E4 and E0:
- **Clipping order.** The line `grad_scaler.unscale_(optimizer)` is commented out in `train.py`. The authors disabled it after a trial in which the AMP loss rose to 6–7 and then NaN with the line enabled. Without it, `clip_grad_norm_` clips the gradients while they are still multiplied by the loss scale. The PyTorch documentation warns that this makes the clipping threshold invalid \[P1\]. E4's gradients reach RMSprop at a much smaller size than E0's: about 1/65,536 of norm 1 at the start of training, near or below RMSprop's ε of 10⁻⁸. This probably makes E4's steps smaller than E0's. The line has no effect on the other conditions, because the gradient scaler is disabled without `--amp`.
- **Learning-rate cut.** The scheduler cut E4's learning rate tenfold after round 13, when its Dice stalled in epochs 2–3.

E4's 0.0128 deficit therefore cannot be attributed to half precision alone. H4 describes the code's `--amp` mode as used. Finding why the unscaled version diverged is future work.

**H5: bilinear upsampling is non-inferior within 0.01.** E5 is 0.0015 *better* than E0, well inside the margin, with 44% fewer parameters (17.3 M vs 31.0 M). The parameter count is the cost measure here that does not depend on the session.

**E2 (exploratory).** lr 1e-4 reached 0.9365. Within this 5-epoch budget it is worse and less stable than lr 1e-5.

## 4. How robust are these single-run conclusions?

A single run cannot show how much a result would move under another seed. What can be calculated is how much run-to-run spread each conclusion would tolerate. Suppose three runs per condition had produced exactly these means. The tipping-point SD is the largest common run-to-run SD at which the registered test would still pass (Protocol Section 5.2).

| ID | Tipping-point SD at one-sided α = 0.05 | at α = 0.01 (strictest Holm step) |
| --- | --- | --- |
| H1 | 0.096 | 0.040 |
| H2 | 0.142 | 0.081 |
| H3 (accuracy part) | 0.010 | 0.0057 |
| H4 (accuracy part) | none: the estimate already lies beyond the margin | none |
| H5 | 0.0066 | 0.0038 |

Two indicators give a sense of scale:
- **Within-run fluctuation:** 0.0009–0.0018 for E0, E3 and E5.
- **Ding et al. \[D1\]:** they report ± 0.12 Dice points (0.0012) for U-Nets trained on the same SNOW data. The Datasheet does not state whether that ± is a run-to-run SD.

What this means for each conclusion:
- **H1 and H2** would survive any plausible spread.
- **H3's accuracy part and H5** would survive a spread up to about 0.004–0.010. That is several times both indicators. Neither indicator, however, is a measured seed-to-seed SD for this setup.
- **H4's accuracy part** could not be rescued by repeats if they produced the same means.

Bouthillier et al. show that seed variation can reverse which configuration appears better (Literature review \[23\]). All verdicts therefore remain single-run results.

## 5. Final configuration

The registered rule (Protocol Section 6) gives `-e 10 -b 8 -l 1e-5 -s 1.0 -v 10 --bilinear`. The authors chose `-e 10 -b 8 -l 1e-6 -s 1.0 -v 10` instead (Amendment A2). This is lr 1e-6, scale 1.0, transposed convolution and FP32, with seed 13.

| Setting | Rule result | Authors' choice | Evidence from block 1 |
| --- | --- | --- | --- |
| Learning rate | 1e-5 | 1e-6 | 1e-6 was not tested. Dice fell as the rate rose (1e-5: 0.962; 1e-4: 0.937; 1e-2: 0.715) |
| Upsampling | bilinear (H5 Supported) | transposed convolution | Bilinear matched transposed convolution (+0.0015) with 44% fewer parameters |
| Scale | 1.0 | 1.0 | Same as E3, which reached the highest validation Dice and fitted in T4 memory |
| Precision | FP32 | FP32 | H4 not supported |

Reason for the deviation: *to be stated by the authors.* Because this configuration differs from every block-1 run, its Dice is a new measurement.

## 6. Final model 
 
### 6.1 What was run
 
The final run (`logs/final.txt`; results-log row 7) trained the configuration for 10 epochs, with 50 validation rounds, on 11 December 2026.

### 6.2 Results of the final run
 
| Measure | Final run (A2, as run) |
| --- | --- |
| Best validation Dice | 0.9723, round 46 (epoch 10). |
| Final validation Dice | 0.9708 (round 50 = checkpoint 10) |
| Best checkpoint | Epoch 9, checkpoint Dice 0.9719 |
| Within-run fluctuation (SD of the five epoch-10 rounds) | 0.0006 |
| Learning-rate cuts by the scheduler | None (reconstructed as in Section 2) |
| Time per epoch (mean of epochs 2–10) | 2246.11 s on the L4; epoch-to-epoch SD 1.45 s; 6.24 h for all 10 epochs, validation included |
| Parameters | 31.0 M |
 
Checkpoint Dice by epoch: 0.9476, 0.9571, 0.9639, 0.9655, 0.9681, 0.9691, 0.9693, 0.9713, 0.9719, 0.9708.
 
What the learning curve shows:
- **Steady, shrinking gains.** The checkpoint Dice rose in every epoch up to epoch 9. It gained 0.0206 from checkpoint 1 (0.9476) to checkpoint 5 (0.9681), and only 0.0038 more from checkpoint 5 to checkpoint 9.
- **Epoch 10.** It produced the highest single round (0.9723, round 46) but ended lower (0.9708). The scheduler never cut the learning rate.
- **Comparison with E3.** E3 has the same scale and the same 2,000 validation patches. The final run's best round is 0.0074 above E3's best (0.9648), and its epoch-5 checkpoint is already 0.0033 above it. This gain be credited to lr 1e-6 or to the longer training.
 
**Epoch time.** The final run took 2246 s per epoch on the L4. E3 took 2263 s on the T4 at the same scale with the same 18,000 training patches. The protocol compares times only within one GPU type, so no time ratio is reported. That a different GPU gave almost the same epoch time is consistent with Section 2's finding that loading files, not the GPU, limits the epoch.
 
**What the notebook already printed.** Section 3 evaluated `checkpoint_epoch10.pth` (`CKPT = ckpts[-1]` picks the latest, not the best) and printed `Validation Dice: 0.9708 (2000 images)`. 
 
### 6.3 test:
 
| Model | Checkpoint | Validation Dice of the checkpoint | Test Dice |
| --- | --- | --- | --- |
| E0 baseline (block 1) | `ckpt_E0_r1/`, epoch 5 | 0.9621 | 0.9621. the 2,000 validation patches were never trained on and never steered E0's training |
| Final model  | `checkpoint_epoch9.pth` → `final/best.pth` | 0.9719 | 0.9719 the 2,000 validation patches were never trained on and never steered final training |
 
 
Figure 5 (route 1) will show image / ground truth / prediction panels for the first three test files by name (`seed18000`, `seed18001`, `seed18002`).
 
## 7. Answers to the research questions 
 
- **RQ1: does the baseline reach Dice 0.80, and how variable is it?** Yes. E0 scores 0.9621 on 20,000 patches trained on. Run-to-run variability was not measured: with seed 13 the run is exactly reproducible, but variation across seeds is unknown. The final model  reaches a validation Dice of 0.9719 at its best checkpoint.
- **RQ2: how sensitive is accuracy to the learning rate?** Very sensitive, in single runs:
  - 1e-2 fails to train stably (best 0.667).
  - 1e-4 is lower (0.937) and unstable.
  - 1e-5 is good (0.962).
  - 1e-5 is best.
- **RQ3: which cost-reducing settings keep accuracy within tolerance?**
  - **Bilinear decoder:** kept accuracy (+0.0015 relative to E0) with 44% fewer parameters. It is the one cost-saving setting supported here.
  - **Half resolution:** stayed within its accuracy margin (−0.0027), but it did not save time, because loading files limited the epoch time.
  - **AMP:** lost 0.0128 Dice, beyond its 0.01 margin. Its time saving probably came from a faster session, and its comparison is confounded by the clipping order and a learning-rate cut.
 

## 8. Limitations

- **One run per condition.** All verdicts are single-run estimates for seed 13, with no confidence intervals and no tests (Protocol A1).
- **Timing.** Epoch times were limited by data loading, so time ratios describe this pipeline and its Colab sessions rather than the compute cost of each setting.
- **AMP comparison.** H4 is confounded by the clipping order in `train.py` and by a learning-rate cut.
- **Validation inflation.** Validation images also drive the scheduler and the best-round selection, so validation Dice can be optimistic. This did not affect E0, because its scheduler never fired. The final model is judged on the held-out test block.
- **Test block.** Block 1 trained on most of the test-block patches, so only the final model, trained without them, is scored there.
- **Data.** The images are synthetic breast tissue with masks generated by HoVer-Net, not drawn by pathologists (Datasheet Section 3, Section 8). Dice therefore measures agreement with HoVer-Net's labels on synthetic images, not accuracy on real slides.
- **Binary masks.** Touching nuclei are merged, and instance metrics (AJI, PQ) are not possible.
- **Final configuration.** It (lr 1e-6, 10 epochs, scale 1.0) was not part of block 1.

## References for this tab

\[P1\] PyTorch documentation, "Automatic Mixed Precision examples", section *Gradient clipping*. https://docs.pytorch.org/docs/main/notes/amp_examples.html

Other references are numbered as in the Literature review (\[23\]) and the Dataset datasheet (\[D1\]).

*Figures 1–4 were drawn with Python (matplotlib) from the results log and the per-round validation Dice table. The same plots can be made in Google Sheets.*
