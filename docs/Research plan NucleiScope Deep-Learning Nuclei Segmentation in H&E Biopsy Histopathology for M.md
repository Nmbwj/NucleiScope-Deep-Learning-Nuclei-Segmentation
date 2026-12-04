# NucleiScope: Deep-Learning Nuclei Segmentation in H&E Biopsy Histopathology for Microscope-Integrated Digital Pathology

Dec 4, 2026 · @Naol @Samuel

## Research approach

**Research question:** Does the project's U-Net, trained on our H&E patches, segment nuclei with a Dice of at least 0.80, and which of its training settings (learning rate, input scale, mixed precision, upsampling type) change its accuracy or its computational cost?

This is an R&D study at proof-of-concept level, carried out as a demonstration of the research process rather than for publication. Everything is done with the project's existing code (`train.py`, `evaluate.py`, `predict.py`, `unet/`, `utils/`, `biopsy_unet_colab.ipynb`) and its command-line options. No new scripts are written: runs are started by hand in Colab, numbers are copied from the training output into a results log, and statistics are done in JASP. The research ends at a working NucleiScope model with measured evidence for its settings.

- **Earlier result:** a single earlier run (lr 1e-5, scale 0.5) reached a **validation Dice of 0.94**. It used an unrecorded split, so it is reported for context only; the reference for all comparisons is the baseline E0 rerun in this study.
- **Acceptance level:** a **Dice of 0.80 or more** counts as excellent.

We run the methodology as a cycle: the research question and the method are developed in parallel. If a variable cannot be measured with the project's code, or the data cannot be measured accurately under its operational definition, we revise the question and repeat the cycle.

**Companion documents (NucleiScope R&D Research Dossier):** Research proposal, Literature review, Experimental protocol and statistical analysis plan, Dataset datasheet. This plan follows the course template and points to them for detail.

## Progress and deliverables (as of 4 December 2026)

Today falls in Stage 3. Stages 1 and 2 are documented, the two code fixes are applied, and the experiment runs are next.

| Stage | Deliverable | Where | Status |
| --- | --- | --- | --- |
| 1 | Literature review (29 references) and research gaps | Literature review | Done |
| 1 | Dataset documentation and fixed partitions | Dataset datasheet | Done; provenance and licence still open questions |
| 1 | Code fixes: `NucleiDataset` in `train.py`; `torch.amp.GradScaler` for `--amp`; checkpoint path in notebook §3 | `train.py`, notebook | Done |
| 1 | Earlier result recorded | Dice 0.94 (single run) | Done |
| 2 | Hypotheses H1–H5 with null/alternative, margins, tests | Experimental protocol §2 | Done |
| 3 | 18 training runs (6 conditions × 3 repeats) | Colab, raw logs in `logs/` on Drive | To do |
| 3 | Results log, JASP analysis, verdicts | Experimental protocol §5 | After the runs |
| 4 | Final model and single held-out test | `final/best.pth`, notebook §3 | Planned |
| 5 | Course report | Report | Planned |

## Stage 1. Analysis of the field and preparation of the experimental base

**Literature review** (Literature review tab): a structured narrative review with a documented search (IEEE Xplore, Google Scholar, PubMed, arXiv; MICCAI, *Medical Image Analysis*, *IEEE TMI*, *Nature Methods*), inclusion and exclusion criteria, and 29 sources checked online. It covers the clinical context, method families, public datasets (MoNuSeg, TNBC, CoNSeP, PanNuke, Lizard/CoNIC, DSB 2018), evaluation metrics (Dice, IoU, AJI, PQ), the four training factors studied here, and reproducibility and equivalence testing. It ends with the research gaps that lead to H1–H5.

**Analysis of existing approaches:** the reviewed methods fall into classical image processing, semantic-segmentation CNNs (FCN, U-Net, nnU-Net), instance-aware CNNs (boundary class, distance map, HoVer-Net, StarDist, Cellpose) and transformer / foundation models (CellViT, MedSAM). NucleiScope is a semantic-segmentation U-Net. Instance and transformer methods need instance labels or other code, so they are discussed but not run.

**Selection of comparison methods and metrics:** the baseline is compared with one-change variants of itself, using only options `train.py` already has.

- Accuracy: **Dice** (nucleus class, background excluded), the metric the code computes. Best validation Dice per run is the primary outcome; the final model is also scored once on a held-out test block. IoU can be derived from Dice (IoU = Dice / (2 − Dice)); instance metrics (AJI, PQ) are not possible with binary masks.
- Cost: time per epoch (from the progress bar) and parameter count (31.0 M with transposed convolution, 17.3 M with bilinear upsampling).

**Dataset preparation** (Dataset datasheet): the variables are the RGB pixels of each H&E patch and the nucleus/background label of each pixel.

1. Select: 20,000 pairs of 512×512 PNG images and binary GIF masks (`seed<N>mask.gif`, values 0 and 1).
2. Clean: the mask scan in `utils/data_loading.py` confirmed values {0, 1} on all 20,000 masks; a manual audit of the 26 sample pairs found all valid, with nuclei covering about 19.5% of pixels and about 59 nuclei per patch.
3. Construct: fixed partitions by the number N in the file name — experiment subset N = 0–1,999 (2,000 pairs; `train.py` splits it 1,800 / 200 with `random_split` seed 0, so the 200 validation patches are the same in every run); final training set N = 0–17,999; test block N = 18,000–19,999, used once.
4. Integrate and format: `NucleiDataset` reads `data/imgs` and `data/masks`; images are resized by `--scale` and scaled to 0–1, exactly as in the original code.

**Software and experimental environment:** Python, PyTorch (model and training); Google Colab with a T4 GPU (`biopsy_unet_colab.ipynb`); Google Drive (data, checkpoints, raw logs); Google Sheets or Excel (results log and figures); JASP (descriptive statistics, t-tests, equivalence tests); Git/GitHub (code). Weights & Biases is disabled.

**Baseline method (E0):** the project's U-Net (about 31.0 M parameters, transposed-convolution upsampling), cross-entropy plus Dice loss, RMSprop (momentum 0.999), lr 1e-5, scale 0.5, batch size 2, full precision. Literature sources: [Hugging Face Papers](https://huggingface.co/papers/), [Google Research](https://research.google/), [Nature](https://www.nature.com/articles), arXiv, IEEE Xplore, Google Scholar, PubMed and the lecture materials.

**Initial results:** the literature review, the documented dataset with fixed partitions, the recorded earlier result (Dice 0.94) and the research question. These form the roadmap for Stage 2.

## Stage 2. Formulation of research hypotheses

**Identification of research gaps** (Literature review §8):

- No variance-aware baseline exists for a plain U-Net on this data; the earlier 0.94 is a single run.
- The learning-rate sensitivity of RMSprop-trained U-Nets on nuclei is not reported; the code's default of 1e-2 comes from another task.
- The accuracy cost of halving input resolution for small objects such as nuclei is not quantified.
- Mixed precision is assumed accuracy-neutral but rarely verified for small-batch segmentation.
- Lighter bilinear decoders halve the parameters, but their effect on nuclei Dice is not measured.

**Proposed research directions:** each condition changes exactly one `train.py` option of the baseline E0.

| ID | Hypothesis | Conditions | Option changed | Type | Supported when |
| --- | --- | --- | --- | --- | --- |
| H1 | The baseline reaches a mean Dice above 0.80. | E0 | none | Superiority vs. threshold | One-sample t-test, p < 0.05 (Holm) |
| H2 | lr 1e-5 gives a higher Dice than the code default lr 1e-2. | E0, E1 (E2 exploratory) | `-l 1e-2` / `-l 1e-4` | Superiority | Welch t-test, one-sided, p < 0.05 (Holm) |
| H3 | Scale 0.5 is non-inferior to scale 1.0 within 0.02 Dice and at least halves epoch time. | E0, E3 | `-s 1.0` | Non-inferiority + cost | Non-inferiority test, Δ = 0.02, p < 0.05, and time ratio ≥ 2 |
| H4 | Mixed precision cuts epoch time by at least 25% and is non-inferior within 0.01 Dice. | E0, E4 | `--amp` | Non-inferiority + cost | Δ = 0.01, p < 0.05, and time ratio ≤ 0.75 |
| H5 | Bilinear upsampling is non-inferior to transposed convolution within 0.01 Dice. | E0, E5 | `--bilinear` | Non-inferiority | Δ = 0.01, p < 0.05 |

**Experimental verification methods:** 6 conditions × 3 independent runs = 18 runs, each for 5 epochs on the 2,000-patch subset, in a randomised block order (each block holds one run of every condition). Training is not seeded, so the repeats measure run-to-run variance. The unit of analysis is the run; its outcome is the best validation Dice printed during training. If H3–H5 are inconclusive after three runs, two more runs of the conditions involved are added once (n = 5).

**Evaluation metrics and criteria:** best validation Dice (mean, SD, 95% CI per condition) is the main metric; time per epoch and parameters are the cost metrics. Each hypothesis receives one of three verdicts — Supported, Not supported, Inconclusive — by the rules in the table. The five confirmatory p-values are Holm–Bonferroni adjusted (full protocol: Experimental protocol §2 and §5).

## Stage 3. Experimental verification of hypotheses

**Implementation of proposed methods:** no new model or script is needed, because every condition is an option of the existing code. Two existing lines were corrected so the code runs as intended: the dataset class in `train.py` (`NucleiDataset`) and the `GradScaler` call needed by `--amp`. The notebook's evaluation cell reads checkpoints directly from Drive.

**Experiments:** the 18 runs on a Colab T4 GPU, using these commands (all with `-e 5 -b 2 -v 10`):

| Condition | Command options |
| --- | --- |
| E0 baseline | `-l 1e-5 -s 0.5` |
| E1 | `-l 1e-2 -s 0.5` |
| E2 | `-l 1e-4 -s 0.5` |
| E3 | `-l 1e-5 -s 1.0` |
| E4 | `-l 1e-5 -s 0.5 --amp` |
| E5 | `-l 1e-5 -s 0.5 --bilinear` |

After each run the full cell output is saved as `logs/<condition>_r<k>.txt`, the checkpoint folder is renamed `ckpt_<condition>_r<k>/`, and the run's row is filled in the results log: GPU, best validation Dice, epoch of best, final validation Dice, time per epoch (mean of epochs 2–5).

**Baseline comparison:** in JASP, Descriptives give each condition's mean, SD and 95% CI of best validation Dice and of epoch time, next to E0.

**Existing-method comparison:** results are compared with the earlier single-run Dice of 0.94 (context only) and the 0.80 acceptance level. Published instance-segmentation methods (HoVer-Net, StarDist, CellViT) use other labels and metrics, so they are compared qualitatively in the discussion.

**Results and interpretation:** the summary table and the hypothesis-results table (Experimental protocol §5); figures made from them: every run's Dice per condition with mean and 95% CI and a line at 0.80, and epoch time against Dice per condition; image / ground truth / prediction panels from notebook §4.

**Confirmation or refutation of hypotheses:** each of H1–H5 is marked Supported, Not supported or Inconclusive with its estimate, confidence interval, Holm-adjusted p-value and effect size. The results go to our advisor for feedback.

## Stage 4. Development of the research

**Analysis of experimental findings:** a setting is adopted for the final model only if its hypothesis is Supported (for example AMP if H4 is supported, bilinear if H5 is supported); otherwise the baseline settings are kept.

- **Final model:** the chosen settings trained on the final training set (18,000 patches; `train.py` holds out 1,800 for validation) for 10 epochs, fewer if the Colab budget requires. If Colab disconnects, training resumes with the existing `--load` option. The checkpoint with the best validation Dice is saved as `final/best.pth`.
- **Single held-out test:** notebook §3 scores `final/best.pth` on all 2,000 test-block patches. This test Dice is reported once and compared with the final model's validation Dice, the 0.80 acceptance level and the earlier 0.94.
- **Further validation:** prediction panels for the first three test patches by name, chosen before looking at the predictions.

As stated at the start, this cycle may repeat: analysis of results → new hypotheses → experimental verification → analysis. Natural next cycles are instance separation, stain robustness and an external test set (MoNuSeg or PanNuke), which need labels or code beyond this project.

## Stage 5. Systematization and publication of results

**Systematization of results:** the results log (18 rows, traceable to the raw logs), the JASP output, the summary table and the hypothesis-results table.

**Final comparison:** the final model's test Dice against its validation Dice, the 0.80 acceptance level and the earlier 0.94. Limitations: binary masks only (touching nuclei are not separated, so no counting or morphometry claims); dataset provenance unknown and possibly synthetic; one dataset and patch size; three repeats per condition; one factor at a time, so interactions are not measured; validation data also used for epoch selection (corrected by the single test).

**Tables and graphs:** summary table, hypothesis-results table, Dice per condition with every run, epoch time against Dice, prediction panels.

**Methodology and experimental documentation:** the Experimental protocol, the Dataset datasheet, the raw run logs and the results log record the data, settings, run order and hardware. The code is kept in the project's Git repository with the README.

**Scientific conclusions:** an answer to the research question and a verdict, with evidence, for each of H1–H5.

**Report preparation and submission:** a course report following the standard research-writing structure (introduction, related work, data, methods, experiments, results, discussion, conclusion), reviewed by our advisor before submission. Publication is not the goal of this demonstration study.

## Project timeline

The project follows the template's dates: it starts on 8 October 2026 and the final deadline is 31 January 2027. Stage 4 runs over the New Year holidays, so the final training run should be started before the break; `train.py` saves a checkpoint to Drive after every epoch.

| Stage | Period | Duration | Main activities | Expected deliverable |
| --- | --- | --- | --- | --- |
| Stage 1: Field analysis & experimental base | Oct 8 – Nov 5 | 4 weeks | Literature review, dataset documentation and partitions, Colab environment, code fixes, record the earlier result, define metrics | Literature review, Dataset datasheet, working baseline |
| Stage 2: Research hypotheses | Nov 6 – Nov 15 | 10 days | Research gaps, hypotheses H1–H5, margins, tests, protocol | Experimental protocol |
| Stage 3: Experimental verification | Nov 16 – Dec 20 | 5 weeks | 18 runs (6 conditions × 3 repeats), results log, JASP analysis, verdicts | Results tables, figures, hypothesis verdicts, advisor feedback |
| Stage 4: Development of research | Dec 21 – Jan 15 | 3.5 weeks | Choose final settings, train the final model on 18,000 patches, single test evaluation, prediction panels | `final/best.pth`, test Dice against 0.80 and 0.94 |
| Stage 5: Systematization & publication | Jan 16 – Jan 31 | 2 weeks | Final tables and figures, conclusions, course report and advisor review | Complete report ready for submission |