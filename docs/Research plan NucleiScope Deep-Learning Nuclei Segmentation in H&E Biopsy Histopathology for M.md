# NucleiScope: Deep-Learning Nuclei Segmentation in H&E Biopsy Histopathology for Microscope-Integrated Digital Pathology

Dec 3, 2026 · @Naol @Samuel

## Research approach

**Research question:** Does the project's U-Net, trained on our 20,000 H&E patches, segment nuclei with a test Dice of at least 0.80, and which of its training settings (learning rate, input scale, mixed precision, upsampling type) matter for accuracy and cost?

This is a demonstration of the research process, not a study for publication. Everything is done with the project's own code (`train.py`, `evaluate.py`, `predict.py`, `unet/`, `utils/`) and its command-line options. The research ends at: the working NucleiScope model, now with measured evidence for its settings.

- **Baseline:** the earlier run of the project, with lr 1e-5, scale 0.5 and batch size 2, reached a **Dice of 0.94**.
- **Acceptance level:** a test **Dice of 0.80 or more** counts as excellent.

We run the methodology as a cycle: the research question and the method are developed in parallel. If a variable cannot be measured with the project's code, or the data cannot be measured accurately under its operational definition, we revise the question and repeat the cycle.

## Progress and deliverables (as of 3 December 2026)

Today falls in Stage 3. The Stage 1 and Stage 2 deliverables and the Stage 3 code are inside this github repository. The Stage 3 runs are next, on Colab with the full dataset.

| Stage | Deliverable | File in the project | Status |
| --- | --- | --- | --- |
| 1 | Literature review and research gaps | `docs/literature_review.md` | Done |
| 1 | Dataset audit (pairs, sizes, binary masks, duplicates, statistics) | `dataset_audit.py`, `reports/dataset/` | Done (run on the 26 sample images) |
| 1 | Fixed train / validation / test split and a subset | `make_splits.py`, `splits/` | Done (run on the 26 sample images) |
| 1 | Baseline recorded | Dice 0.94 from the earlier run | Done |
| 2 | Hypotheses H1–H5, variables, criteria | `experiments.py`, `docs/experiment_protocol.md` | Done |
| 3 | Training with seeds, fixed splits and run logs; `--amp` fixed | `train.py` | Done |
| 3 | Test metrics: Dice, IoU, precision, recall, accuracy, inference time | `evaluate.py` | Done |
| 3 | Run all experiments, resumable | `run_experiments.py` | Code ready; runs to do on Colab |
| 3 | Tables, statistics, figures, verdicts, JASP export | `analyze_results.py` | Code ready; runs after the experiments |
| 1–4 | The whole pipeline on Colab | `biopsy_unet_colab.ipynb` | Done |

## Stage 1. Analysis of the field and preparation of the experimental base

**Literature review** (`docs/literature_review.md`): ten papers on nucleus segmentation and on the settings our code uses: U-Net, Dice loss, MoNuSeg, StarDist, HoVer-Net, PanNuke, Cellpose, CellViT, mixed-precision training, and transposed convolution versus resize upsampling. The review ends with four research gaps and the research question.

**Analysis of existing approaches:** the reviewed methods fall into classical image processing, semantic-segmentation CNNs (U-Net), instance-segmentation CNNs (StarDist, HoVer-Net, Cellpose) and transformer models (CellViT). NucleiScope is a semantic-segmentation U-Net. Instance and transformer methods need instance labels or other code, so they are discussed but not run.

**Selection of comparison methods and metrics:** we compare the baseline with one-change variants of itself, using only options `train.py` already has. Metrics (`evaluate.py`):

- Accuracy: Dice (main metric; equal to the pixel F1 score), IoU, precision, recall, pixel accuracy, all per test image and then averaged
- Cost: training time per epoch, inference time per image, parameter count, GPU memory

**Dataset preparation:** the variables are the RGB pixels of each H&E patch and the nucleus/background label of each pixel.

1. Select: 20,000 pairs of 512×512 PNG images and binary GIF masks (`<id>mask.gif`, values 0 and 1).
2. Clean: `dataset_audit.py` checks that each image has one mask of the same size, that the image is RGB, that the mask is binary and not empty, and that there are no exact duplicates. On the 26 sample images all pairs pass; nuclei cover 19% of the pixels on average, with about 59 nuclei per image.
3. Construct: `make_splits.py` makes a fixed 80 / 10 / 10 train / validation / test split (seed 0), plus a 1,000 / 200 subset with the same test set for the hypothesis runs.
4. Integrate and format: `NucleiDataset` reads the split lists. Images are resized by the `--scale` option and scaled to 0–1, exactly as in the original code.

**Software and experimental environment:** Python, PyTorch and torchvision (model and training); NumPy, Pillow, SciPy and pandas (data and statistics); Matplotlib (figures); Weights & Biases (optional logging, project *NucleiScope*); Git/GitHub (code); Google Colab with a T4 GPU (`biopsy_unet_colab.ipynb`); JASP (checking the statistical tests).

**Baseline method:** the project's U-Net (about 31 M parameters, transposed-convolution upsampling), trained with cross-entropy plus Dice loss and RMSprop: lr 1e-5, scale 0.5, batch size 2. The earlier run reached a Dice of 0.94. Literature sources: [Hugging Face Papers](https://huggingface.co/papers/), [Google Research](https://research.google/), [Nature](https://www.nature.com/articles), arXiv, IEEE Xplore, Google Scholar and the lecture materials.

**Initial results:** the literature summary, a clean dataset with fixed splits, the recorded baseline (Dice 0.94) and the research question. These form the roadmap for Stage 2.

## Stage 2. Formulation of research hypotheses

**Identification of research gaps** (from the literature review):

- How strongly the result depends on the learning rate of RMSprop, the optimiser in our code, whose default of 1e-2 is high.
- How much Dice is lost by working at half resolution, given that nuclei are small objects.
- Whether mixed precision, recommended for speed, also keeps segmentation quality.
- Whether bilinear upsampling, with about half the parameters, is as good as transposed convolution on nuclei.

**Proposed research directions:** each hypothesis changes exactly one `train.py` option of the baseline (E0). The settings are defined in `experiments.py`.

| ID | Hypothesis | Experiments | Option changed | Supported when |
| --- | --- | --- | --- | --- |
| H1 | The baseline U-Net reaches a mean test Dice of at least 0.80. | E0 | none | E0 Dice ≥ 0.80 |
| H2 | lr 1e-5 gives a higher Dice than the code default lr 1e-2. | E0, E1, E2 | `--learning-rate 1e-2` / `1e-4` | E0 > E1, Wilcoxon p < 0.05 |
| H3 | Scale 0.5 stays within 0.02 Dice of scale 1.0 and at least halves the epoch time. | E0, E3 | `--scale 1.0` | E3 − E0 ≤ 0.02 and time × ≥ 2 |
| H4 | Mixed precision cuts epoch time by at least 25% and costs at most 0.01 Dice. | E0, E4 | `--amp` | time ≤ 0.75 × E0 and drop ≤ 0.01 |
| H5 | Bilinear upsampling stays within 0.01 Dice of transposed convolution. | E0, E5 | `--bilinear` | E0 − E5 ≤ 0.01 |

**Experimental verification methods:** every experiment is trained with 3 seeds (0, 1, 2) on the same subset split for 10 epochs. The checkpoint with the best validation Dice is scored on the same held-out test set. Each variant is compared with E0 by a Wilcoxon signed-rank test on per-image test Dice (`analyze_results.py`), and the same data is exported for JASP.

**Evaluation metrics and criteria:** test Dice is the main metric, with IoU, precision, recall and accuracy as support, and epoch time, inference time and parameters as cost. A setting is accepted when the test Dice is at least 0.80. The criteria in the table decide each hypothesis (full protocol in `docs/experiment_protocol.md`).

## Stage 3. Experimental verification of hypotheses

**Implementation of proposed methods:** no new model is needed, because every experiment is an option of the existing code. What was added to the project:

- `train.py`: `--split-dir`, `--seed`, `--run-dir`, `--save-best-only`, `--val-per-epoch`; writes `history.csv` and `train_summary.json` for every run. `--amp` was fixed (it crashed with the old `GradScaler` call). W&B is optional.
- `evaluate.py`: test-set scoring with Dice, IoU, precision, recall, accuracy and inference time, per image and on average. The validation function used during training is unchanged.
- `experiments.py`: the baseline E0 and the variants E1–E5.
- `run_experiments.py`: trains and tests every experiment and seed, and continues after a Colab disconnect.

**Experiments:** 6 settings × 3 seeds = 18 runs of 10 epochs on the subset split (1,000 training images), on a Colab T4 GPU. Every run is saved to `runs/<experiment>/seed<k>/` on Google Drive.

**Baseline comparison:** `analyze_results.py` gives each experiment's test Dice, IoU, precision and recall (mean ± SD over seeds) and epoch time, next to E0 and the earlier Dice of 0.94.

**Existing-method comparison:** we compare our results with the earlier run of the project (Dice 0.94) and with the acceptance level of 0.80. Published instance-segmentation methods (HoVer-Net, StarDist, CellViT) use other labels and metrics, so they are compared only qualitatively, in the discussion.

**Results and interpretation:** `results/summary_table.md`, `results/test_dice.png` (Dice per experiment with every seed), `results/training_curves.png`, `results/dice_vs_time.png`, plus image / ground truth / prediction panels from `predict.py`.

**Confirmation or refutation of hypotheses:** `results/hypotheses.md` marks H1–H5 as supported or not supported by the criteria of Stage 2. It goes to our advisor for feedback.

## Stage 4. Development of the research

**Analysis of experimental findings:** if Stage 3 shows that a variant beats the baseline (for example lr 1e-4, or AMP for speed), it becomes the setting of the final model. Otherwise the baseline settings are kept.

- **Final model:** the chosen settings trained on the full training split (about 16,000 images, 20 epochs) with `run_experiments.py --final`, and scored on the same test set. Its test Dice is compared with the earlier 0.94 and with the accepted 0.80.
- **Iterative improvement (optional):** more epochs, or a combination of the settings that helped. Each is again one change, tested the same way.
- **Further validation:** prediction panels (image / ground truth / prediction) on test images, and inference time per image as a first check for microscope-side use.

As stated at the start, this cycle may repeat: analysis of results → new hypotheses → experimental verification → analysis. The end point is the working NucleiScope model, with `best.pth` used by `predict.py`.

## Stage 5. Systematization and publication of results

**Systematization of results:** `analyze_results.py` gathers every run into `results/summary_table.csv` (mean ± SD over seeds) and `results/jasp_per_seed.csv` / `jasp_per_image.csv` for JASP.

**Final comparison:** the final model against the baseline settings, the earlier Dice of 0.94 and the accepted 0.80. Limitations for further work: binary masks only (touching nuclei are not separated), a possibly synthetic data source, a single stain type, and no external real-tissue test set.

**Tables and graphs:** the summary table, test Dice per experiment, training curves, Dice against training time, and prediction panels.

**Methodology and experimental documentation:** `docs/experiment_protocol.md`, the split files, `experiments.py` and each run's `config.json` record the data, settings, seeds and hardware. The code is kept in the project's Git repository with the README.

**Scientific conclusions:** an answer to the research question and a verdict, with evidence, for each of H1–H5.

**Report preparation and submission:** a course report written following standard research-writing structure (introduction, related work, data, methods, experiments, results, discussion, conclusion), reviewed by our advisor before submission. Publication is not the goal of this demonstration study.

## Project timeline

The project follows the template's dates: it starts on 8 October 2026 and the final deadline is 31 January 2027.

&#91;embedded content: research timeline · 5 stages, 8 Oct 2026 – 31 Jan 2027\]

Stage 4 runs over the New Year holidays, so its extra experiments should be queued to train on Colab while we are away.

| Stage | Period | Duration | Main activities | Expected deliverable |
| --- | --- | --- | --- | --- |
| Stage 1: Field analysis & experimental base | Oct 8 – Nov 5 | 4 weeks | Literature review, dataset audit, fixed splits, Colab environment, record the baseline (Dice 0.94), define metrics | `docs/literature_review.md`, `dataset_audit.py`, `make_splits.py`, baseline |
| Stage 2: Research hypotheses | Nov 6 – Nov 15 | 10 days | Research gaps, hypotheses H1–H5, variables, criteria, test protocol | `experiments.py`, `docs/experiment_protocol.md` |
| Stage 3: Experimental verification | Nov 16 – Dec 20 | 5 weeks | Extend `train.py` / `evaluate.py`, run 6 settings × 3 seeds, compare with E0, analyse | `runs/`, `results/` tables, figures, hypothesis verdicts, advisor feedback |
| Stage 4: Development of research | Dec 21 – Jan 15 | 3.5 weeks | Choose the final settings, train the final model on the full split, prediction panels | Final `best.pth`, final test Dice against 0.94 and 0.80 |
| Stage 5: Systematization & publication | Jan 16 – Jan 31 | 2 weeks | Final tables and figures, conclusions, course report and advisor review | Complete report ready for submission |