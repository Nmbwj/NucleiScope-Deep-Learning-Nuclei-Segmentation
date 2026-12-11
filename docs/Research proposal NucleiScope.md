# NucleiScope — R&D Research Dossier

Dec 4, 2026 · @Samuel

## Summary

NucleiScope is an R&D project that develops and validates a U-Net model that segments every cell nucleus in 512×512 H&E-stained tissue patches, as the measurement layer for microscope-integrated and digital-pathology tools. An earlier implementation reached a validation Dice of 0.92. This project turns that single result into **evidence**: a controlled study of which training settings drive accuracy and which reduce compute without losing it, followed by one final model scored once on a held-out test set.

The intended contribution is not a new architecture. It is a documented, reproducible baseline with known sensitivity to its key settings, and an accuracy–cost profile that tells a developer which configuration to deploy next to a microscope. All experiments use the project's code scheme (`train.py`, `evaluate.py`, `predict.py`, the Colab notebook); no new software is written.

The four tabs of this dossier are: this proposal, the Literature review (references \[1\]–\[29\] cited throughout), the Experimental protocol and statistical analysis plan, and the Dataset datasheet.

## Background and motivation

**Nuclei are the pathologist's primary unit of evidence.** Nuclear size, shape, chromatin texture and crowding underpin cancer grading; nuclear pleomorphism, for example, is one of the three components of the Nottingham grade for breast cancer \[27\]. Assessing them by eye is slow and varies between observers, which is why nuclear segmentation is treated as the first step of most computational-pathology pipelines \[7\], \[12\], \[26\].

**Digital pathology moves the measurement onto the image.** Whole-slide scanners and camera-equipped microscopes produce images in which a single slide holds tens of thousands of nuclei \[7\]. A segmentation model turns those pixels into countable objects, from which morphometric features, cell density and downstream biomarkers can be computed. Large challenges have shown that this is feasible across organs and labs, but also that models trained on one source often degrade on another \[5\], \[13\], \[18\].

**Why a microscope-side model needs an accuracy–cost profile.** Running segmentation beside a microscope, rather than on a server after scanning, puts hard limits on memory and latency. Halving input resolution, using mixed precision and using lighter decoders all reduce cost, but the literature rarely reports how much accuracy each one costs for nuclei specifically (Literature review, Section 8). NucleiScope measures exactly that, on one dataset, with predefined tolerances.

**Why now.** The earlier 0.92 Dice came from Not using research methodology.so it cannot be compared with anything. Variance between identical training runs is known to be large enough to reverse conclusions \[23\]. Before any extension (instance separation, stain robustness, deployment), the project needs a baseline whose variability and sensitivities are measured.

## Research questions and objectives

**Main question:** how accurately does a standard U-Net segment nuclei in our H&E patches, and which training settings change its accuracy or its computational cost?

| ID | Research question | Hypothesis tested |
| --- | --- | --- |
| RQ1 | Does the baseline U-Net reach the acceptance level of Dice 0.80, and how variable is it across repeated runs? | H1 |
| RQ2 | How sensitive is accuracy to the learning rate of the RMSprop optimiser used by the code? | H2 |
| RQ3 | Which cost-reducing settings (half input resolution, mixed precision, bilinear upsampling) keep accuracy within a predefined tolerance, and how much cost do they save? | H3, H4, H5 |

**Objectives**

1. Establish a reproducible baseline: fixed data partitions, recorded settings.
2. Quantify the effect of each of four training settings on Dice, using one-factor-at-a-time comparisons against the baseline with repeated runs.
3. Test the three cost-reducing settings as **non-inferiority** questions with tolerances fixed before the experiments (Experimental protocol, Section 2).
4. Train one final model with the best-supported settings and report its Dice once, on a test set never used for any decision.
5. Document data, methods and results so that another student could repeat the study from this dossier alone.

## Scope and R&D deliverables

The project sits at proof-of-concept level: a validated model and a characterised configuration on one dataset, not a clinical tool.

| In scope | Out of scope (future work) |
| --- | --- |
| Semantic (pixel-level) nucleus vs. background segmentation | Separating touching nuclei into instances (needs instance labels and methods such as \[6\]–\[9\]) |
| Four training settings already exposed by `train.py` | New architectures, encoders or loss functions |
| Accuracy (Dice) and cost (time per epoch, parameters) | Clinical validation, pathologist reader studies, regulatory work |
| One dataset of 20,000 patches with fixed partitions | External test sets from other labs or scanners (recommended next step, \[4\], \[10\]) |
| Manual execution and analysis (Colab, spreadsheet, JASP) | New automation scripts |

**Deliverables**

| Deliverable | Form | Stage |
| --- | --- | --- |
| Literature review with research gaps | Tab 2 of this dossier | 1 |
| Dataset datasheet | Tab 4 of this dossier | 1 |
| Pre-registered protocol and analysis plan | Tab 3 of this dossier | 2 |
| Run logs and filled results tables (18 runs) | Raw output files on Drive + tables in Tab 3 | 3 |
| Hypothesis verdicts with effect sizes and confidence intervals | JASP output + Tab 3 | 3 |
| Final model checkpoint and its test Dice | `final/best.pth` + report | 4 |
| Course report | Document following the research-writing structure | 5 |

## Methodology

The study follows the course's five-stage cycle, in which the question and the method are refined together: if a variable cannot be measured with the available code or data, the question is revised and the cycle repeats.

| Stage | What is done in NucleiScope | Evidence produced |
| --- | --- | --- |
| 1. Field analysis and experimental base | Structured literature search; method, dataset and metric review; dataset audit and fixed partitions; record the environment (Colab T4, PyTorch); define the baseline E0 | Literature review, datasheet, partition lists |
| 2. Hypotheses | Derive gaps from the review; state H1–H5 with null and alternative hypotheses, tolerances, tests and α before any run | Protocol (Tab 3) |
| 3. Experimental verification | 6 conditions × 3 repeats, randomised run order, identical validation images; manual logging of Dice and timing | Results log, JASP analysis, verdicts |
| 4. Development | Combine the supported settings; train the final model on 18,000 pairs; one held-out test evaluation; qualitative panels | Final checkpoint, test Dice |
| 5. Systematisation | Tables and figures, limitations, conclusions per hypothesis, report | Course report |

**Design choices and their justification**

- **One factor at a time against a fixed baseline.** Each condition changes exactly one `train.py` option, so a difference can be attributed to that option. A full factorial design would also reveal interactions but needs 2⁴ = 16 conditions, which the Colab GPU budget does not allow.

- **Superiority and non-inferiority are tested differently.** "Setting A is better" (H2) needs a superiority test; "setting B is cheaper and not meaningfully worse" (H3–H5) needs a non-inferiority or equivalence test with a tolerance fixed in advance. A non-significant difference is not evidence of no difference \[24\].
- **Separate data for decisions and for the final claim.** Settings are compared on validation images; the final model is scored once on a test block that no decision has touched \[19\].
- **Tools:** Google Colab (T4 GPU) for training, Google Sheets or Excel for the results log, JASP for statistics, Git for the code.

## Timeline and milestones

The project runs from 8 October 2026 to 31 January 2027. As of 4 December 2026 it is in Stage 3: the code fixes are in place and the experiment runs are next.

| Stage | Period | Milestone (gate to next stage) | Status |
| --- | --- | --- | --- |
| 1. Field analysis and experimental base | 8 Oct – 5 Nov | Review complete; partitions frozen; environment recorded | Done |
| 2. Hypotheses | 6 – 15 Nov | Protocol fixed before the first experiment run | Done (revised 4 Dec) |
| 3. Experimental verification | 16 Nov – 20 Dec | All 18 runs logged; verdicts H1–H5; advisor review | In progress |
| 4. Development | 21 Dec – 15 Jan | Final model trained; single test evaluation | Planned |
| 5. Systematisation | 16 – 31 Jan | Report submitted after advisor review | Planned |

Stage 4 falls over the New Year holidays, so the final training run should be started before the break and saved to Drive after every epoch, which `train.py` already does.

## Risks and mitigations

| Risk | Likelihood | Impact | Mitigation |
| --- | --- | --- | --- |
| Colab GPU quota runs out before 18 runs finish | High | Incomplete comparisons | Run repeat 1 of all six conditions first; checkpoints saved to Drive each epoch; use off-peak hours |
| E3 (full resolution) runs out of GPU memory at batch size 2 | Medium | H3 accuracy part untestable | Record out-of-memory as a cost result; optionally rerun at batch 1 and report the deviation |
| Different GPU types across sessions | Low | Timing comparisons biased | Record the GPU name for every run; compare times only within one GPU type |
| Optimistic bias from choosing epochs on validation data | Certain | Validation Dice overstates performance | Final claim made only on the untouched test block |
| Checkpoints overwritten between runs | Medium | Lost evidence | Rename the checkpoint folder after every run (protocol Section 3) |

## Expected outcomes and limitations

**Expected outcomes**

- A baseline Dice with 0.92.
- A ranked view of the four settings by their effect on Dice and on training time, each with a confidence interval.
- A recommended configuration for compute-constrained, microscope-side use, justified by non-inferiority evidence rather than by a single comparison.
- A final model whose test Dice can be compared with the 0.80 acceptance level.

**Known limitations**

- **Semantic, not instance, segmentation.** Dice rewards correct pixels but does not check whether touching nuclei are separated, which matters for counting and morphometry \[5\], \[19\]. Instance metrics such as AJI or PQ cannot be computed with the current code.
- **Small number of repeats.** Three runs per condition give wide confidence intervals; the protocol treats underpowered results as inconclusive.
- **One factor at a time.** Interactions between settings (for example AMP at full resolution) are not estimated.
