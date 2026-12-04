# NucleiScope: Deep-Learning Nuclei Segmentation in H&E Biopsy Histopathology for Microscope-Integrated Digital Pathology

Dec 3, 2026 · @Naol

## Research approach

**Research question:** Can a U-Net-based model trained on our 20,000-image H&E dataset segment cell nuclei accurately and quickly enough to run inside a microscope or slide-scanner workflow?

We run the methodology as a cycle: the research question and the method are developed in parallel. If the question can be answered with the data we have, we move to the next stage. If a variable cannot be measured, the data cannot be measured accurately under its operational definition, or a needed dataset is not available, we revise the research question and repeat the cycle.

The project starts from a working baseline: a PyTorch U-Net already trained on our data (512×512 RGB patches with binary nucleus masks). The plan therefore spends less time on setup and more on testing hypotheses.

## Stage 1. Analysis of the field and preparation of the experimental base

**Literature review:** We review how deep learning is used for nucleus segmentation in H&E histopathology: which datasets, architectures and evaluation protocols recent papers use, and which of them target real-time or on-device use in microscopes and slide scanners. The review ends with a short list of candidate research questions.

**Analysis of existing approaches:** We classify the reviewed methods by family:

- Classical image processing: colour thresholding, watershed, morphological operations
- Semantic segmentation CNNs: U-Net and its variants (U-Net++, Attention U-Net, lightweight encoders)
- Instance segmentation for touching nuclei: HoVer-Net, StarDist, Cellpose, Mask R-CNN
- Transformer and foundation-model approaches: ViT-based models and SAM-based models adapted to pathology

For each family we record the dataset used, the metrics reported, model size and inference speed where given.

**Selection of comparison methods:** From the review we fix the comparison methods (at least the classical watershed pipeline, our baseline U-Net and one or two published instance-segmentation models) and the metrics:

- Pixel level: Dice coefficient, IoU, precision, recall, F1
- Object level (separating touching nuclei): detection F1, Aggregated Jaccard Index (AJI), Panoptic Quality (PQ)
- Deployment: inference time per 512×512 patch, frames per second, parameter count, GPU memory

**Dataset preparation:** Our variables are the observed pixels of each H&E patch and the nucleus/background label of each pixel.

1. Select data: 20,000 RGB images (512×512 PNG) with binary masks (GIF, values 0 and 1). Confirm where the data comes from; the `seed0000.png` naming suggests GAN-generated images, which must be stated in the paper.
2. Clean data: check that every image has a matching mask with the same size, and remove empty, corrupted or duplicate pairs.
3. Construct data: create fixed train / validation / test splits (for example 70 / 15 / 15) with a fixed random seed, and add stain augmentation (colour jitter, Macenko normalisation), flips and rotations.
4. Integrate data: add public real-tissue nucleus datasets (for example MoNuSeg, PanNuke, CoNSeP) as external test sets, converting their instance labels to binary masks.
5. Format data: keep one loader for all sources, and log dataset versions with Git and Weights & Biases.

**Software and experimental environment (tentative):** Python with PyTorch and torchvision for models; NumPy, Pillow and scikit-image for pre- and post-processing; Matplotlib and pandas for figures and tables; Weights & Biases for experiment tracking; Git/GitHub for source control; Google Colab GPU (our existing notebook); JASP for statistical tests; ONNX Runtime for deployment speed tests.

**Baseline method:** Our existing U-Net (PyTorch, adapted from the open-source Pytorch-UNet repository) trained with cross-entropy plus Dice loss. We reproduce it on the fixed splits and record all metrics above. Literature sources:

- [Hugging Face Papers](https://huggingface.co/papers/)
- [Google Research](https://research.google/)
- [Nature articles](https://www.nature.com/articles)
- IEEE Xplore, Google Scholar, PubMed and arXiv, plus MICCAI and Medical Image Analysis
- The lecture materials

**Initial results:** A reproduced baseline with scores on our test split and on at least one external dataset, a literature summary table, and a finalised research question. These results form the roadmap for Stage 2.

## Stage 2. Formulation of research hypotheses

**Identification of research gaps:** We list the gaps found in Stage 1. The gaps we expect to check are:

- Few nucleus-segmentation models report both accuracy and real-time speed on hardware that can sit beside a microscope.
- Binary U-Net masks merge touching nuclei, so nucleus counts and sizes are unreliable without instance separation.
- Models trained on one lab's staining often lose accuracy on other labs' slides (stain and scanner shift).
- It is still unclear how well models trained on large synthetic H&E datasets transfer to real tissue.

**Proposed research directions (draft hypotheses, to be confirmed after Stage 1):**

| ID | Hypothesis | Variable changed | Measured by |
| --- | --- | --- | --- |
| H1 | Training on the full 20,000-image set with stain augmentation gives higher Dice and IoU than the baseline U-Net. | Training-set size, augmentation | Dice, IoU on our test split |
| H2 | Stain normalisation and augmentation reduce the accuracy drop on external real-tissue datasets. | Stain handling | Dice and AJI on MoNuSeg / PanNuke |
| H3 | Adding a boundary or distance-map output with watershed post-processing separates touching nuclei better than the binary U-Net. | Output head, post-processing | AJI, PQ, detection F1 |
| H4 | A lightweight encoder (for example MobileNet or EfficientNet) with mixed precision reaches real-time speed with only a small drop in accuracy. | Encoder, precision | Latency, FPS, Dice |

**Experimental verification methods:** Each hypothesis is tested by changing one variable at a time against the Stage 1 baseline on the same fixed splits. Each setting is run with at least 3 random seeds, and results are compared with paired statistical tests (paired t-test or Wilcoxon signed-rank in JASP).

**Evaluation metrics and criteria:** We use the Stage 1 metrics. A hypothesis is supported when the improvement is statistically significant (p < 0.05) across seeds. For H4 we also need a speed target, which we will fix from the frame rate of the target microscope camera during Stage 1.

## Stage 3. Experimental verification of hypotheses

**Implementation of proposed methods:** We add each change to the existing code as a configurable option, so every experiment runs from the same scripts (`train.py`, `evaluate.py`, `predict.py`). Planned additions:

- Stain augmentation and normalisation
- Lightweight encoders
- A boundary or distance-map output with watershed post-processing
- Object-level metrics (AJI, PQ)
- An ONNX export with a timing script

**Experiments:** We train one model per hypothesis setting on Google Colab GPU, with 3 or more seeds each, and log every run, its configuration and its checkpoint in Weights & Biases.

**Baseline comparison:** For each run we compute the Stage 1 metrics on our test split and on the external datasets, then compare against the reproduced baseline.

**Existing-method comparison:** We compare our best models with the published methods chosen in Stage 1 (for example HoVer-Net, StarDist or Cellpose). Where possible we use their released weights on the same test images; otherwise we use the scores they report on the same public dataset.

**Results and interpretation:** Results go into summary tables, Matplotlib figures and side-by-side overlays of predicted and true masks (as in our `predictions/` folder). Failure cases such as touching nuclei, faint staining and tissue folds are collected and described.

**Confirmation or refutation of hypotheses:** Each hypothesis is marked supported or not supported, based on the Stage 2 criteria. The results are sent to our advisor for review and feedback.

## Stage 4. Development of the research

**Analysis of experimental findings:** From the Stage 3 results we pick the most promising setting and plan further experiments to improve it. The following are optional:

- **Additional experiments:** for example combining the winning settings of H1–H4 into one model, or fine-tuning on a small set of real tissue images if the data turns out to be synthetic.
- **Iterative improvement:** tuning loss weights, input scale and post-processing thresholds; INT8 quantisation for speed.
- **Further comparison and validation:** cross-dataset tests on another external dataset; a speed test on the deployment hardware (a GPU or edge device attached to a microscope); if possible, a qualitative check of overlays by a pathologist.

As stated at the start of the plan, this cycle may repeat several times: analysis of results → new hypotheses → experimental verification → analysis → the next hypotheses.

## Stage 5. Systematization and publication of results

**Systematization of results:** All runs are gathered into one results table, taken from Weights & Biases, with the mean and standard deviation of each setting across seeds.

**Final comparison:** The final model is compared with the baseline and with the published methods on every test set. This section also states the limitations, for example synthetic training data, binary masks only, a single stain type and no clinical validation, as directions for future work.

**Tables and graphs:** Main results table; an accuracy-versus-speed chart (Dice against FPS for every model); bar charts for the ablations; qualitative overlay figures with success and failure cases.

**Methodology and experimental documentation:** The data splits, hyperparameters, hardware and random seeds are documented. The code, the configs and the trained weights are released in the NucleiScope GitHub repository with a README.

**Scientific conclusions:** We answer the research question and state, for each hypothesis H1–H4, whether it was supported, with the evidence.

**Manuscript preparation and submission:** We write the paper following the target venue's guidelines, a journal or conference in medical imaging or digital pathology (for example the MICCAI workshops, Journal of Pathology Informatics, or Computers in Biology and Medicine). The draft goes to our advisor for review and is revised before submission.

## Project timeline

The project follows the template's dates: it starts on 8 October 2026 and the final deadline is 31 January 2027.

&#91;embedded content: research timeline · 5 stages, 8 Oct 2026 – 31 Jan 2027\]

Stage 4 runs over the New Year holidays, so its extra experiments should be queued to train on Colab while we are away.

| Stage | Period | Duration | Main activities | Expected deliverable |
| --- | --- | --- | --- | --- |
| Stage 1: Field analysis & experimental base | Oct 8 – Nov 5 | 4 weeks | Literature review, dataset audit and splits, external datasets, environment setup, baseline reproduction, metrics defined | Literature summary, clean dataset, reproduced baseline, initial results |
| Stage 2: Research hypotheses | Nov 6 – Nov 15 | 10 days | Research-gap identification, baseline analysis, hypotheses H1–H4, test protocol | Final hypotheses and evaluation criteria |
| Stage 3: Experimental verification | Nov 16 – Dec 20 | 5 weeks | Implement augmentation, encoders, instance post-processing and ONNX export; train with 3+ seeds; compare with baseline and published methods | Experimental results, hypothesis evaluation, advisor feedback |
| Stage 4: Development of research | Dec 21 – Jan 15 | 3.5 weeks | Combine best settings, tuning and quantisation, new hypotheses if needed, cross-dataset and deployment speed tests | Final model, additional experimental evidence |
| Stage 5: Systematization & publication | Jan 16 – Jan 31 | 2 weeks | Final analysis, tables, figures, conclusions, manuscript writing and advisor review | Complete manuscript ready for submission |
