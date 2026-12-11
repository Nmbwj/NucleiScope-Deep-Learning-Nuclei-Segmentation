# Literature review

The review shows that nucleus segmentation in H&E images is a mature task with strong public benchmarks, but that the field reports almost exclusively *which method wins*, not *how sensitive a standard method is to its training settings and what accuracy is lost when compute is reduced*. That gap defines NucleiScope's hypotheses (Section 8).

## 1. Search strategy

The review is a structured narrative review, not a full systematic review: the search is documented and repeatable, screening was done by two reviewer(@Naol @Samuel).

| Item | Choice |
| --- | --- |
| Databases | IEEE Xplore, Google Scholar, PubMed, arXiv; venue lists of MICCAI, *Medical Image Analysis*, *IEEE Transactions on Medical Imaging*, *Nature Methods*; Hugging Face Papers and Google Research (course sources) |
| Core query | (nucleus OR nuclei OR nuclear) AND segmentation AND (histopathology OR H&E OR "computational pathology") |
| Factor queries | the core terms combined with: "learning rate", "input resolution" OR magnification, "mixed precision", upsampling OR "transposed convolution", "batch normalization" |
| Methodology queries | "validation metrics" segmentation; variance "machine learning benchmarks"; "equivalence test" |
| Inclusion | Peer-reviewed or widely cited preprints, 2015–2024; H&E or general microscopy nuclei; reports a method, dataset, metric or training factor relevant to our code |
| Exclusion | Non-English; 3D-only or radiology-only without transferable findings; papers without quantitative evaluation |
| Snowballing | Backward citation search from HoVer-Net \[7\], CoNIC \[12\] and Metrics Reloaded \[19\] |

Twenty-nine sources were retained (references at the end). Each was checked online for authors, venue and year.

## 2. Clinical and computational context

H&E staining colours nuclei blue-purple (haematoxylin) and cytoplasm and stroma pink (eosin). Pathologists read nuclear size, shape, chromatin and arrangement to diagnose and grade tumours; nuclear pleomorphism is one of the three scored components of the Nottingham histological grade for breast cancer \[27\], and the CoNIC organisers use it to motivate automated nuclear analysis \[12\].

Computational pathology turns this visual reading into measurement. Surveys of deep learning in medical imaging identify segmentation as the dominant task and U-Net-style networks as its workhorse \[26\]. For nuclei, segmentation is usually the first stage of a pipeline: once nuclei are delineated, counts, morphometric features and cell-type composition can be computed for a whole slide \[7\], \[12\]. CoNIC showed the downstream value directly, using models run on 1,658 colon whole-slide images to support dysplasia grading and survival analysis \[12\].

Three properties make the task hard: nuclei are small and densely packed, so neighbours touch and merge \[6\], \[7\]; their appearance varies with organ, disease and cell type \[10\]; and stain colour varies between laboratories and scanners, which degrades models trained on one source \[18\]. The first property is why instance-aware methods exist; the third is why generalisation across datasets is a recurring theme \[5\], \[13\].

## 3. Method families

Nuclear segmentation methods fall into four families, which differ mainly in how they handle touching nuclei and how much labelled data they need.

**Classical image processing.** Colour deconvolution, thresholding, morphological operations and watershed were the standard before deep learning and remain common in user-friendly tools; they need manual tuning per image set and break down on crowded or variably stained nuclei \[4\], \[13\].

**Semantic segmentation CNNs.** Fully convolutional networks \[2\] and the encoder–decoder U-Net with skip connections \[1\] predict a class for every pixel. U-Net was designed for biomedical images with few annotations and became the default baseline; nnU-Net later showed that a plain U-Net with well-chosen preprocessing and training settings beats most specialised designs across 23 public datasets \[14\]. This family outputs a nucleus/background mask, so touching nuclei merge into one object. NucleiScope belongs here.

**Instance-aware CNNs.** These add an output that separates neighbours. Kumar et al. predict a third "boundary" class \[4\]; Naylor et al. regress the distance to the nucleus border and split nuclei with watershed \[6\]; HoVer-Net regresses horizontal and vertical distances to each nucleus centre and also classifies nucleus type \[7\]; StarDist predicts a star-convex polygon per pixel \[8\]; Cellpose predicts gradient "flows" towards cell centres and was trained as a generalist across very different image types \[9\].

**Transformers and foundation models.** CellViT replaces the CNN encoder with a Vision Transformer, including encoders pre-trained with the Segment Anything Model or on large histology collections, and reports state-of-the-art results on PanNuke \[11\]. MedSAM adapts Segment Anything to medical images using more than a million image–mask pairs \[15\]. These models are much larger than U-Net and are not feasible on a free Colab GPU at our scale.

| Family | Representative work | Separates touching nuclei | Labels needed | Relative compute | Used in NucleiScope |
| --- | --- | --- | --- | --- | --- |
| Classical | Watershed pipelines \[13\] | Partly, with tuning | None | Very low | No |
| Semantic CNN | U-Net \[1\], nnU-Net \[14\] | No | Pixel masks | Low–medium | **Yes (baseline)** |
| Instance-aware CNN | Boundary class \[4\], distance map \[6\], HoVer-Net \[7\], StarDist \[8\], Cellpose \[9\] | Yes | Instance masks | Medium | Discussed only |
| Transformer / foundation | CellViT \[11\], MedSAM \[15\] | Yes (CellViT) | Instance masks or prompts | High | Discussed only |

**Training data synthesis.** Because pixel-accurate nuclear labels are expensive, several groups train on synthetic patches with generated masks: Hou et al. synthesise texture and nuclear polygons and re-weight the loss so synthetic data approximates the real distribution \[16\]; Mahmood et al. combine GAN-generated and real images \[17\].

## 4. Datasets and benchmarks

Public H&E nuclei datasets have grown from tens of images to hundreds of thousands of nuclei, and from one organ to many. NucleiScope's dataset is large in image count but has binary masks only.

| Dataset | Images | Annotated nuclei | Content | Labels | Source |
| --- | --- | --- | --- | --- | --- |
| Kumar / MoNuSeg | 30 tiles, 1000×1000 px | 21,623 | 7 organs, H&E | Instance boundaries | \[4\], \[5\] |
| TNBC (Naylor) | 50 tiles, 512×512 px | 4,022 | Breast cancer, H&E | Instance | \[6\] |
| CoNSeP | Colorectal tiles | 24,319 | Colorectal adenocarcinoma | Instance + type | \[7\] |
| PanNuke | 7,901 patches, 256×256 px, 40× | 189,744 | 19 tissues, 5 nucleus types | Instance + type | \[10\] |
| Lizard / CoNIC | Colon tissue | about half a million | Colon, 6 cell types | Instance + type | \[12\] |
| DSB 2018 | Many sets | — | Mostly fluorescence and brightfield microscopy | Instance | \[13\] |


Two lessons from the benchmarks shape the protocol. First, the MoNuSeg challenge was designed around generalisation to unseen organs and still found that methods doing well on one dataset can do poorly on another \[5\]; a single-dataset result must therefore be reported as such. Second, PanNuke's authors sampled fields randomly to reduce selection bias and argue that curated tiles overstate real-world performance \[10\].

## 5. Evaluation metrics and their pitfalls

The choice of metric decides what "better" means, and Metrics Reloaded, a consensus framework from a large international expert group, shows that common choices often fail to reflect what the domain needs \[19\].

| Metric | What it measures | Strength | Weakness for nuclei | Used by |
| --- | --- | --- | --- | --- |
| Dice (= pixel F1) | Overlap of predicted and true nucleus pixels | Standard, comparable with most papers; what our code computes | Blind to merged or split nuclei; dominated by large nuclei when pooled | \[1\], \[3\], \[14\] |
| IoU (Jaccard) | Overlap, stricter scale | Common in vision | Same information as Dice (IoU = Dice / (2 − Dice)) | \[2\] |
| Aggregated Jaccard Index (AJI) | Instance-matched overlap, penalising merges and splits | Designed for nuclei | Needs instance labels; unstable with many small objects | \[4\], \[5\] |
| Panoptic Quality (PQ) | Detection quality × segmentation quality per instance | Separates detection from delineation | Needs instance labels | \[7\], \[10\], \[11\] |

Three points follow for NucleiScope:

- **Dice is a valid primary metric for a semantic task, but not for counting.** Our masks are binary, so Dice is the appropriate measure of what the model is trained to do. It cannot support claims about nucleus counts or sizes; those would need AJI or PQ and instance labels \[19\].
- **How Dice is averaged matters.** The code averages Dice over validation batches with background excluded. Per-image averaging and pixel pooling give different numbers, so the averaging rule must be stated with every result \[19\].
- **Report spread, not just a mean.** Metric values vary between images and between runs; Metrics Reloaded recommends reporting variability alongside the point estimate \[19\].

## 6. Training factors studied in this project

nnU-Net's main finding is that, for a fixed U-Net, the training and preprocessing configuration matters more than architectural novelty \[14\]. The four factors below are the ones our code exposes; for each, the literature gives a direction of effect but not a measurement for H&E nuclei.

**Learning rate (H2).** The learning rate is widely regarded as the single most important hyperparameter of gradient-based training \[29\]. Our code uses RMSprop with momentum 0.999 and a default learning rate of 1e-5, the earlier NucleiScope run used 1e-5. A ReduceLROnPlateau scheduler lowers the rate when validation Dice stalls, which can partly rescue a too-high starting value. How much accuracy the default costs on nuclei is not reported in the literature reviewed.

**Input resolution (H3).** The `--scale` option resizes each patch before training; scale 0.5 keeps a quarter of the pixels and so cuts computation roughly four-fold. Nuclei are small objects (PanNuke patches are captured at 40×, 0.25 µm per pixel \[10\]), and Metrics Reloaded warns that small structures are where overlap metrics and models are most fragile \[19\]. Downsampling therefore trades boundary detail against speed, and the size of that trade-off for nuclei is an empirical question.

**Mixed precision (H4).** Mixed-precision training stores weights, activations and gradients in 16-bit floats while keeping a 32-bit master copy of the weights and scaling the loss to avoid gradient underflow; across many networks it matched full-precision accuracy while halving memory traffic \[20\]. The speed gain depends on hardware with fast half-precision units. Whether accuracy is preserved for a small-batch U-Net on nuclei is assumed in practice but rarely checked.

**Upsampling method (H5).** U-Net's original decoder uses learned "up-convolutions" (transposed convolutions) \[1\]. Transposed convolutions can produce checkerboard artifacts, and resize-then-convolve upsampling avoids them \[21\]. In our code the bilinear option also halves the decoder's channel widths, reducing the model from about 31.0 M to about 17.3 M parameters, so H5 tests a smaller model as much as a different upsampling operator.

**A held-variable factor: variable batchsize, modfiying kernel with batch normalisation.** The U-Net uses batch normalisation \[28\], whose statistics become noisy at small batch sizes; Wu and He show ImageNet error rising sharply as the batch shrinks towards 2 \[22\]. All NucleiScope conditions use batch different, but with controlled experment this does not bias the comparisons, but it may increase absolute accuracy and is a candidate for future work.

## 7. Reproducibility and statistical evaluation

**Single runs are not evidence.** Bouthillier et al. modelled the whole benchmarking process and found that data sampling, weight initialisation and hyperparameter choices each shift results enough to change which method appears better; they recommend multiple trials that randomise these sources of variation \[23\]. For NucleiScope, whose training is seeded, this means repeating every experment condition can be done to verfiy improvement.

**Absence of a significant difference is not equivalence.** Three of our five hypotheses claim that a cheaper setting is *not meaningfully worse*. A standard t-test cannot support that claim: a non-significant result may simply reflect too few runs. Lakens recommends the two one-sided tests (TOST) procedure, in which a smallest effect size of interest is fixed in advance and the test rejects effects larger than it \[24\]. A one-sided version of the same test is a non-inferiority test, which is what H3–H5 require. TOST is available in point-and-click form in JASP and in the TOSTER module for jamovi.

**Validation hygiene.** Choosing a checkpoint or tuning settings on the same images that report the final score inflates the score; Metrics Reloaded recommends a test set untouched by any development decision \[19\]. nnU-Net's authors make the same point about how much configuration choices, often tuned on validation data, drive reported results \[14\].

**Dataset documentation.** Gebru et al. propose that every dataset ship with a datasheet covering motivation, composition, collection, preprocessing, uses and limitations \[25\]. NucleiScope adopts this format (Tab 4).

## 8. Synthesis: research gaps and hypotheses

The literature establishes what works best on public benchmarks, but leaves four practical questions open for a developer who has a standard U-Net, one dataset and limited compute.

| Gap in the literature | Evidence | Hypothesis |
| --- | --- | --- |
| A reproducible, variance-aware baseline for a plain U-Net; the earlier 0.92 is a single run | \[14\], \[23\] | **H1** — the baseline reaches Dice ≥ 0.80 |
| The learning-rate sensitivity of RMSprop-trained U-Nets on nuclei is high | \[29\], code inspection | **H2** — lr 1e-5 outperforms lr 1e-2 |
| The accuracy cost of halving input resolution for small objects like nuclei is not quantified | \[10\], \[19\] | **H3** — scale 0.5 is non-inferior to scale 1.0 within 0.02 Dice and at least halves epoch time |
| Mixed precision is assumed accuracy-neutral, but this is rarely verified for small-batch segmentation | \[20\], \[22\] | **H4** — AMP cuts epoch time by ≥ 25% and is non-inferior within 0.01 Dice |
| Lighter bilinear decoders avoid checkerboard artifacts and halve parameters, but their effect on nuclei Dice is not measured | \[1\], \[21\] | **H5** — bilinear upsampling is non-inferior within 0.01 Dice |

Together these answer the research question in the proposal: how good the baseline is, which setting matters for accuracy, and which settings can be relaxed to save compute. Instance separation, stain robustness and external validation are the natural next gaps \[6\]–\[9\], \[18\], but they need labels or code that this project does not have.

## References

1. Ronneberger, O., Fischer, P., Brox, T. (2015). [U-Net: Convolutional networks for biomedical image segmentation](https://arxiv.org/abs/1505.04597). *MICCAI 2015*, LNCS 9351, 234–241.
2. Long, J., Shelhamer, E., Darrell, T. (2015). [Fully convolutional networks for semantic segmentation](https://arxiv.org/abs/1411.4038). *CVPR 2015*, 3431–3440.
3. Milletari, F., Navab, N., Ahmadi, S.-A. (2016). [V-Net: Fully convolutional neural networks for volumetric medical image segmentation](https://arxiv.org/abs/1606.04797). *3DV 2016*.
4. Kumar, N., Verma, R., Sharma, S., Bhargava, S., Vahadane, A., Sethi, A. (2017). [A dataset and a technique for generalized nuclear segmentation for computational pathology](https://doi.org/10.1109/TMI.2017.2677499). *IEEE Trans. Med. Imaging* 36(7), 1550–1560.
5. Kumar, N., et al. (2020). [A multi-organ nucleus segmentation challenge](https://doi.org/10.1109/TMI.2019.2947628). *IEEE Trans. Med. Imaging* 39(5), 1380–1391.
6. Naylor, P., Laé, M., Reyal, F., Walter, T. (2019). [Segmentation of nuclei in histopathology images by deep regression of the distance map](https://doi.org/10.1109/TMI.2018.2865709). *IEEE Trans. Med. Imaging* 38(2), 448–459.
7. Graham, S., Vu, Q. D., Raza, S. E. A., Azam, A., Tsang, Y. W., Kwak, J. T., Rajpoot, N. (2019). [HoVer-Net: Simultaneous segmentation and classification of nuclei in multi-tissue histology images](https://doi.org/10.1016/j.media.2019.101563). *Medical Image Analysis* 58, 101563.
8. Schmidt, U., Weigert, M., Broaddus, C., Myers, G. (2018). [Cell detection with star-convex polygons](https://doi.org/10.1007/978-3-030-00934-2_30). *MICCAI 2018*, 265–273.
9. Stringer, C., Wang, T., Michaelos, M., Pachitariu, M. (2021). [Cellpose: a generalist algorithm for cellular segmentation](https://doi.org/10.1038/s41592-020-01018-x). *Nature Methods* 18, 100–106.
10. Gamper, J., Koohbanani, N. A., et al. (2020). [PanNuke dataset extension, insights and baselines](https://arxiv.org/abs/2003.10778). arXiv:2003.10778 (first presented at ECDP 2019).
11. Hörst, F., Rempe, M., Heine, L., et al. (2024). [CellViT: Vision Transformers for precise cell segmentation and classification](https://arxiv.org/abs/2306.15350). *Medical Image Analysis* 94, 103143.
12. Graham, S., Vu, Q. D., Jahanifar, M., et al. (2024). [CoNIC Challenge: Pushing the frontiers of nuclear detection, segmentation, classification and counting](https://doi.org/10.1016/j.media.2023.103047). *Medical Image Analysis* 92, 103047.
13. Caicedo, J. C., et al. (2019). [Nucleus segmentation across imaging experiments: the 2018 Data Science Bowl](https://doi.org/10.1038/s41592-019-0612-7). *Nature Methods* 16, 1247–1253.
14. Isensee, F., Jaeger, P. F., Kohl, S. A. A., Petersen, J., Maier-Hein, K. H. (2021). [nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation](https://doi.org/10.1038/s41592-020-01008-z). *Nature Methods* 18, 203–211.
15. Ma, J., He, Y., Li, F., Han, L., You, C., Wang, B. (2024). [Segment anything in medical images](https://doi.org/10.1038/s41467-024-44824-z). *Nature Communications* 15, 654.
16. Hou, L., Agarwal, A., Samaras, D., Kurc, T. M., Gupta, R. R., Saltz, J. H. (2019). [Robust histopathology image analysis: to label or to synthesize?](https://doi.org/10.1109/CVPR.2019.00873) *CVPR 2019*.
17. Mahmood, F., et al. (2020). [Deep adversarial training for multi-organ nuclei segmentation in histopathology images](https://doi.org/10.1109/TMI.2019.2927182). *IEEE Trans. Med. Imaging* 39(11), 3257–3267.
18. Tellez, D., Litjens, G., Bándi, P., et al. (2019). [Quantifying the effects of data augmentation and stain color normalization in convolutional neural networks for computational pathology](https://arxiv.org/abs/1902.06543). *Medical Image Analysis* 58, 101544.
19. Maier-Hein, L., Reinke, A., et al. (2024). [Metrics reloaded: recommendations for image analysis validation](https://doi.org/10.1038/s41592-023-02151-z). *Nature Methods* 21(2), 195–212.
20. Micikevicius, P., Narang, S., et al. (2018). [Mixed precision training](https://arxiv.org/abs/1710.03740). *ICLR 2018*.
21. Odena, A., Dumoulin, V., Olah, C. (2016). [Deconvolution and checkerboard artifacts](https://distill.pub/2016/deconv-checkerboard/). *Distill*. doi:10.23915/distill.00003.
22. Wu, Y., He, K. (2018). [Group normalization](https://openaccess.thecvf.com/content_ECCV_2018/html/Yuxin_Wu_Group_Normalization_ECCV_2018_paper.html). *ECCV 2018*, 3–19.
23. Bouthillier, X., Delaunay, P., et al. (2021). [Accounting for variance in machine learning benchmarks](https://proceedings.mlsys.org/paper_files/paper/2021/hash/0184b0cd3cfb185989f858a1d9f5c1eb-Abstract.html). *Proceedings of MLSys* 3.
24. Lakens, D. (2017). [Equivalence tests: a practical primer for t tests, correlations, and meta-analyses](https://doi.org/10.1177/1948550617697177). *Social Psychological and Personality Science* 8(4), 355–362.
25. Gebru, T., Morgenstern, J., Vecchione, B., Vaughan, J. W., Wallach, H., Daumé III, H., Crawford, K. (2021). [Datasheets for datasets](https://doi.org/10.1145/3458723). *Communications of the ACM* 64(12), 86–92.
26. Litjens, G., Kooi, T., Bejnordi, B. E., et al. (2017). [A survey on deep learning in medical image analysis](https://arxiv.org/abs/1702.05747). *Medical Image Analysis* 42, 60–88.
27. Elston, C. W., Ellis, I. O. (1991). Pathological prognostic factors in breast cancer. I. The value of histological grade in breast cancer: experience from a large study with long-term follow-up. *Histopathology* 19(5), 403–410.
28. Ioffe, S., Szegedy, C. (2015). [Batch normalization: accelerating deep network training by reducing internal covariate shift](https://arxiv.org/abs/1502.03167). *ICML 2015*.
29. Bengio, Y. (2012). [Practical recommendations for gradient-based training of deep architectures](https://arxiv.org/abs/1206.5533). In *Neural Networks: Tricks of the Trade*, 2nd ed., LNCS 7700, 437–478.
