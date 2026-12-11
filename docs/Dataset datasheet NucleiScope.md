---
title: "NucleiScope — Dataset datasheet"
---

This datasheet follows the structure proposed by Gebru et al. (Literature review \[25\]). The dataset is identified as **SNOW (Synthetic Nuclei and annOtation Wizard)**, published by Ding et al. (2023) \[D1\]. Where this datasheet gives a fact about the dataset, it comes from that paper; 

## 1. Motivation

- **Purpose in this project:** training and evaluating models that separate cell nuclei from background in H&E-stained tissue images, as the measurement layer of the NucleiScope project.
- **Purpose stated by the creators:** to provide a large, annotation-ready pathology dataset for nucleus segmentation without the privacy and manual-annotation costs of real slides, built with an off-the-shelf image generator and an off-the-shelf nuclei annotator \[D1\].
- **Creators:** Kexin Ding, Mu Zhou, He Wang, Olivier Gevaert, Dimitris Metaxas and Shaoting Zhang (University of North Carolina at Charlotte, Sensebrain Research, Stanford University, Rutgers University and Shanghai AI Laboratory) \[D1\].
- **Licence:** CC-BY; reuse requires attribution to \[D1\].

## 2. Composition

| Property | Value |
| --- | --- |
| Instances | 20,000 image–mask pairs (the full SNOW release, which reports 1,448,522 annotated nuclei in total, about 72 per tile) \[D1\] |
| Image format | PNG, RGB, 512×512 px |
| Mask format (project) | GIF, single channel, same size as the image, values 0 (background) and 1 (nucleus) |
| Mask format (original release) | MATLAB `.mat` files, with `json` and `overlay` folders alongside, in four archives (`mask_0_5000`, `mask_5001_10k`, `mask_10k_15k`, `mask_15k_20k`) \[D1\] |
| File naming | `seed<N>.png` and `seed<N>mask.gif`, where N runs without zero-padding above 9999 (e.g. `seed0007`, `seed16102`). The `seed<N>` pattern is the default output name of the StyleGAN2-ADA generation script, so N is the random seed that produced the image |
| Label type | Binary semantic mask in the project; individual nuclei are not identified |
| Content | Synthetic H&E breast tissue: blue-purple nuclei on pink stroma |
| Sample statistics (26 pairs audited) | All pairs valid and 512×512; nuclei cover about 19.5% of pixels; about 59 connected nucleus regions per patch. This is below the release average of about 72 nuclei per tile, which is expected because binary masks merge touching nuclei |
| Organ and disease | Breast; breast carcinoma (generator trained on BreCaHAD) \[D1, D2\] |
| Magnification and pixel size | Generator trained on 512×512 crops of 40× BreCaHAD tiles \[D1\]; physical pixel size is not reported for the synthetic images |
| Patient or slide identifiers | None. The images are generated and correspond to no patient or slide |

## 3. Collection and labelling

**Images are synthetic.** No image in the dataset was scanned from a slide. Ding et al. trained a StyleGAN2-ADA generator \[D3\] from scratch on BreCaHAD \[D2\], a public set of 162 breast cancer tiles (1,360×1,024 px, 40× magnification), cropped into 512×512 patches. Training used batch size 64, Adam with learning rate 2.5×10<sup>-3</sup>, and adaptive discriminator augmentation. The reported average FID of the synthetic images is 16.82 \[D1\]. The paper does not state the truncation value or whether generated images were filtered.

**Masks are machine-generated.** No human drew the masks. Each synthetic image was labelled by HoVer-Net \[D4\] with weights pre-trained on PanNuke \[D5\]. The annotator's reported accuracy on real data is Dice 84.72 / IoU 73.21 on PanNuke and Dice 81.61 / IoU 69.83 on TNBC \[D1\]; the masks therefore carry label noise of roughly that size. The paper reports visual inspection of image quality but no pathologist review of images or masks.

**Creators' validation.** U-Nets (ResNet34, DenseNet121 and Xception encoders) trained on the 20,000 SNOW tiles and tested on the real TNBC dataset reached Dice 80.25 ± 0.12 (ResNet34, supervised), compared with 76.77 ± 1.76 when trained on 7,901 real images \[D1\]. Synthetic nuclei data is an established research practice (Literature review \[16\], \[17\]), but results on this dataset support claims about real tissue only after testing on real images.


## 4. Preprocessing in this project

No offline preprocessing. At load time, `utils/data_loading.py` resizes each image (bicubic) and mask (nearest neighbour) by the `--scale` factor, divides image values by 255, and maps mask values to class indices. The mask scan at start-up confirmed the values {0, 1} on all 20,000 masks.

## 5. Partitions

The partitions are defined by the number N in the file name and fixed before any experiment. Each set must contain exactly 2,000 or 18,000 pairs; check the counts after copying. Because N is a generator seed, the partitions are independent random draws from the same generator, not separate patients or slides.

| Set | Files (by N) | Pairs | Use |
| --- | --- | --- | --- |
| Experiment subset | N = 0 – 1,999 | 20,000 | All 6 hypothesis runs; `train.py` splits it into 1,800 training and 200 validation patches with `random_split(..., seed 0)`, so the 200 validation patches are identical in every run |
| Final training set | N = 0 – 17,999 | 18,000 | Final model; `train.py` holds out 10% (1,800) for validation |
| Test block | N = 18,000 – 19,999 | 2,000 | Scored once, by the final model only |

The experiment subset is part of the final training set; the test block overlaps with nothing. If the N values do not run from 0 to 19,999, record the actual ranges here before copying.

## 6. Intended and inappropriate uses

- **Intended:** research on semantic nucleus segmentation; comparing training settings; teaching; pre-training before fine-tuning on real data.
- **Not appropriate without further validation:** clinical decisions; nucleus counting or morphometry (binary masks merge touching nuclei, and masks are model output rather than ground truth); claims about organs other than breast, about specific labs or scanners, or about real-tissue performance without a real test set.

## 7. Distribution and maintenance

- **Original source:** Zenodo, DOI 10.5281/zenodo.6633721; code at github.com/Cassie07/SNOW-Dataset; maintained by the creators \[D1\].
- **Project :** stored on the project owner's Google Drive (`Biopsy/src/data`, images zipped as `imgs.zip`); 26 sample pairs are kept in the project repository.
- **Sharing:** the CC-BY licence allows sharing with the course and publication of the samples, provided \[D1\] is cited and changes (such as the mask conversion) are stated.

## 8. Known limitations

- Synthetic images: a domain gap to real scanned slides is expected; the generator learned from only 162 real tiles, so tissue and stain variety is narrow.
- Machine-generated masks: label noise from HoVer-Net, with no human review; a model that matches these masks may learn HoVer-Net's errors.
- Binary masks only in the project copy: no instance or cell-type labels, so AJI and PQ cannot be computed.
- Breast carcinoma only; behaviour on other organs is untested \[D1\].
- Single patch size; behaviour on whole-slide tiles of other sizes is untested.

## References for this datasheet

\[D1\] Ding, K., Zhou, M., Wang, H., Gevaert, O., Metaxas, D., & Zhang, S. (2023). A large-scale synthetic pathological dataset for deep learning-enabled segmentation of breast cancer. *Scientific Data*, 10(1), 231. https://doi.org/10.1038/s41597-023-02125-y. Dataset: https://doi.org/10.5281/zenodo.6633721

\[D2\] Aksac, A., Demetrick, D. J., Ozyer, T., & Alhajj, R. (2019). BreCaHAD: a dataset for breast cancer histopathological annotation and diagnosis. *BMC Research Notes*, 12, 82.

\[D3\] Karras, T., Aittala, M., Hellsten, J., Laine, S., Lehtinen, J., & Aila, T. (2020). Training generative adversarial networks with limited data. *NeurIPS 2020*.

\[D4\] Graham, S., Vu, Q. D., Raza, S. E. A., et al. (2019). HoVer-Net: Simultaneous segmentation and classification of nuclei in multi-tissue histology images. *Medical Image Analysis*, 58, 101563.

\[D5\] Gamper, J., Koohbanani, N. A., Benet, K., Khuram, A., & Rajpoot, N. (2019). PanNuke: an open pan-cancer histology dataset for nuclei instance segmentation and classification. *European Congress on Digital Pathology*, 11–19.
