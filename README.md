> **Data Availability:** The microscopy image dataset is publicly available in the BioImage Archive.
>
> - **Dataset:** [BioImage Archive — S-BIAD4602](https://www.ebi.ac.uk/biostudies/bioimages/studies/S-BIAD4602)
> - **DOI:** [10.6019/S-BIAD4602](https://doi.org/10.6019/S-BIAD4602)


# Bosmina XAI: Expert-Grounded Grad-CAM Analysis

Research notebook for fine-grained zooplankton classification, visual explainability, and exploratory saliency-guided representation learning.

Associated manuscript:

**Explaining Intraspecific Morphological Variation in *Bosmina longirostris*: Expert-Grounded Grad-CAM Analysis of Geographic and Ontogenetic Differences**

Valeriya Kirova, Vitaliia Rubleva, Aleksei Burlakov, Vladimir Valiev, and Petr Garibian.

## Research Overview

This study investigates explainable deep learning for fine-grained intraspecific morphological classification of freshwater zooplankton. We use microscopy images of the *Bosmina longirostris* morphological complex to examine geographic and ontogenetic variation within a visually similar group of organisms.

The central research question is whether a neural classifier can distinguish these groups using visual evidence that corresponds to morphological structures recognized by taxonomic experts.

We combine ResNet-18 classification, layer-wise Grad-CAM visualization, and an expert-grounded, semi-quantitative assessment of the biological plausibility of saliency maps. The focus is biological interpretation rather than benchmarking alternative XAI methods.

## Notebook Overview

The Jupyter notebook contains a configurable PyTorch experimental pipeline that extends beyond the Grad-CAM analysis described in the manuscript. It includes:

- Dataset profiling, class-wise splitting, optional perceptual-hash duplicate filtering, image caching, and configurable augmentation.
- ImageNet-pretrained ResNet-18, a compact VGG-like CNN (`cnn5`), and custom CNN architectures with optional channel and spatial attention (`cnn8`, `cbam`).
- Standard supervised classification, supervised contrastive learning (SupCon), and an experimental saliency-guided SupCon workflow for the compact CNN.
- Layer-wise Grad-CAM, Abs-CAM and Ablation-CAM, plus RISE-style explanations with binary, Gaussian and approximate Perlin-like masks.
- Insertion/deletion curves and AUC scores, confusion matrices, training curves, saliency dashboards and cross-experiment comparisons.

The additional models, explanation methods and contrastive-learning experiments are exploratory code capabilities, not methods or validated results reported in the associated manuscript.

## Study Dataset

The original dataset comprises 165 reference microscopy images of individual *Bosmina longirostris* specimens. Each specimen was photographed in a standardized lateral orientation using an Olympus CX41 microscope.

The four classes are defined by geographic origin and developmental stage:

| Class | Augmented training images | Augmented validation images |
| --- | ---: | ---: |
| European adult | 381 | 87 |
| European juvenile | 182 | 57 |
| Sakhalin adult | 328 | 77 |
| Sakhalin juvenile | 146 | 41 |
| **Total** | **1,037** | **262** |

Controlled augmentation expanded the dataset to 1,299 images using slight scaling, reflections, and in-plane rotations. The original specimens were split before augmentation, ensuring that augmented versions of the same individual could not occur in both training and validation subsets.

The augmented images are not independent biological specimens.

## Manuscript Methodology

### Classification

ResNet-18 was initialized with ImageNet-pretrained weights and fine-tuned for the four-class classification task.

| Parameter | Value |
| --- | --- |
| Architecture | ResNet-18 |
| Input size | 224 × 224 pixels |
| Normalization | ImageNet mean and standard deviation |
| Split | 80/20, specimen-wise |
| Epochs | 30 |
| Batch size | 8 |
| Optimizer | Adam |
| Learning rate | 0.0005 |
| Loss function | Cross-entropy |
| Random seed | 42 |
| Checkpoint selection | Best validation accuracy |

### Layer-wise Grad-CAM

Grad-CAM saliency maps were generated for all four convolutional stages of ResNet-18 (`layer1`–`layer4`). This allows visual evidence to be examined at different levels of feature abstraction, from local contours and textures to more global shape representations.

### Expert-grounded evaluation

An expert taxonomist assessed the combined Grad-CAM maps from `layer1`–`layer3` for 80 unique biological specimens selected from correctly classified, high-confidence training and validation examples. The assessment considered anatomical structures such as:

- Antenna I / rostrum
- Mucro
- Dorsal and ventral valve contours
- Posterior valve region
- Brood chamber

Saliency maps were assigned to one of three categories:

| Category | Description |
| --- | --- |
| Informative | Highlights relevant diagnostic morphological structures without substantial irrelevant activation. |
| Partially informative | Highlights some relevant structures or combines relevant features with non-diagnostic internal structures. |
| Non-informative | Predominantly highlights non-diagnostic structures, background, or artifacts. |

`layer4` was visualized but excluded from expert scoring because its broad receptive field limits the localization of individual diagnostic structures.

## Manuscript Results

### Classification performance

| Class | Validation support | F1-score |
| --- | ---: | ---: |
| European adult | 87 | 0.83 |
| European juvenile | 57 | 0.79 |
| Sakhalin adult | 77 | 0.87 |
| Sakhalin juvenile | 41 | 0.77 |

Most classification errors occurred between adult and juvenile specimens within the same geographic group.

### Explainability findings

- Intermediate-layer Grad-CAM maps, particularly `layer3`, highlighted anatomically interpretable structures such as the rostrum, mucro, and valve contours.
- Most audited specimens were rated informative or partially informative in both training and validation subsets.
- Non-informative explanations were observed only in adult classes in the audited sample. These maps often highlighted eggs or embryos rather than diagnostic external morphology.
- Juvenile specimens showed more biologically plausible explanations despite lower classification F1-scores.

The findings provide preliminary evidence that Grad-CAM can highlight expert-recognized morphological structures in small-data, fine-grained biological classification. Biological plausibility does not establish causal faithfulness of the explanations.

## Running the Notebook

The notebook was developed for Kaggle using Python 3.11 and PyTorch. A CUDA-enabled GPU is recommended for the perturbation-based explanation methods.

### Dependencies

```bash
pip install torch torchvision numpy pandas matplotlib opencv-python pillow scipy scikit-image scikit-learn tqdm
```

For local execution, use a Jupyter environment and adjust the Kaggle-specific paths. Install the appropriate PyTorch build for your hardware.

### Data configuration

The notebook expects class-labelled image directories, with one subdirectory per class. It references the following Kaggle dataset mount paths:

```text
/kaggle/input/cladocera-bosmina-europe-sakhalin
/kaggle/input/cladocera-bosmina-handcraft/0812
```

A third dataset, `cladocera-bosmina-pretrain`, is listed in the notebook metadata but is not used by the active configurations. These mount paths do not establish public access to the data. A public dataset DOI or download link has not been specified.

1. Open the notebook and review its configuration and data-loading cells.
2. Set `DATA_AB` and, if required, `DATA_C` to the appropriate local or Kaggle dataset directories.
3. Review the `configs` list in the execution section and enable only the desired experiments.
4. Reduce `EPOCHS`, `RNM` (RISE mask count), and `RBS` (RISE batch size) for a smoke test.
5. Run the required cells in order and inspect the generated outputs.

**Important:** the first notebook cell deletes `/kaggle/working/experiments`. Skip it if you want to retain previous Kaggle results. The supplied configuration sets 600 epochs in interactive mode and 100,000 otherwise; these are not the manuscript's 30-epoch settings.

### Active experimental configurations

| Experiment | Model | Training approach |
| --- | --- | --- |
| `ExpA_VGG5_Light` | Compact CNN (`cnn5`) | Supervised classification with light augmentation |
| `ExpD_SupCon_Baseline` | Compact CNN (`cnn5`) | Supervised contrastive learning followed by linear probing |
| `ExpE_SupCon_Saliency` | Compact CNN (`cnn5`) | Experimental saliency-guided contrastive learning followed by linear probing |

The notebook also contains commented-out ResNet-18 and stronger-augmentation configurations. The three active configurations use batch size 32 and the original-data mount path.

### Experiment outputs

The experiment manager is designed to save results in timestamped directories:

```text
experiments/
└── <experiment>-<model>-<timestamp>/
    ├── config.json
    ├── weights/
    │   ├── model-best.pth
    │   └── model-last.pth
    ├── logs/
    │   ├── history.csv
    │   └── history-plot.png
    ├── evaluation/
    │   ├── train/
    │   └── valid/
    └── xai/
        ├── train/
        ├── valid/
        └── dashboards/  # bulk rendering in non-interactive mode
```

The XAI output includes layer-wise maps, method-comparison figures, and insertion/deletion curves and scores in JSON format. Validation outputs depend on the selected split. The cross-experiment comparator can compare the saved outputs of selected runs.

### Reproducibility and implementation status

The supplied notebook is an extended research prototype, not a frozen reproduction package for the manuscript. The manuscript uses a 30-epoch ResNet-18 experiment and a specimen-wise split before augmentation, whereas the notebook's active configurations use a compact CNN and class-wise file-level splitting. Optional perceptual-hash filtering does not guarantee specimen-level separation. To reproduce the manuscript, use the original specimen identities and fixed split, apply augmentation separately within each subset, and match the training settings described above.

The contrastive-learning branches and custom XAI implementations require runtime validation. In particular, check persistent DataLoader worker state when switching training stages or attaching masks, and ensure the data-loading and evaluation functions receive the expected single-view or two-view inputs. No successful execution logs are included in the supplied notebook. The expert scoring described in the manuscript is a separate manual assessment, not an automated result of the notebook.

## Manuscript Limitations

- The original dataset contains only 165 biological specimens.
- No independent test set was used. The held-out validation subset was used for both model selection and proof-of-concept performance assessment.
- The expert audit was conducted by a single expert and restricted to correctly classified, high-confidence examples; its findings may not generalize to all predictions.
- Grad-CAM was evaluated as a representative CAM-based explanation method, without comparison against alternative XAI methods or quantitative localization metrics.

## Related Work

The preceding study compares geometric morphometrics and convolutional neural networks for the same biological system:

*Application of modern mathematical methods for species discrimination in the water fleas (Cladocera: Branchiopoda) that appear similar to the human eye: case of Bosmina (Bosmina) longirostris (O.F. Müller, 1776) from European Eurasia and Sakhalin Island.*

[Related classification repository](https://github.com/valeria-kirova/BosminaClasiisication)

## Citation

If you use this work, its implementation, or the associated microscopy image dataset in your research, please cite the corresponding publication and dataset.

### Publication

V. Kirova, V. Rubleva, A. Burlakov, V. Valiev and P. Garibian,
"Explaining Intraspecific Morphological Variation in Bosmina Longirostris: Expert-Grounded Grad-CAM Analysis of Geographic and Ontogenetic Differences,"
*2026 International Conference on Advanced Visual and Signal-Based Systems (AVSS)*,
Lecce, Italy, 2026, pp. 1–6.

- **Paper:** [IEEE Xplore](https://ieeexplore.ieee.org/document/11814981)
- **DOI:** [10.1109/AVSS69871.2026.11814981](https://doi.org/10.1109/AVSS69871.2026.11814981)

### Dataset

The microscopy image dataset associated with this study is publicly available in the BioImage Archive.

- **Repository:** BioImage Archive (EMBL-EBI)
- **Accession number:** S-BIAD4602
- **Dataset:** [S-BIAD4602](https://www.ebi.ac.uk/biostudies/bioimages/studies/S-BIAD4602)
- **DOI:** [10.6019/S-BIAD4602](https://doi.org/10.6019/S-BIAD4602)

### BibTeX

#### Publication

```bibtex
@inproceedings{kirova2026bosminaXAI,
  author    = {Kirova, Valeriya and Rubleva, Vitaliia and Burlakov, Aleksei and Valiev, Vladimir and Garibian, Petr},
  title     = {Explaining Intraspecific Morphological Variation in {Bosmina Longirostris}: Expert-Grounded {Grad-CAM} Analysis of Geographic and Ontogenetic Differences},
  booktitle = {2026 International Conference on Advanced Visual and Signal-Based Systems (AVSS)},
  year      = {2026},
  pages     = {1--6},
  address   = {Lecce, Italy},
  publisher = {IEEE},
  doi       = {10.1109/AVSS69871.2026.11814981},
  url       = {https://ieeexplore.ieee.org/document/11814981}
}
```
#### Dataset

```bibtex
@misc{bosmina2026dataset,
  author       = {AUTHOR_LIST},
  title        = {DATASET_TITLE},
  year         = {2026},
  publisher    = {BioImage Archive, EMBL-EBI},
  doi          = {10.6019/S-BIAD4602},
  url          = {https://doi.org/10.6019/S-BIAD4602},
  howpublished = {BioImage Archive},
  note         = {Dataset, accession number S-BIAD4602}
}
```

```

## Acknowledgments

This study was supported by the Russian Science Foundation (grant No. 25-74-00070).

## Keywords

Explainable artificial intelligence · Grad-CAM · ResNet-18 · Fine-grained classification · Small-data learning · Zooplankton · Microscopy · Intraspecific morphological variation · Biodiversity image analysis · Supervised contrastive learning · Saliency-guided learning · RISE
