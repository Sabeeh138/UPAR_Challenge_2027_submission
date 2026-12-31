# ASR-HC & JEV Ensemble: Anatomical Strip-Routed ConvNeXt with Source-Prior Harmonic Calibration

[![WACV 2027](https://img.shields.io/badge/WACV%20Workshop-2027-blue.svg)](https://vap.aau.dk/rws)
[![UPAR Track 1](https://img.shields.io/badge/UPAR%20Challenge-Track%201%20PAR-brightgreen.svg)](https://www.codabench.org/competitions/18180/)
[![Paper PDF](https://img.shields.io/badge/Paper-PDF-red.svg)](report/Anatomical_Strip_Routed_ConvNeXt_with_Source_Prior_Harmonic_Calibration_for_Pedestrian_Attribute_Recognition.pdf)
[![License: CC BY 4.0](https://img.shields.io/badge/License-CC_BY_4.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)

Official code repository and technical report source for **UPAR Challenge 2027 Track 1 (Pedestrian Attribute Recognition)** at the **Real-World Surveillance: Applications and Challenges Workshop (WACV 2027)**.

📄 **Read the Technical Report (PDF):**  
👉 **[Anatomical Strip Routed ConvNeXt with Source Prior Harmonic Calibration for Pedestrian Attribute Recognition.pdf](report/Anatomical_Strip_Routed_ConvNeXt_with_Source_Prior_Harmonic_Calibration_for_Pedestrian_Attribute_Recognition.pdf)**

---

## 👥 Authors & Team Members
* **Muhammad Abbas**
* **Zaid Bin Naveed**
* **Muhammad Sabeeh**

---

## 🏆 Benchmark Highlights

The project reports results on **33,407 validation crops** from PA-100K, PETA, and Market1501. The table below uses the same configurations as the [checked-in ablation results](results/tables/ablation_results.csv).

| Metric | Baseline GAP (0.50) | ASR-HC with source-prior calibration | JEV Dual-Head Ensemble (70/30) |
| :--- | :---: | :---: | :---: |
| **Harmonic Mean (HM)** $\uparrow$ | 81.33% | 81.05% | **81.86%** |
| **Label mean Accuracy (mA)** | **81.70%** | 78.18% | 80.59% |
| **Instance F1-Score** | 80.97% | **84.15%** | 83.18% |
| **Instance Accuracy** | 70.08% | **74.65%** | 73.25% |
| **Instance Precision** | 77.73% | **83.19%** | 81.47% |

* **Air-Gapped CodaBench Verification:** Verified and evaluated on CodaBench's hidden evaluation test set of **29,248 images** with 0 runtime errors.

---

## 🔬 Core Innovations

```
[Input Pedestrian Crop: 3 x 256 x 192]
                 │
                 ▼
[ConvNeXt-Base Backbone: Stages 0--2 Frozen (VRAM 14.8GB -> 5.6GB)]
                 │
                 ▼
[Stage 4 Trainable Feature Map: C=1024, H' x W']
                 ├───► [Baseline Head: GAP -> Linear(40)] ───────────┐
                 │                                                   │
                 ▼                                                   │
[Anatomical 3-Strip Partitioning: S0 (Head), S1 (Torso), S2 (Lower)] │
                 │                                                   │
                 ▼                                                   │
[8-Head Cross-Strip Multi-Head Attention (CS-MHA) + Pos Embeddings]  │
                 │                                                   │
                 ▼                                                   │
[Disjoint Anatomical Sub-Classifiers: 10 Head, 15 Torso, 15 Lower]  │
                 │                                                   │
                 ▼                                                   │
[Source-Prior Harmonic Calibration + Odds-Ratio Warping]             │
                 │                                                   │
                 ▼                                                   ▼
       [JEV Shared-Stem Dual-Head Ensemble: 0.70 P_base + 0.30 P_asr]
                                     │
                                     ▼
                      [Reported HM: 81.86% (40 Attributes)]
```

### 1. Anatomical Strip Routing (ASR-HC Head)
* Slices deep ConvNeXt Stage-4 feature representations into 3 horizontal anatomical strips:
  * **$S_0$ (Head/Shoulders):** 10 attributes (Age, Gender, Hair length, Hat).
  * **$S_1$ (Torso/Upper-Body):** 15 attributes (Upper clothing length, 12 garment shades).
  * **$S_2$ (Lower-Body/Footwear):** 15 attributes (Lower clothing length, 12 lower shades, Shoes).
* Inter-strip relational reasoning is refined via an **8-head Cross-Strip Attention (CS-MHA)** module with learnable positional embeddings, completely eliminating cross-region feature bleed.

### 2. Asymmetric Source-Prior Harmonic Calibration
* Addresses extreme surveillance class imbalance (e.g., Age-Adult $>93\%$ vs rare clothing colors $<0.5\%$) without test-set leakage:
  $$\tau_j = \begin{cases} \mathrm{clip}\left(0.50 \cdot (\pi_j / 0.50)^\alpha, \; 0.25, \; 0.50\right) & \text{if } \pi_j < 0.50 \\ 0.50 & \text{if } \pi_j \ge 0.50 \end{cases}$$
* **Continuous Odds-Ratio Warping:** Enables custom calibration thresholds inside CodaBench's fixed $>0.5$ evaluation rule:
  $$p^*_j = \frac{p_j / \tau_j}{\frac{p_j}{\tau_j} + \frac{1 - p_j}{1 - \tau_j}}$$
* **Color Competition Suppression:** Margin suppression ($\delta = 0.15$) eliminates multi-color hallucinations on single garments.

### 3. Joint Execution Vectorization (JEV) Dual-Head Engine
* Reuses the frozen backbone features across both Baseline GAP and ASR-HC heads in a **single forward pass**.
* Blends the global sensitivity of GAP with the localized precision of ASR-HC:
  $$P_{\text{ensemble}} = 0.70 \cdot P_{\text{baseline}} + 0.30 \cdot P_{\text{ASR-HC}}$$
  yielding the highest reported validation harmonic mean in the ablation table, **81.86%**.

---

## 📁 Repository Structure

```text
.
├── src/                               # Core model architecture & calibration modules
│   ├── models_jev_asrhc.py            # ASR-HC Head, CS-MHA, JEV Engine & NativeConvNeXtBase
│   ├── metrics_and_calibration.py     # Asymmetric Calibrator & Continuous Odds-Ratio Warper
│   └── run_pipeline.py                # End-to-end evaluation, inference & CodaBench exporter
├── scripts/
│   └── train_stratified_fast.py       # Domain-stratified FP16 AMP training pipeline
├── report/                            # IEEE/CVF WACV 2027 LaTeX Report Sources & PDF
│   ├── Anatomical_Strip_Routed_ConvNeXt_with_Source_Prior_Harmonic_Calibration_for_Pedestrian_Attribute_Recognition.pdf # Technical Report PDF
│   ├── main_assignment_3page.tex      # 3-Page Assignment / Technical Report
│   ├── main_workshop.tex              # 6-Page Camera-Ready Workshop Paper
│   ├── main.bib                       # Complete bibliography (16 entries)
│   └── sec/                           # Modular report sections (Intro, Method, Results)
├── presentation/                      # Defense & Keynote Presentation
│   └── genspark_presentation_prompt.md# Comprehensive AI presentation prompt with anti-cliché rules
├── results/
│   └── tables/                        # Official ablation benchmark tables (CSV & Markdown)
├── test_smoke_jev_asrhc.py            # Architectural smoke test suite
├── test_verify_all_3_fixes.py         # Calibration & air-gapped container test suite
├── download_datasets.py               # Dataset preparation script
└── environment.yml                    # Conda environment definition
```

---

## 🚀 Quickstart & Setup

Run the commands below from the repository root. The repository contains annotation CSVs, code, and reported results. Obtain the raw image crops separately and train or supply your own checkpoint for real inference.

### 1. Environment Installation

```bash
conda env create -f environment.yml
conda activate rws-upar-challenge
```

The environment includes PyTorch, torchvision, and timm. The smoke tests run on CPU. Use a CUDA-enabled PyTorch build for GPU training.

### 2. Verification & Smoke Tests

The standalone scripts exercise model forward passes, gradients, calibration, and the exported inference archive using synthetic inputs. They run without the challenge images or pretrained weights.

```bash
python test_smoke_jev_asrhc.py
python test_verify_all_3_fixes.py
```

To exercise the training, evaluation, and export commands together on a small subset, run a dry run. If the image crops are missing, the pipeline uses synthetic crops. The resulting metrics and archive are for smoke testing. The scratch output directory keeps the tracked ablation tables intact.

```bash
python src/run_pipeline.py --dry-run --dry-run-samples 4 --batch-size 2 --results-dir scratch/dry-run
```

### 3. Download Datasets

Prepare the PA-100K, PETA, and Market1501 images under `data/`. The default Track 1 annotation files are `data/annotations/task1/train/gt.csv` and `data/annotations/task1/val/gt.csv`.

```bash
python download_datasets.py --data-dir data
```

### 4. Train and Evaluate on Real Images

The main pipeline trains both heads, evaluates the validation split, and exports prediction and code archives. Use `--fail-on-missing-images` so the run stops if it cannot read a required crop.

```bash
python src/run_pipeline.py --data-root data --fail-on-missing-images --results-dir scratch/full-run
```

For the GPU-oriented training workflow, use `scripts/train_stratified_fast.py` or open the [cloud training notebook](UPAR_2027_Cloud_GPU_Train.ipynb). The script also saves a standalone FP16 checkpoint under its results directory.

### 5. Package a CodaBench Submission

After training, use the `predictions/codabench_code_submission_asrhc.zip` generated under the selected results directory. It contains the trained FP16 weights, training-split calibration priors, and inference worker. When calling `export_codabench_code_submission` directly, pass both the trained model and its fitted calibrator. Calling it without either can use fallback weights or priors.

---

## 📊 Comprehensive Ablation Study

| Model Architecture | Calibration Strategy | Harmonic Mean (HM) $\uparrow$ | Mean Accuracy (mA) | Instance F1 | Instance Accuracy |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Baseline GAP | Standard (0.50) | 81.33% | **81.70%** | 80.97% | 70.08% |
| Baseline GAP | Source-Prior Cal. | 80.84% | 81.54% | 80.14% | 68.97% |
| ASR-HC Head | Standard (0.50) | 80.60% | 77.15% | **84.37%** | **74.99%** |
| ASR-HC Head | Asymmetric Harmonic Cal. | 81.05% | 78.18% | 84.15% | 74.65% |
| **JEV Dual-Head Ensemble** | **Optimal 70/30 Blend** | **81.86%** | **80.59%** | **83.18%** | **73.25%** |

---

## 📖 Citation

If you use this codebase or technical report in your research, please cite:

```bibtex
@inproceedings{abbas2027asrhc,
  title={Anatomical Strip-Routed ConvNeXt with Source-Prior Harmonic Calibration for Pedestrian Attribute Recognition},
  author={Abbas, Muhammad and Bin Naveed, Zaid and Sabeeh, Muhammad},
  booktitle={Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV) Workshops},
  year={2027}
}
```
