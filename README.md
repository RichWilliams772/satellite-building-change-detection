# Detecting Building Changes in Satellite Images

**Richelle Williams** · CAP 6415 Computer Vision · Florida Atlantic University

Comparing images of the same place taken years apart shows where buildings have been built or torn down. Simple image subtraction confuses real construction with changes in lighting, shadows, vegetation and image quality. This project tests whether a **U-Net segmentation network** trained on before/after image pairs finds building changes more reliably than a **thresholded image-difference baseline**. It also tests whether **brightness, blur and JPEG-compression augmentation** make the network more robust when image quality varies.

> **Hypothesis.** A U-Net trained on paired images detects building changes more accurately than thresholded differencing, measured by change-class F1 and IoU. Quality augmentation reduces the drop in performance on degraded test images.

<!-- After running the experiments, replace this line with: ![Qualitative results](paper/figures/qualitative.png) -->

---

## Contents

- [Results](#results)
- [Method](#method)
- [Dataset](#dataset)
- [Setup](#setup)
- [Running the experiments](#running-the-experiments)
- [Repository structure](#repository-structure)
- [Paper and video](#paper-and-video)
- [References](#references)

---

## Results

> ⏳ **Results pending.** Running `scripts/make_report.py` writes the final numbers to `results/summary.md`. Paste them here once training is finished.

**Clean LEVIR-CD test set** (change class, accumulated over all test pixels):

| Method | Precision | Recall | F1 | IoU |
|---|---|---|---|---|
| Image differencing + threshold | – | – | – | – |
| U-Net | – | – | – | – |
| U-Net + quality augmentation | – | – | – | – |

**Robustness:** test F1 when the *after* image is darkened or brightened, blurred, or JPEG-compressed. See `paper/figures/robustness.png` and `results/summary.md`.

---

## Method

| | Input | Decision |
|---|---|---|
| **Baseline:** absolute differencing | per-pixel mean of \|after − before\| over RGB, scaled to [0, 1] | a single global threshold, chosen to maximise F1 on the **validation** split and applied unchanged to test |
| **U-Net** | before and after RGB images concatenated into **6 input channels** (early fusion) | per-pixel sigmoid ≥ 0.5 |
| **U-Net + quality aug.** | same as U-Net | same as U-Net |

**U-Net** ([`changedet/unet.py`](changedet/unet.py)): 4 down-sampling and 4 up-sampling stages with skip connections, BatchNorm + ReLU, base width 32 (≈7.8 M parameters).

**Training** ([`scripts/train.py`](scripts/train.py)): both U-Nets use exactly the same settings, budget and seed. The only difference is the `--quality-aug` flag.

- Loss: binary cross-entropy + Dice. Dice counters the class imbalance, since most pixels are "no change".
- Optimiser: AdamW (lr 1e-3, weight decay 1e-4), cosine schedule, 40 epochs, batch size 16, mixed precision on GPU.
- Geometric augmentation, used for both U-Nets: random 90° rotations and horizontal/vertical flips, applied identically to both images and the mask.
- The checkpoint with the best validation F1 is kept.

**Quality augmentation** ([`changedet/degrade.py`](changedet/degrade.py)) is applied during training only. Each of the following is applied *independently to each image* with probability 0.5:

- brightness × U(0.6, 1.4)
- Gaussian blur σ ∈ U(0.5, 3.0) px
- JPEG quality ∈ [10, 80]

**Robustness test** ([`scripts/evaluate.py`](scripts/evaluate.py)): degraded copies of the test *after* images are generated in memory, and the labels are kept unchanged.

| Degradation | Levels |
|---|---|
| Brightness factor | 0.6, 0.8, 1.2, 1.4 |
| Gaussian blur σ (px) | 1, 2, 3 |
| JPEG quality | 50, 30, 10 |

**Metrics** ([`changedet/metrics.py`](changedet/metrics.py)): precision, recall, F1 and IoU of the change class, plus overall accuracy. They are computed from true/false positives and negatives summed over every test pixel, the usual LEVIR-CD convention.

---

## Dataset

[**LEVIR-CD**](https://justchenhao.github.io/LEVIR/) (Chen & Shi, 2020):

- 637 pairs of 1024 × 1024 Google Earth images, about 0.5 m per pixel
- 20 regions in Texas, with 5–14 years between the before and after images
- binary building-change masks checked by experts
- official split: 445 train / 64 validation / 128 test pairs

The split is preserved. Each image is cut into 16 non-overlapping 256 × 256 patches *within its own split*, giving 7,120 / 1,024 / 2,048 patches.

**License:** for academic use only. The images are subject to the Google Earth terms of use. The dataset is **not** included in this repository.

---

## Setup

```bash
git clone https://github.com/RichWilliams772/satellite-building-change-detection.git
cd satellite-building-change-detection
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Check that everything works without the dataset.** This runs every script on a tiny synthetic dataset on the CPU in about 1–2 minutes:

```bash
bash tests/smoke_test.sh
```

**Get the data.** Download `train.zip`, `val.zip` and `test.zip` from the [official page](https://justchenhao.github.io/LEVIR/), then unzip them so that you have `data/LEVIR-CD/{train,val,test}/{A,B,label}/*.png`.

---

## Running the experiments

### Option 1: Google Colab (recommended if you have no NVIDIA GPU)

Open [`notebooks/run_on_colab.ipynb`](notebooks/run_on_colab.ipynb) in Colab, choose a **T4 GPU** runtime, and run every cell. Total time is about 1.5–2.5 hours. Checkpoints and results are saved to your Google Drive after every epoch. If Colab disconnects, reconnect and choose **Run all** again: training resumes from the last saved epoch (`--resume`).

### Option 2: locally

```bash
# 1. Crop into 256x256 patches (official splits preserved)
python scripts/prepare_data.py --src data/LEVIR-CD --dst data/levir256

# 2. Baseline: threshold selected on validation, evaluated on test
python scripts/baseline_diff.py --data data/levir256

# 3. The two U-Nets (identical settings apart from --quality-aug)
python scripts/train.py --data data/levir256 --out checkpoints/unet
python scripts/train.py --data data/levir256 --out checkpoints/unet_aug --quality-aug

# 4. All methods on the clean and degraded test set  ->  results/metrics.csv
python scripts/evaluate.py --data data/levir256

# 5. Paper tables and figures  ->  paper/tables/*.tex, paper/figures/*.png, results/summary.md
python scripts/make_report.py
python scripts/visualize.py --data data/levir256 --n 5
python scripts/visualize.py --data data/levir256 --n 4 --degrade jpeg 10 --out paper/figures/qualitative_jpeg10.png
```

The scripts pick CUDA, Apple-Silicon MPS or the CPU automatically. On an M-series Mac, training works but is much slower than on a GPU. Try `--epochs 2` first to time one epoch.

---

## Repository structure

```
changedet/                 core library
  data.py                  LEVIR-CD dataset, 6-channel input, augmentation hooks
  degrade.py               brightness / blur / JPEG (training aug + robustness test)
  unet.py                  U-Net
  metrics.py               precision, recall, F1, IoU (pixel-accumulated)
scripts/
  prepare_data.py          1024 -> 256 patch cropping per split
  baseline_diff.py         absolute differencing + validation-selected threshold
  train.py                 U-Net training (--quality-aug toggles the experiment)
  evaluate.py              clean + degraded test evaluation -> results/metrics.csv
  make_report.py           LaTeX tables, robustness plot, training curves
  visualize.py             qualitative comparison figure
notebooks/run_on_colab.ipynb   end-to-end GPU run
tests/smoke_test.sh        end-to-end check on synthetic data
paper/                     TMLR-format paper draft (tables/figures filled by make_report.py)
docs/video_script.md       outline for the 10-minute walkthrough video
results/                   metrics written by the scripts
```

---

## Paper and video

- **Paper draft:** [`paper/main.tex`](paper/main.tex), using the TMLR template. Build it with `cd paper && latexmk -pdf main.tex`, or upload the `paper/` folder to Overleaf.
- **Walkthrough video (10 min):** *link to be added*. The outline is in [`docs/video_script.md`](docs/video_script.md).

---

## References

1. H. Chen and Z. Shi. *A Spatial-Temporal Attention-Based Method and a New Dataset for Remote Sensing Image Change Detection.* Remote Sensing, 12(10):1662, 2020. doi:10.3390/rs12101662
2. O. Ronneberger, P. Fischer and T. Brox. *U-Net: Convolutional Networks for Biomedical Image Segmentation.* MICCAI, 2015.
3. R. Caye Daudt, B. Le Saux and A. Boulch. *Fully Convolutional Siamese Networks for Change Detection.* ICIP, 2018.
