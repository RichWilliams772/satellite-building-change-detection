# Walkthrough video: outline and script (10 minutes)

**Format:** screen recording with voice-over (Zoom, QuickTime "New Screen Recording", or OBS). Keep the slides or the README on one side and VS Code / Kaggle on the other.

**Before recording:**

- Open these tabs in this order: the GitHub repo page → `README.md` → `changedet/` code in VS Code → your Kaggle notebook (the finished version, Logs tab) → `paper/figures/*.png` → the compiled paper PDF.
- Set your editor font to about 16 pt so code is readable in the video.

Times are targets. Lines in *italics* are suggested narration; say them in your own words.

---

## 0:00–0:45 · Introduction and motivation

**Show:** the README title and a qualitative figure.

- *"I'm Richelle Williams, and this is my CAP 6415 project on detecting building changes in satellite images."*
- *"If you compare images of the same place taken years apart, you can see where buildings were built or torn down. City planners can use that to monitor development, but doing it by hand is slow."*
- *"The obvious automatic method is to subtract the images. But subtraction can't tell a new building from a shadow, a lighting change or a blurry photo."*

## 0:45–1:30 · Hypothesis

**Show:** the hypothesis box in the README.

- Read the hypothesis.
- *"I compare three methods: thresholded differencing, a U-Net, and the same U-Net trained with image-quality augmentation. I measure change-class F1 and IoU, and I also test all three on deliberately degraded images."*

## 1:30–2:45 · Dataset

**Show:** a few before/after/label triplets (open three PNGs from `data/LEVIR-CD/test/`), then `scripts/prepare_data.py`.

- LEVIR-CD has 637 pairs of 1024×1024 images from 20 regions in Texas, taken 5–14 years apart, with expert-checked masks.
- The official split is 445 / 64 / 128 pairs. *"I crop each image into 16 patches of 256×256, **inside its own split**, so no part of a test image is ever seen during training."*
- Point out that change pixels are rare. *"That's why I report F1 and IoU for the change class instead of accuracy."*

## 2:45–3:45 · Baseline

**Show:** `scripts/baseline_diff.py`, specifically `diff_score` and `select_threshold`.

- The score is the mean absolute RGB difference, scaled to [0, 1].
- *"The threshold is chosen on the validation set only, then applied unchanged to test. Otherwise the baseline would be unfairly tuned on test data."*

## 3:45–5:15 · U-Net and training

**Show:** `changedet/unet.py`, `changedet/data.py` (the `torch.cat` of the two images), and the training settings in `scripts/train.py`.

- *"The before and after images are stacked into one 6-channel input, so the very first convolution can compare the two dates."*
- Encoder–decoder with skip connections, 7.8 M parameters.
- Loss is BCE + Dice, because of class imbalance. AdamW, cosine schedule, 40 epochs.
- *"Both U-Nets use exactly the same settings and seed. The only difference is this `--quality-aug` flag."*

## 5:15–6:00 · Quality augmentation and robustness test

**Show:** `changedet/degrade.py`.

- `random_quality_augment` changes brightness, adds blur and applies JPEG compression to each image independently during training.
- `TEST_DEGRADATIONS` holds the fixed severities used at test time. *"At test time I degrade only the after image and keep the labels. This simulates two photos of different quality."*

## 6:00–6:45 · Running it (brief demo)

**Show:** your Kaggle notebook's finished version ("Successfully ran" in the Logs tab), then `tests/smoke_test.sh` running in the VS Code terminal.

- *"The whole pipeline runs from one notebook on a free Kaggle T4 GPU. The full run took about two and a half hours, about an hour per U-Net. There's also a smoke test that checks every script on synthetic data in about a minute."*

## 6:45–8:45 · Results

**Show:** the clean results table in the README (or Table 1 in the paper), then `qualitative.png`, then `robustness.png`, then `qualitative_jpeg10.png`.

- **Clean results:** *"On the test set, image differencing gets an F1 of 13% and an IoU of 7%. The U-Net gets 88.4% F1 and 79.3% IoU. That's a gain of 75 F1 points."*
- **Why differencing fails:** *"Its precision is only 10.6%, so nine out of ten pixels it flags aren't building changes. Its recall is 17%, so it also misses most new buildings."*
- **Qualitative figure:** explain the colours (white = correct, red = false alarm, green = missed). Point to the third row: differencing is covered in red along roads and trees, and the U-Net outlines just the three houses. Then point to the first row, where differencing misses the new houses on a former field.
- **Robustness plot:** *"Augmentation costs about 3 F1 points on clean images, from 88.4 to 85.3. But look at blur: at sigma 3, the plain U-Net falls to 9% F1. It basically stops detecting anything; its recall drops to under 5%. The augmented U-Net stays at 81.5%. Heavy JPEG compression has the opposite effect: the plain U-Net starts reporting compression artifacts as changes and drops to 49.5%, while the augmented one keeps 75%."*
- **Hypothesis verdict:** *"Both parts of my hypothesis are supported. The U-Net is far more accurate than differencing, and augmentation makes it much more robust to large drops in image quality. The trade-off is a small loss on clean images."*

## 8:45–9:30 · Failure cases and limitations

**Show:** one or two examples with green (missed) or red (false alarm) regions.

- The remaining U-Net errors: building outlines slightly off, dense rows of half-built houses (second row), and a long building at a patch border that both U-Nets miss (fourth row). Under JPEG q=10, the plain U-Net also reports false alarms around trees (third row of `qualitative_jpeg10.png`).
- Limitations: one dataset from one region, one seed per model, synthetic rather than real degradations, and a standard U-Net rather than state-of-the-art change-detection models.

## 9:30–10:00 · Conclusion and links

**Show:** the GitHub page, then the paper PDF title page.

- One-sentence takeaway.
- *"Everything (the code, the notebook and the paper draft) is in the GitHub repo linked here. Thank you."*

---

### Checklist before uploading

- [ ] Under 10:00 total
- [ ] Your audio is clear, and the code is readable at 1080p
- [ ] The real numbers you show match the README and the paper
- [ ] The video link is added to the README under *Paper and video*
