# Walkthrough video: outline and script (10 minutes)

**Format:** screen recording with voice-over (Zoom, QuickTime "New Screen Recording", or OBS). Keep the slides or the README on one side and VS Code / Colab on the other.

**Before recording:**

- Finish training so you can show real numbers.
- Open these tabs in this order: the GitHub repo page → `README.md` → `changedet/` code in VS Code → the Colab notebook with its outputs → `paper/figures/*.png` → the compiled paper PDF.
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

**Show:** the Colab notebook scrolled through its outputs, then `tests/smoke_test.sh` running in the VS Code terminal.

- *"The whole pipeline runs from one notebook on a free Colab GPU, and there's a smoke test that checks every script on synthetic data in about a minute."*

## 6:45–8:45 · Results

**Show:** `results/summary.md` or Table 1 in the paper, then `qualitative.png`, then `robustness.png`, then `qualitative_jpeg10.png`.

- **Clean results:** state F1 and IoU for each method. Say whether the U-Net's gain comes mostly from precision or from recall.
- **Qualitative figure:** explain the colour code (white = correct, red = false alarm, green = missed). Point to one example where differencing has many red pixels and the U-Net doesn't.
- **Robustness plot:** walk through brightness, blur and JPEG. Which method drops the most? Does augmentation flatten the U-Net's curve?
- *"So, the hypothesis: part 1 was [supported / not supported], and part 2 was [supported / partly supported / not supported]."* Be honest if a result was surprising.

## 8:45–9:30 · Failure cases and limitations

**Show:** one or two examples with green (missed) or red (false alarm) regions.

- Small buildings, shadows, vegetation, and buildings cut by patch borders.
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
