"""Image-quality degradations shared by training augmentation and the robustness test.

All functions take and return uint8 RGB arrays of shape (H, W, 3).
"""
import cv2
import numpy as np


def adjust_brightness(img: np.ndarray, factor: float) -> np.ndarray:
    """Multiply pixel intensities by `factor` (1.0 = unchanged)."""
    out = img.astype(np.float32) * factor
    return np.clip(out, 0, 255).astype(np.uint8)


def gaussian_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur with standard deviation `sigma` pixels (0 = unchanged)."""
    if sigma <= 0:
        return img
    return cv2.GaussianBlur(img, (0, 0), sigmaX=sigma, sigmaY=sigma)


def jpeg_compress(img: np.ndarray, quality: int) -> np.ndarray:
    """Round-trip through JPEG at the given quality (1-100; 100 = nearly lossless)."""
    if quality >= 100:
        return img
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


# Fixed severity levels used for the controlled robustness test on the test split.
# Level 0 in each family is the clean image.
TEST_DEGRADATIONS = {
    "brightness": [0.6, 0.8, 1.2, 1.4],
    "blur": [1.0, 2.0, 3.0],
    "jpeg": [50, 30, 10],
}


def apply_degradation(img: np.ndarray, kind: str, level) -> np.ndarray:
    if kind == "brightness":
        return adjust_brightness(img, float(level))
    if kind == "blur":
        return gaussian_blur(img, float(level))
    if kind == "jpeg":
        return jpeg_compress(img, int(level))
    if kind == "clean":
        return img
    raise ValueError(f"Unknown degradation: {kind}")


def random_quality_augment(img: np.ndarray, rng: np.random.Generator, p: float = 0.5) -> np.ndarray:
    """Training-time augmentation: each of brightness, blur and JPEG is applied
    independently with probability `p`, with a random severity."""
    if rng.random() < p:
        img = adjust_brightness(img, rng.uniform(0.6, 1.4))
    if rng.random() < p:
        img = gaussian_blur(img, rng.uniform(0.5, 3.0))
    if rng.random() < p:
        img = jpeg_compress(img, int(rng.integers(10, 80)))
    return img
