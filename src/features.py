"""Sharpness, noise, contrast and frequency features for frame triage."""

from __future__ import annotations

import cv2
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import IMAGE_SIZE
from .data import preprocess_array

SHARPNESS_NAMES = [
    "laplacian_log",
    "tenengrad_log",
    "brenner_log",
    "edge_density",
    "laplacian_abs_mean",
]
NOISE_NAMES = [
    "median_residual_std",
    "immerkaer_sigma",
    "neighbor_diff",
    "flat_region_noise",
]
CONTRAST_NAMES = ["intensity_std", "dynamic_range", "entropy", "clip_fraction"]
FREQUENCY_NAMES = ["low_band_share", "mid_band_share", "high_band_share"]

FEATURE_NAMES = SHARPNESS_NAMES + NOISE_NAMES + CONTRAST_NAMES + FREQUENCY_NAMES
FEATURE_GROUPS = {
    "sharpness": (0, len(SHARPNESS_NAMES)),
    "noise": (len(SHARPNESS_NAMES), len(SHARPNESS_NAMES) + len(NOISE_NAMES)),
    "contrast": (
        len(SHARPNESS_NAMES) + len(NOISE_NAMES),
        len(SHARPNESS_NAMES) + len(NOISE_NAMES) + len(CONTRAST_NAMES),
    ),
    "frequency": (
        len(SHARPNESS_NAMES) + len(NOISE_NAMES) + len(CONTRAST_NAMES),
        len(FEATURE_NAMES),
    ),
}


def _fft_band_shares(values: np.ndarray) -> tuple[float, float, float]:
    centered = values - float(values.mean())
    power = np.abs(np.fft.fftshift(np.fft.fft2(centered))) ** 2
    height, width = values.shape
    ys, xs = np.mgrid[0:height, 0:width]
    radius = np.sqrt(
        ((ys - height / 2) / (height / 2)) ** 2 + ((xs - width / 2) / (width / 2)) ** 2
    )
    valid = radius > 0.08
    total = float(power[valid].sum()) or 1.0
    low = float(power[valid & (radius < 0.35)].sum()) / total
    mid = float(power[valid & (radius >= 0.35) & (radius < 0.65)].sum()) / total
    high = float(power[valid & (radius >= 0.65)].sum()) / total
    return low, mid, high


def extract_features(image: np.ndarray) -> np.ndarray:
    prepared = preprocess_array(image)
    values = prepared.astype(np.float32)

    lap = cv2.Laplacian(values, cv2.CV_32F)
    grad_x = cv2.Sobel(values, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(values, cv2.CV_32F, 0, 1, ksize=3)
    gradient = np.sqrt(grad_x**2 + grad_y**2)
    edges = cv2.Canny(prepared, 60, 160)
    sharpness = [
        np.log1p(float(np.var(lap))),
        np.log1p(float(np.mean(grad_x**2 + grad_y**2))),
        np.log1p(float(np.mean((values[:, 2:] - values[:, :-2]) ** 2))),
        float((edges > 0).mean()),
        float(np.mean(np.abs(lap))) / 255.0,
    ]

    median = cv2.medianBlur(prepared, 5).astype(np.float32)
    residual = values - median
    immerkaer_kernel = np.asarray([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)
    immerkaer = cv2.filter2D(values, cv2.CV_32F, immerkaer_kernel)
    flat_mask = gradient <= np.percentile(gradient, 35)
    flat_noise = float(residual[flat_mask].std()) if int(flat_mask.sum()) > 10 else float(residual.std())
    noise = [
        float(residual.std()),
        float(np.sqrt(np.pi / 2.0) * np.mean(np.abs(immerkaer)) / 6.0),
        float(np.mean(np.abs(np.diff(values, axis=1)))),
        flat_noise,
    ]

    histogram = cv2.calcHist([prepared], [0], None, [64], [0, 256]).ravel()
    probabilities = histogram / max(float(histogram.sum()), 1.0)
    entropy = -float(np.sum(probabilities[probabilities > 0] * np.log2(probabilities[probabilities > 0])))
    contrast = [
        float(values.std()),
        float(np.percentile(values, 95) - np.percentile(values, 5)),
        entropy,
        float(((values <= 4) | (values >= 251)).mean()),
    ]

    frequency = list(_fft_band_shares(values))
    return np.asarray(sharpness + noise + contrast + frequency, dtype=np.float32)


class QualityFeatureExtractor(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.stack([extract_features(image) for image in X]).astype(np.float32)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(FEATURE_NAMES, dtype=object)


def build_pipeline(classifier) -> Pipeline:
    return Pipeline(
        [
            ("features", QualityFeatureExtractor()),
            ("scale", StandardScaler()),
            ("clf", classifier),
        ]
    )


def feature_manifest() -> dict:
    return {
        "image_size": IMAGE_SIZE,
        "feature_count": len(FEATURE_NAMES),
        "features": FEATURE_NAMES,
        "feature_groups": {name: list(bounds) for name, bounds in FEATURE_GROUPS.items()},
        "notes": "Quality-preserving preprocessing: no histogram equalisation or autocontrast.",
    }
