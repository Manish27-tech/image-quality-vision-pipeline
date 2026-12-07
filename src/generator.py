"""Deterministic synthetic scene generator with controlled degradations."""

from __future__ import annotations

import cv2
import numpy as np

IMAGE_SIZE = 64
CLASS_NAMES = ["sharp", "blurred", "noisy", "low_contrast"]
CLASS_IDS = [0, 1, 2, 3]


def _base_scene(rng: np.random.Generator, size: int = IMAGE_SIZE) -> np.ndarray:
    ys, xs = np.mgrid[0:size, 0:size]
    background = float(rng.uniform(95, 165))
    image = np.full((size, size), background, dtype=np.float32)
    image += float(rng.uniform(-18, 18)) * (xs / size - 0.5)
    image += float(rng.uniform(-18, 18)) * (ys / size - 0.5)

    for _ in range(int(rng.integers(3, 8))):
        polarity = float(rng.choice([-1.0, 1.0]))
        value = float(np.clip(background + polarity * rng.uniform(38, 110), 8, 247))
        kind = int(rng.integers(0, 4))
        if kind == 0:
            x1, y1 = int(rng.integers(4, size - 12)), int(rng.integers(4, size - 12))
            x2, y2 = int(rng.integers(x1 + 4, size - 3)), int(rng.integers(y1 + 4, size - 3))
            cv2.rectangle(image, (x1, y1), (x2, y2), value, int(rng.integers(1, 4)))
        elif kind == 1:
            center = (int(rng.integers(10, size - 10)), int(rng.integers(10, size - 10)))
            cv2.circle(image, center, int(rng.integers(4, 14)), value, int(rng.integers(1, 4)))
        elif kind == 2:
            x1, y1 = int(rng.integers(0, size)), int(rng.integers(0, size))
            x2, y2 = int(rng.integers(0, size)), int(rng.integers(0, size))
            cv2.line(image, (x1, y1), (x2, y2), value, int(rng.integers(1, 3)))
        else:
            x, y = int(rng.integers(4, size - 8)), int(rng.integers(4, size - 8))
            width, height = int(rng.integers(3, 9)), int(rng.integers(3, 9))
            checker = ((np.indices((height, width)).sum(axis=0) % 2) * 2 - 1) * rng.uniform(12, 32)
            patch = np.clip(background + checker + polarity * 10, 0, 255).astype(np.uint8)
            image[y : y + height, x : x + width] = patch

    image += rng.normal(0.0, 1.4, (size, size))
    return np.clip(image, 0, 255).astype(np.uint8)


def _blur(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    kernel = int(rng.choice([5, 7, 9]))
    sigma = float(rng.uniform(1.6, 3.6))
    return cv2.GaussianBlur(image, (kernel, kernel), sigma)


def _add_noise(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    sigma = float(rng.uniform(18, 34))
    noisy = image.astype(np.float32) + rng.normal(0.0, sigma, image.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8)


def _low_contrast(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    values = image.astype(np.float32)
    center = float(values.mean())
    factor = float(rng.uniform(0.16, 0.30))
    compressed = center + (values - center) * factor + rng.normal(0.0, 1.2, image.shape)
    return np.clip(compressed, 0, 255).astype(np.uint8)


def generate_frame(
    rng: np.random.Generator,
    class_id: int,
    size: int = IMAGE_SIZE,
) -> np.ndarray:
    if class_id not in CLASS_IDS:
        raise ValueError(f"unknown frame-quality class: {class_id}")
    scene = _base_scene(rng, size=size)
    if class_id == 1:
        return _blur(scene, rng)
    if class_id == 2:
        return _add_noise(scene, rng)
    if class_id == 3:
        return _low_contrast(scene, rng)
    return scene


def build_dataset(
    per_class_train: int = 240,
    per_class_test: int = 80,
    size: int = IMAGE_SIZE,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    x_train, y_train, x_test, y_test = [], [], [], []
    for class_id in CLASS_IDS:
        for _ in range(per_class_train):
            x_train.append(generate_frame(rng, class_id, size))
            y_train.append(class_id)
        for _ in range(per_class_test):
            x_test.append(generate_frame(rng, class_id, size))
            y_test.append(class_id)
    return {
        "x_train": np.stack(x_train).astype(np.uint8),
        "y_train": np.asarray(y_train, dtype=np.int64),
        "x_test": np.stack(x_test).astype(np.uint8),
        "y_test": np.asarray(y_test, dtype=np.int64),
    }
