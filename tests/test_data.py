from __future__ import annotations

import numpy as np

from src.data import dataset_summary, load_dataset, preprocess_array
from src.generator import build_dataset, generate_frame


def test_dataset_has_expected_balance(dataset):
    assert dataset["x_train"].shape == (960, 64, 64)
    assert dataset["x_test"].shape == (320, 64, 64)
    assert np.bincount(dataset["y_train"]).tolist() == [240, 240, 240, 240]
    assert np.bincount(dataset["y_test"]).tolist() == [80, 80, 80, 80]


def test_generator_is_deterministic_and_resizable():
    first = build_dataset(per_class_train=2, per_class_test=1, seed=11)
    second = build_dataset(per_class_train=2, per_class_test=1, seed=11)
    assert np.array_equal(first["x_train"], second["x_train"])
    assert first["x_train"].shape == (8, 64, 64)
    assert generate_frame(np.random.default_rng(3), 2).dtype == np.uint8


def test_preprocess_array_handles_rgb_and_sizes():
    rgb = np.zeros((20, 30, 3), dtype=np.uint8)
    prepared = preprocess_array(rgb)
    assert prepared.shape == (64, 64)
    assert prepared.dtype == np.uint8


def test_dataset_summary(dataset):
    summary = dataset_summary(dataset)
    assert summary["train_rows"] == 960
    assert summary["test_rows"] == 320
    assert {item["name"] for item in summary["classes"]} == {
        "sharp",
        "blurred",
        "noisy",
        "low_contrast",
    }


def test_load_dataset_rejects_missing_file(tmp_path):
    try:
        load_dataset(tmp_path / "missing.npz")
    except FileNotFoundError as exc:
        assert "not found" in str(exc)
    else:
        raise AssertionError("expected FileNotFoundError")
