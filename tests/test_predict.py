from __future__ import annotations

from io import BytesIO

import pytest
from PIL import Image

from src.predict import FrameQualityPredictor, load_predictor
from src.utils import image_to_data_url


def test_predict_array_signals_and_diagnostics(payload, sample):
    predictor = FrameQualityPredictor(payload)
    _, _, x_test, _ = sample
    result = predictor.predict_arrays([x_test[0]])[0]
    assert result["quality"] in {"sharp", "blurred", "noisy", "low_contrast"}
    assert 0 <= result["confidence"] <= 1
    assert len(result["top_classes"]) == 2
    assert len(result["signals"]) == 4
    assert "laplacian_variance" in result["diagnostics"]


def test_predict_base64_and_upload(payload, sample):
    predictor = FrameQualityPredictor(payload)
    _, _, x_test, _ = sample
    encoded = image_to_data_url(x_test[1])
    assert predictor.predict_base64(encoded)["quality"] in {
        "sharp",
        "blurred",
        "noisy",
        "low_contrast",
    }
    buffer = BytesIO()
    Image.fromarray(x_test[1]).save(buffer, format="PNG")
    assert predictor.predict_bytes(buffer.getvalue())["label"] in {0, 1, 2, 3}


def test_info_and_missing_model(payload, model_file, tmp_path):
    info = load_predictor(model_file).info()
    assert info["best_model"] == "logistic_regression"
    assert len(info["examples"]) == 4
    with pytest.raises(FileNotFoundError):
        load_predictor(tmp_path / "missing.joblib")
