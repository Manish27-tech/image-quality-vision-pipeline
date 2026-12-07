from __future__ import annotations

from io import BytesIO

from fastapi.testclient import TestClient
from PIL import Image

from src.api import create_app
from src.utils import image_to_data_url


def _png_bytes(image) -> bytes:
    buffer = BytesIO()
    Image.fromarray(image).save(buffer, format="PNG")
    return buffer.getvalue()


def test_health_and_metadata(model_file):
    client = TestClient(create_app(model_file))
    assert client.get("/api/health").json()["status"] == "ok"
    model = client.get("/api/model")
    assert model.status_code == 200
    assert model.json()["best_model"] == "logistic_regression"
    assert client.get("/api/examples").status_code == 200


def test_base64_prediction(model_file, sample):
    client = TestClient(create_app(model_file))
    _, _, x_test, _ = sample
    response = client.post("/api/predict", json={"image_base64": image_to_data_url(x_test[0])})
    assert response.status_code == 200
    assert response.json()["quality"] in {"sharp", "blurred", "noisy", "low_contrast"}


def test_multipart_upload_prediction(model_file, sample):
    client = TestClient(create_app(model_file))
    _, _, x_test, _ = sample
    response = client.post(
        "/api/predict/upload",
        files={"file": ("frame.png", _png_bytes(x_test[0]), "image/png")},
    )
    assert response.status_code == 200
    assert "probabilities" in response.json()


def test_upload_validation(model_file):
    client = TestClient(create_app(model_file))
    invalid_image = "data:image/png;base64," + "bm90LWFuLWltYWdl" * 3
    assert client.post("/api/predict", json={"image_base64": invalid_image}).status_code == 400
    assert client.post(
        "/api/predict/upload",
        files={"file": ("notes.txt", b"hello", "text/plain")},
    ).status_code == 415
