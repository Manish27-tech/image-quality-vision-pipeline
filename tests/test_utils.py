from __future__ import annotations

from io import BytesIO

import numpy as np
from PIL import Image

from src.data import preprocess_upload
from src.utils import decode_base64_image, image_to_data_url, load_json, save_json


def test_json_roundtrip(tmp_path):
    path = save_json({"project": "frame-quality", "n": 4}, tmp_path / "nested" / "meta.json")
    assert path.exists()
    assert load_json(path) == {"project": "frame-quality", "n": 4}


def test_data_url_roundtrip():
    image = np.arange(64 * 64, dtype=np.uint8).reshape(64, 64)
    encoded = image_to_data_url(image)
    assert encoded.startswith("data:image/png;base64,")
    decoded = decode_base64_image(encoded)
    assert decoded.shape == (64, 64)
    assert np.array_equal(decoded, image)


def test_preprocess_upload_normalises_size():
    buffer = BytesIO()
    Image.fromarray(np.full((120, 90), 180, dtype=np.uint8)).save(buffer, format="PNG")
    prepared = preprocess_upload(buffer.getvalue())
    assert prepared.shape == (64, 64)
    assert 0 <= int(prepared.min()) and int(prepared.max()) <= 255
