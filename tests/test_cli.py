from __future__ import annotations

from PIL import Image

from src.__main__ import main


def test_cli_info_from_artifact(model_file, tmp_path, capsys):
    code = main(
        [
            "info",
            "--model",
            str(model_file),
            "--metadata",
            str(tmp_path / "absent.json"),
        ]
    )
    assert code == 0
    assert "logistic_regression" in capsys.readouterr().out


def test_cli_predict_single_image(model_file, sample, tmp_path, capsys):
    _, _, x_test, _ = sample
    image_path = tmp_path / "frame.png"
    Image.fromarray(x_test[0]).save(image_path)
    code = main(["predict", str(image_path), "--model", str(model_file)])
    assert code == 0
    output = capsys.readouterr().out
    assert "quality" in output
    assert "diagnostics" in output
