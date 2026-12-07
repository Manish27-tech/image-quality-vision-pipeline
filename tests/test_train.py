from __future__ import annotations

import json

from src.train import train_pipeline


def test_training_pipeline_writes_artifact_and_reports(tmp_path):
    artifacts = tmp_path / "artifacts"
    reports = tmp_path / "reports"
    payload = train_pipeline(cv_folds=2, artifacts_dir=artifacts, reports_dir=reports)
    assert (artifacts / "model.joblib").exists()
    metadata = json.loads((artifacts / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["best_model"] == payload["best_model"]
    assert (reports / "metrics.json").exists()
    assert (reports / "confusion_matrix.png").exists()
    assert 0 <= payload["metrics"]["accuracy"] <= 1
