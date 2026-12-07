from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression

from src.features import (
    FEATURE_GROUPS,
    FEATURE_NAMES,
    QualityFeatureExtractor,
    build_pipeline,
    extract_features,
    feature_manifest,
)


def test_quality_feature_dimensions():
    feature = extract_features(np.zeros((64, 64), dtype=np.uint8))
    assert feature.shape == (16,)
    assert len(FEATURE_NAMES) == 16
    assert FEATURE_GROUPS["frequency"][1] == feature.shape[0]


def test_feature_extractor_batch_shape(sample):
    x_train, _, _, _ = sample
    extractor = QualityFeatureExtractor()
    matrix = extractor.fit_transform(x_train[:12])
    assert matrix.shape == (12, 16)
    assert np.isfinite(matrix).all()


def test_pipeline_fit_predict_proba(sample):
    x_train, y_train, x_test, _ = sample
    pipeline = build_pipeline(LogisticRegression(max_iter=500))
    pipeline.fit(x_train, y_train)
    probabilities = pipeline.predict_proba(x_test[:4])
    assert probabilities.shape == (4, 4)
    assert np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5)


def test_feature_manifest_describes_views():
    manifest = feature_manifest()
    assert manifest["feature_count"] == 16
    assert manifest["feature_groups"]["sharpness"] == [0, 5]
    assert manifest["feature_groups"]["noise"] == [5, 9]
