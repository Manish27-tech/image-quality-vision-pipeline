# Metrics and reproduction

All numbers come from one run of:

```bash
python scripts/build_dataset.py
python -m src.train --cv-folds 3
```

Dataset seed is 42, every estimator uses `random_state=42`, and the holdout split
is untouched during cross-validation and model selection.

## Holdout results

| Metric | Value |
|---|---:|
| Accuracy | **1.0000** |
| Balanced accuracy | **1.0000** |
| Macro F1 | **1.0000** |
| Weighted F1 | **1.0000** |
| Top-2 accuracy | **1.0000** |
| One-vs-rest ROC AUC | **1.0000** |
| Log loss | **0.0038** |

### Confusion matrix

Rows are observed classes, columns are predicted classes.

|  | sharp | blurred | noisy | low contrast |
|---|---:|---:|---:|---:|
| sharp | 80 | 0 | 0 | 0 |
| blurred | 0 | 80 | 0 | 0 |
| noisy | 0 | 0 | 80 | 0 |
| low contrast | 0 | 0 | 0 | 80 |

### Per-class metrics

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| sharp | 1.0000 | 1.0000 | 1.0000 | 80 |
| blurred | 1.0000 | 1.0000 | 1.0000 | 80 |
| noisy | 1.0000 | 1.0000 | 1.0000 | 80 |
| low_contrast | 1.0000 | 1.0000 | 1.0000 | 80 |

## Cross-validation

Three stratified folds on 960 training frames. Selection uses mean macro F1.

| Model | Accuracy | Macro F1 | F1 std | Mean fit (s) |
|---|---:|---:|---:|---:|
| Logistic regression | **0.9958** | **0.9958** | 0.0015 | 5.01 |
| Random forest | 0.9927 | 0.9927 | 0.0015 | 7.02 |
| Extra trees | 0.9948 | 0.9948 | 0.0015 | 6.52 |
| Gradient boosting | 0.9927 | 0.9927 | 0.0039 | 6.96 |

Logistic regression was selected and refit on all 960 training frames.

## Feature-family importance

Holdout permutation importance: shuffle one scaled feature five times, measure
accuracy drop, aggregate positive drops by family.

| Feature family | Importance | Share |
|---|---:|---:|
| Sharpness | 0.3401 | 0.4968 |
| Contrast | 0.2650 | 0.3871 |
| Frequency | 0.0700 | 0.1022 |
| Noise | 0.0095 | 0.0139 |

Top individual signals:

| Rank | Feature | Importance |
|---:|---|---:|
| 1 | `laplacian_log` | 0.1663 |
| 2 | `intensity_std` | 0.1625 |
| 3 | `edge_density` | 0.1475 |
| 4 | `entropy` | 0.0962 |
| 5 | `mid_band_share` | 0.0494 |
| 6 | `tenengrad_log` | 0.0231 |
| 7 | `high_band_share` | 0.0119 |
| 8 | `low_band_share` | 0.0087 |

The pattern matches the design: blur destroys Laplacian and edge energy, low
contrast collapses intensity spread and entropy, while noise shows up mainly in
residual and high-frequency features.

## Generated reports

`python -m src.train` writes:

```text
reports/
  cv_scores.json          per-model CV metrics
  metrics.json            holdout metrics and confusion matrix
  dataset_summary.json    class balance and pixel summary
  feature_manifest.json   feature names, groups and settings
  confusion_matrix.png
  class_metrics.png
  cv_comparison.png
  group_importance.png
  sample_predictions.png
  feature_importance.csv
artifacts/
  model.joblib            fitted pipeline + metrics + examples
  metadata.json           full training metadata
```

Reports and artifacts are git-ignored; reference values are committed here and in
`README.md`.

## Why the scores are at the ceiling

The four classes are produced by distinct, controlled degradations, and the
features measure those degradations directly. A perfect holdout therefore says
the benchmark is cleanly separable, not that the model is production-ready.
Real frames combine blur, noise, compression, motion and low light, and are not
described by generator-defined labels. Use these numbers for regression testing
and pipeline validation; measure field performance on labelled target-camera data.

## Caveats

- No confidence calibration, OOD rejection or drift monitoring is included.
- Resizing uploads to 64×64 changes sharpness and noise statistics.
- Re-running on different library versions can shift the last decimal places.
