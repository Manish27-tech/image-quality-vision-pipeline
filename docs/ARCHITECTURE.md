# Architecture

`image-quality-vision-pipeline` is a classical CV triage system for deciding
whether a still frame is usable before it reaches a downstream model. It is
CPU-only, trains in about a minute and exposes every decision through named
quality signals.

## Data flow

```text
generator.py                 data/frame_quality.npz
    │                                  │
    └── seeded scenes + degradations ──┘
                                       │
                              data.load_dataset
                                       │
                              data.preprocess_array
                                       │
                           features.QualityFeatureExtractor
              ┌──────────────┬─────────┴─────────┬──────────────┐
          sharpness         noise             contrast       frequency
          (5 dims)         (4 dims)          (4 dims)        (3 dims)
              └──────────────┴─────────┬─────────┴──────────────┘
                                       │
                                StandardScaler
                                       │
              ┌──────────────┬─────────┴─────────┬──────────────┐
        logistic reg    random forest      extra trees    gradient boosting
              └──────────────┴─────────┬─────────┴──────────────┘
                                       │
                          stratified 3-fold CV → best model
                                       │
             ┌─────────────────────────┼─────────────────────────┐
       reports/metrics          artifacts/model            FastAPI / CLI / web
```

## Modules

| Module | Responsibility |
|---|---|
| `src/generator.py` | Seeded scenes with geometric shapes and controlled degradations |
| `src/data.py` | Dataset validation, quality-preserving resize and upload decoding |
| `src/features.py` | 16 sharpness, noise, contrast and frequency descriptors |
| `src/models.py` | Four classifiers and stratified cross-validation |
| `src/evaluate.py` | Holdout metrics, confusion matrix, per-class and CV figures |
| `src/explain.py` | Permutation importance by family, local signal profile, diagnostics |
| `src/train.py` | Orchestration, reports, artifact bundle and metadata |
| `src/predict.py` | Array, base64 and uploaded-bytes inference |
| `src/api.py` | FastAPI service and static intake desk |
| `src/__main__.py` | CLI for info, single-frame triage and serving |

## Feature design

### Sharpness (5)

Laplacian variance (log), Tenengrad energy (log), Brenner gradient (log), Canny
edge density and mean absolute Laplacian. Blurred frames lose high-frequency
edge energy; sharp frames keep it.

### Noise (4)

Median-filter residual standard deviation, Immerkær noise sigma, adjacent-pixel
difference and noise measured inside flat regions. Noise raises residuals even
where the scene has little structure.

### Contrast (4)

Intensity standard deviation, 5–95 percentile range, histogram entropy and
clipping fraction. Low-contrast frames collapse toward their mean; autocontrast
is deliberately **not** applied in preprocessing.

### Frequency (3)

Radial FFT power shares in low, mid and high bands. They separate smooth blur
from broadband noise and describe how energy is distributed across the frame.

## Model selection

All candidates share the same feature extractor and scaler, so CV differences are
attributable to the classifier. The model with the highest mean macro F1 over
three stratified folds is refit on all training frames and evaluated once on the
holdout split.

## Attribution

`src/explain.py` computes permutation importance directly on the 16 scaled
features for the fitted classifier. It shuffles each feature five times on the
holdout set, measures accuracy drop, and aggregates positive drops by feature
family. This works for linear and tree models alike. Per-request profiles show
the absolute z-score deviation of each family from training statistics; they are
diagnostic context, not causal explanations.

## Serving

The FastAPI app loads the joblib bundle once at startup and exposes JSON and
multipart prediction, model information and reference frames. The dependency-free
browser desk is served from the same process. If the artifact is missing, the
service starts in an explicit untrained state and health returns HTTP 503.

## Reproducibility

- Dataset generation is seeded (`seed=42`) and the `.npz` is committed.
- Training seeds Python/NumPy and fixes `random_state`.
- CV folds are shuffled with a fixed seed.
- CI rebuilds the dataset, lints, tests, trains and runs the readiness check.
