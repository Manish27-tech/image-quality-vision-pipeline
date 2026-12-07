# Data card — synthetic frame quality

## Summary

| Field | Value |
|---|---|
| Task | Four-class frame quality triage |
| Classes | `sharp`, `blurred`, `noisy`, `low_contrast` |
| Image size | 64 × 64, grayscale |
| Train rows | 960 (240 per class) |
| Holdout rows | 320 (80 per class) |
| Generator | `src/generator.py` |
| Seed | 42 |
| License | MIT |
| File | `data/frame_quality.npz` |

## Motivation

Vision models fail quietly when intake frames are blurred, noisy or flat. This
project provides a reproducible, offline, CPU-only benchmark for building and
testing that triage step without reusing any public dataset already used by this
GitHub account.

## Generation process

1. **Base scene** — a random mid-tone background with a linear brightness ramp
   and three to seven geometric elements: rectangles, circles, lines and small
   checker patches. A fine sinusoidal/checker structure supplies high-frequency
   detail that blur can remove.
2. **Sharp class** — the base scene with only mild sensor noise.
3. **Blurred class** — Gaussian blur with a 5–9 px kernel and sigma 1.6–3.6.
4. **Noisy class** — additive Gaussian noise with sigma 18–34, clipped to uint8.
5. **Low-contrast class** — intensities compressed toward the frame mean by a
   factor of 0.16–0.30, plus mild sensor noise.

Each class is generated from the same seeded scene family. Class balance is exact
by construction, and the holdout split is generated after training rows.

## Label semantics

| Label | Meaning |
|---|---|
| `sharp` | Usable frame with intact high-frequency structure and normal range |
| `blurred` | Optical or defocus-like smoothing has removed fine detail |
| `noisy` | Sensor noise dominates residuals while structure remains |
| `low_contrast` | Dynamic range is compressed toward mid-gray |

Labels are generator-defined. They do not encode aesthetic quality, exposure
correctness, compression artifacts or downstream task suitability.

## Intended use

- Demonstrating an end-to-end classical CV workflow: data, features, model
  comparison, evaluation, model-agnostic attribution, API, UI, tests and CI.
- Teaching quality-metric feature engineering.
- Smoke-testing frame ingestion and monitoring plumbing.

## Out-of-scope use

- Production camera QA or autonomous rejection of user content.
- Estimating real defect, blur or noise rates.
- Claims about phone, DSLR, industrial or security-camera pipelines.
- Any safety-critical or regulated decision.

## Known limitations

- Degradations are synthetic and single-factor; real frames often combine blur,
  noise, compression and low light.
- Base scenes are simple geometry with no faces, text, texture photography or
  scene clutter.
- The four classes are intentionally separable, producing near-ceiling metrics.
- Resizing uploads to 64×64 changes measured sharpness and noise; the model is
  calibrated for that protocol only.
- No JPEG compression, motion blur, banding, rolling shutter or demosaicing.
- Holdout frames come from the same generator and seed family.

## Ethical considerations

The dataset contains no people, personal data or scraped imagery. The main risk
is over-trusting synthetic scores; the README, model card and metrics document
state the ceiling effect and the need for target-camera validation. Automated
frame rejection should remain reviewable and reversible.

## Reproduction

```bash
python scripts/build_dataset.py
python -c "import numpy as np; d=np.load('data/frame_quality.npz'); print(d['x_train'].shape, d['x_test'].shape)"
```

Rebuilding with default arguments reproduces the committed file on the same
NumPy/OpenCV versions.
