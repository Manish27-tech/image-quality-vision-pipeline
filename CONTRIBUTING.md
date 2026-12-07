# Contributing

Thanks for taking a look at this project. It is primarily a portfolio-grade
reference pipeline, but bug reports, reproducibility fixes and documentation
improvements are welcome.

## Development setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/build_dataset.py
python -m src.train --cv-folds 3
python -m pytest
```

## Checks before opening a pull request

```bash
python -m ruff check src tests scripts
python -m pytest
python scripts/check_ready.py
```

Keep changes focused, add tests for new behaviour, and update the relevant
document under `docs/` when a metric, endpoint or feature changes.

## Style

- Python 3.10+, type hints on public functions.
- Line length 100, Ruff rules `E`, `F`, `I`, `B`.
- Do not commit model artifacts or generated reports; they are git-ignored.
- Keep the dataset deterministic. If the generator changes, rebuild the
  committed `.npz`, retrain and update `docs/METRICS.md` and `README.md`.

## Data and privacy

Do not add real camera frames, personal data or proprietary imagery to this
repository. The committed dataset is fully synthetic and contains no personal
information. Do not use this benchmark to justify rejecting user content without
human review.

## License

By contributing you agree that your work is released under the MIT License.
