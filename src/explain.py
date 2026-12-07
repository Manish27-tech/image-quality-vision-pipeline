"""Model-agnostic feature-group importance and local signal profiles."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score

from .features import FEATURE_GROUPS, extract_features


def permutation_group_importance(
    model,
    images,
    target,
    n_repeats: int = 5,
    random_state: int = 42,
) -> tuple[list[dict], list[dict]]:
    extractor = model.named_steps["features"]
    scaler = model.named_steps["scale"]
    classifier = model.named_steps["clf"]
    names = extractor.get_feature_names_out()
    raw = extractor.transform(images)
    scaled = scaler.transform(raw)
    baseline = accuracy_score(target, classifier.predict(scaled))
    rng = np.random.default_rng(random_state)
    feature_rows = []
    for index, name in enumerate(names):
        drops = []
        for _ in range(n_repeats):
            shuffled = scaled.copy()
            column = shuffled[:, index].copy()
            rng.shuffle(column)
            shuffled[:, index] = column
            drops.append(baseline - accuracy_score(target, classifier.predict(shuffled)))
        feature_rows.append(
            {"feature": str(name), "importance": round(float(np.mean(drops)), 4)}
        )

    groups = []
    for group, (start, end) in FEATURE_GROUPS.items():
        values = [max(row["importance"], 0.0) for row in feature_rows[start:end]]
        groups.append({"group": group, "importance": round(float(sum(values)), 4)})
    total = sum(item["importance"] for item in groups) or 1.0
    for item in groups:
        item["share"] = round(item["importance"] / total, 4)
    groups.sort(key=lambda item: item["importance"], reverse=True)
    feature_rows.sort(key=lambda item: item["importance"], reverse=True)
    return groups, feature_rows


def image_signal_profile(model, image: np.ndarray) -> list[dict]:
    raw = extract_features(image)
    scaler = model.named_steps["scale"]
    deviation = np.abs((raw - scaler.mean_) / np.maximum(scaler.scale_, 1e-6))
    rows = []
    for group, (start, end) in FEATURE_GROUPS.items():
        rows.append({"group": group, "deviation": round(float(deviation[start:end].mean()), 4)})
    total = sum(item["deviation"] for item in rows) or 1.0
    for item in rows:
        item["share"] = round(item["deviation"] / total, 4)
    return sorted(rows, key=lambda item: item["deviation"], reverse=True)


def diagnostics(image: np.ndarray) -> dict:
    values = extract_features(image)
    from .features import FEATURE_NAMES

    lookup = dict(zip(FEATURE_NAMES, values, strict=True))
    return {
        "laplacian_variance": round(float(np.expm1(lookup["laplacian_log"])), 2),
        "noise_sigma": round(float(lookup["immerkaer_sigma"]), 2),
        "dynamic_range": round(float(lookup["dynamic_range"]), 2),
        "edge_density": round(float(lookup["edge_density"]), 4),
        "entropy": round(float(lookup["entropy"]), 4),
    }


def save_group_importance(groups: list[dict], path: str | Path) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.6, 3.9))
    colors = ["#2a6f6b", "#c8553d", "#d9a441", "#6c7a89"]
    bars = ax.barh(
        [item["group"].replace("_", " ").title() for item in groups][::-1],
        [item["share"] for item in groups][::-1],
        color=colors[: len(groups)][::-1],
    )
    ax.bar_label(bars, fmt="%.3f", padding=3)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Share of permutation importance")
    ax.set_title("Which signal family drives quality decisions")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)
    return output


def save_feature_importance(rows: list[dict], path: str | Path) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output, index=False)
    return output
