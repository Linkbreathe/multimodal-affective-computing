"""Figure 5.2, Figure C.1 and the C.4–C.5 sensitivity analyses."""

import itertools
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from mac.analysis.participant_exploration.specification import PARTICIPANTS
from .median_baselines import SCALE, TARGETS


BOOTSTRAP_SEED = 20260823
BOOTSTRAP_REPLICATES = 10_000


def exact_sign_flip_p(differences: np.ndarray) -> float:
    differences = np.asarray(differences, dtype=float)
    observed = abs(float(differences.mean()))
    permuted = []
    for signs in itertools.product((-1.0, 1.0), repeat=len(differences)):
        permuted.append(abs(float(np.mean(differences * np.asarray(signs)))))
    return float(np.mean(np.asarray(permuted) >= observed - 1e-15))


def bootstrap_mean_ci(values: np.ndarray, seed: int = BOOTSTRAP_SEED) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    draws = values[rng.integers(0, len(values), size=(BOOTSTRAP_REPLICATES, len(values)))]
    return tuple(float(x) for x in np.quantile(draws.mean(axis=1), [0.025, 0.975]))


def condition_only_comparisons(averaged: pd.DataFrame) -> list[dict[str, object]]:
    results: list[dict[str, object]] = []
    for model in sorted(averaged["model_id"].unique()):
        for target in TARGETS:
            rows = (
                averaged[(averaged["model_id"] == model) & (averaged["target"] == target)]
                .set_index("participant")
                .reindex(PARTICIPANTS)
            )
            differences = (rows["model_mae"] - rows["condition_only_mae"]).to_numpy(dtype=float)
            if np.isnan(differences).any():
                raise ValueError(
                    f"Missing model/condition-only participant values for {model}/{target}"
                )
            results.append(
                {
                    "model": model,
                    "target": target,
                    "model_mae": float(rows["model_mae"].mean()),
                    "condition_only_mae": float(rows["condition_only_mae"].mean()),
                    "mean_difference_model_minus_condition_only": float(differences.mean()),
                    "bootstrap_ci": list(
                        bootstrap_mean_ci(differences, seed=BOOTSTRAP_SEED + len(results))
                    ),
                    "raw_p_unadjusted": exact_sign_flip_p(differences),
                    "wins_model": int((differences < 0).sum()),
                    "ties": int(np.isclose(differences, 0, atol=1e-12).sum()),
                    "losses_model": int((differences > 0).sum()),
                }
            )
    return results


def averaged_metrics(combined) -> pd.DataFrame:
    frame = pd.read_csv(combined / "participant_metrics.csv")
    frame = frame[frame["aggregation_level"].eq("seed_averaged")].copy()
    assert len(frame) == 108
    return frame


def group_mae(group: pd.DataFrame, model: str, target: str, metric: str = "model_mae") -> pd.Series:
    row = group[
        (group["model_id"] == model) & (group["target"] == target) & (group["metric"] == metric)
    ]
    assert len(row) == 1
    return row.iloc[0]


def figure_trajectories(combined: Path, figures: Path) -> None:
    group = pd.read_csv(combined / "group_summary.csv")
    averaged = averaged_metrics(combined)
    tracks = (
        (
            "Representation track (Simplex fusion fixed)",
            ("handcrafted_simplex_full5", "temporal_1dcnn_simplex_full5", "frozen_simplex_full5"),
            ("Handcrafted", "Temporal\n1D-CNN", "Frozen\npretrained"),
        ),
        (
            "Fusion track (frozen representations fixed)",
            ("frozen_concat_ridge_full5", "frozen_simplex_full5", "frozen_healnet_full5"),
            ("Concatenation\n+ Ridge", "Simplex", "HEALNet"),
        ),
    )
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 7.6), sharey="col")
    for row_index, (track_title, models, labels) in enumerate(tracks):
        for col_index, target in enumerate(TARGETS):
            axis = axes[row_index, col_index]
            subset = averaged[averaged["target"] == target]
            pivot = subset.pivot(
                index="participant", columns="model_id", values="model_mae"
            ).reindex(PARTICIPANTS)
            anchor = SCALE * float(
                group_mae(group, models[0], target, "condition_only_mae").participant_macro_mean
            )
            x = np.arange(len(models))
            axis.axhline(anchor, color="#6B7280", linestyle="--", linewidth=1.0, zorder=0)
            axis.text(
                len(models) - 0.55,
                anchor,
                "condition-mean\nanchor",
                fontsize=7.5,
                color="#4B5563",
                va="center",
                ha="left",
            )
            for participant in PARTICIPANTS:
                values = SCALE * pivot.loc[participant, list(models)].to_numpy(float)
                axis.plot(x, values, color="#9CA3AF", alpha=0.55, linewidth=0.8, zorder=1)
                # Position already names the model; one neutral colour keeps a model's
                # identity consistent across the two rows (Simplex appears in both).
                axis.scatter(
                    x,
                    values,
                    s=18,
                    color="#6B7280",
                    alpha=0.85,
                    edgecolor="white",
                    linewidth=0.4,
                    zorder=2,
                )
            means, lows, highs = [], [], []
            for model in models:
                row = group_mae(group, model, target)
                means.append(SCALE * float(row.participant_macro_mean))
                lows.append(SCALE * float(row.ci_lower))
                highs.append(SCALE * float(row.ci_upper))
            means = np.asarray(means)
            axis.errorbar(
                x,
                means,
                yerr=np.vstack([means - np.asarray(lows), np.asarray(highs) - means]),
                fmt="D",
                color="#111827",
                markersize=5.5,
                capsize=3,
                linewidth=1.2,
                zorder=3,
            )
            axis.set_xticks(x, labels)
            axis.set_xlim(-0.4, len(models) - 0.1 + 0.55)
            axis.grid(axis="y", color="#E5E7EB", linewidth=0.7)
            if col_index == 0:
                axis.set_ylabel("MAE (points on the 1–7 scale)")
            axis.set_title(
                f"{chr(97 + 2 * row_index + col_index)}  {target.capitalize()} — {track_title}",
                loc="left",
                fontsize=9.5,
            )
    fig.tight_layout(h_pad=2.4)
    fig.savefig(
        figures / "fig_rq2_trajectories_2x2.png", dpi=300, bbox_inches="tight", facecolor="white"
    )
    fig.savefig(
        figures / "fig_rq2_trajectories_2x2.pdf",
        bbox_inches="tight",
        facecolor="white",
        metadata={"CreationDate": None, "ModDate": None},
    )
    plt.close(fig)


def appendix_deletion_heatmap(combined: Path, figures: Path) -> None:
    deltas = pd.read_csv(combined / "modality_ablation/modality_ablation_participant_deltas.csv")
    order = ("ECG", "EEG", "Eye", "Head", "Video")
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.0), sharey=True)
    limit = SCALE * float(deltas["delta_mae"].abs().max())
    image = None
    for axis, target in zip(axes, ("relaxation", "discomfort")):
        pivot = SCALE * deltas[deltas["target"] == target].pivot(
            index="removed_modality", columns="participant", values="delta_mae"
        ).reindex(index=order, columns=list(PARTICIPANTS))
        image = axis.imshow(
            pivot.to_numpy(float), cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto"
        )
        for i in range(pivot.shape[0]):
            for j in range(pivot.shape[1]):
                value = float(pivot.iloc[i, j])
                text = (
                    "0"
                    if abs(value) < 0.0005
                    else f"{value:+.3f}".replace("+0.", "+.").replace("-0.", "−.")
                )
                axis.text(
                    j,
                    i,
                    text,
                    ha="center",
                    va="center",
                    fontsize=6.6,
                    color="white" if abs(value) > 0.6 * limit else "#111827",
                )
        axis.set_xticks(range(len(PARTICIPANTS)), PARTICIPANTS, rotation=45, ha="right")
        axis.set_yticks(range(len(order)), [f"without {m}" for m in order])
        axis.set_title(target.capitalize(), fontweight="semibold")
    colorbar = fig.colorbar(image, ax=axes, shrink=0.9, pad=0.02)
    colorbar.set_label("ΔMAE without − full (1–7 points)\nred = removal worsened")
    fig.savefig(
        figures / "fig_appc_deletion_participants_points.png",
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)


def run(combined: Path, output: Path):
    output.mkdir(parents=True, exist_ok=True)
    anchor = condition_only_comparisons(averaged_metrics(combined))
    (output / "anchor_contrasts.json").write_text(json.dumps(anchor, indent=2) + "\n")
    details = pd.read_csv(combined / "fusion_details.csv")
    fits = details.query("model_id == 'frozen_simplex_full5'")
    weights = pd.DataFrame(
        [
            dict(target=row.target, fold=row.fold, seed=row.seed, modality=m, weight=w)
            for row in fits.itertuples()
            for m, w in json.loads(row.simplex_weights).items()
        ]
    )
    if (
        weights.duplicated(["target", "fold", "seed", "modality"]).any()
        or len(weights) != 270
        or not weights.groupby(["target", "modality"]).size().eq(27).all()
    ):
        raise ValueError("Expected 27 distinct frozen Simplex fits per target and modality")
    weights["at_floor"] = weights.weight <= 0.02 + 1e-9
    weights.groupby(["target", "modality"]).agg(
        mean=("weight", "mean"),
        std=("weight", "std"),
        minimum=("weight", "min"),
        maximum=("weight", "max"),
        floor_count=("at_floor", "sum"),
    ).to_csv(output / "weight_stability.csv")
    contrasts = pd.read_csv(combined / "statistical_comparisons.csv")
    points = 6 * contrasts[["difference_" + p for p in PARTICIPANTS]]
    omissions = points.rsub(points.sum(axis=1), axis=0) / 8
    results = contrasts[["comparison_family", "target", "left_model", "right_model"]].copy()
    results["mean"] = points.mean(axis=1)
    results["minimum"] = omissions.min(axis=1)
    results["maximum"] = omissions.max(axis=1)
    results.to_csv(output / "omission_sensitivity.csv", index=False)
    figure_trajectories(combined, output)
    appendix_deletion_heatmap(combined, output)
