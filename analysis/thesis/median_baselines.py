#!/usr/bin/env python3
"""Round-1 supplementary computation A: condition-median and global-median baselines.

Reference baselines for the RQ2 benchmark (thesis Section 5.2.1). Nothing is
retrained; the script uses only the questionnaire ratings and the fixed FMQ-9
participant folds.

* ``condition_mean``   -- the existing condition anchor (mean of the outer-training
                          participants' ratings for the same condition). Recomputed
                          here only to prove that the fold definition matches the
                          saved RQ2 package exactly (assertion against
                          ``condition_only_mae`` for every participant/target).
* ``condition_median`` -- median of the same outer-training ratings for the same
                          condition.
* ``global_median``    -- median of all outer-training ratings, ignoring condition.
* ``global_mean``      -- mean of all outer-training ratings (CSV only; separates the
                          mean-versus-median effect from the value of condition identity).

"Outer-training participants" are the seven training participants of each fold,
exactly as for the condition-mean anchor; the validation participant and the
held-out test participant are excluded. A sensitivity variant that also uses the
validation participant (eight participants; a median needs no validation step)
is written to the CSV but is not intended for the main text.

Metrics follow the RQ2 reporting rules: absolute errors are averaged over the nine
conditions within each held-out participant (condition-balanced MAE), the
participant is the bootstrap unit (10,000 resamples), and everything displayed
is in points on the original 1--7 scale (6 x normalized error).

Outputs under the local baselines directory
  median_baseline_participant_mae.csv   participant x target x baseline MAE (1--7 points)
  median_baseline_summary.csv           means, intervals and paired differences
  median_baseline_rows.tex              reference rows for the Table 5.4 block
  median_baseline_verification.json     checks and input hashes
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

TARGETS = ("relaxation", "discomfort")
CONDITIONS = tuple(f"C{i}" for i in range(1, 10))
REPLICATES = 10_000
BOOTSTRAP_SEED = 20261021
SCALE = 6.0  # normalized [0, 1] -> points on the 1--7 scale
MODEL_LABELS = {
    "frozen_simplex_full5": "Frozen Simplex",
    "handcrafted_simplex_full5": "Handcrafted--Simplex",
    "temporal_1dcnn_simplex_full5": "Temporal--Simplex",
    "frozen_concat_ridge_full5": "Concatenation",
    "frozen_healnet_full5": "HEALNet",
}
BASELINE_LABELS = {
    "condition_mean": "Condition-mean anchor",
    "condition_median": "Condition median",
    "global_median": "Global median",
    "global_mean": "Global mean (CSV only)",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bootstrap_interval(values: np.ndarray, seed: int) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    draws = values[rng.integers(0, len(values), size=(REPLICATES, len(values)))].mean(axis=1)
    return float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def load_ratings(RATINGS: Path) -> pd.DataFrame:
    data = pd.read_csv(RATINGS)
    if len(data) != 135 or data["participant_id"].nunique() != 15:
        raise ValueError("Expected 135 ratings from 15 participants")
    data = data.rename(columns={"participant_id": "participant", "condition_id": "condition"})
    data["relaxation"] = (data["relaxation_raw"].astype(float) - 1.0) / 6.0
    data["discomfort"] = (data["discomfort_raw"].astype(float) - 1.0) / 6.0
    return data[["participant", "condition", "relaxation", "discomfort"]]


def load_folds(FOLDS: Path) -> pd.DataFrame:
    folds = (
        pd.read_csv(FOLDS)
        .query("role == 'test'")
        .rename(
            columns={
                "fold_index": "fold_id",
                "train_participants": "training_participant_ids",
                "validation_participant": "validation_participant_id",
                "test_participant": "test_participant_id",
            }
        )
    )
    folds["n_train"] = folds.training_participant_ids.str.split(";").str.len()
    if len(folds) != 9 or set(folds["n_train"]) != {7}:
        raise ValueError("Expected nine FMQ-9 folds with seven training participants")
    return folds


def baseline_predictions(
    ratings: pd.DataFrame, folds: pd.DataFrame, include_validation: bool
) -> pd.DataFrame:
    rows = []
    for fold in folds.itertuples(index=False):
        training = str(fold.training_participant_ids).split(";")
        if include_validation:
            training = training + [str(fold.validation_participant_id)]
        reference = ratings[ratings["participant"].isin(training)]
        test = ratings[ratings["participant"] == fold.test_participant_id]
        if len(test) != 9:
            raise ValueError(f"Fold {fold.fold_id}: test participant lacks nine ratings")
        for target in TARGETS:
            by_condition = reference.groupby("condition")[target]
            condition_mean = by_condition.mean()
            condition_median = by_condition.median()
            global_median = float(reference[target].median())
            global_mean = float(reference[target].mean())
            for row in test.itertuples(index=False):
                truth = float(getattr(row, target))
                for baseline, prediction in (
                    ("condition_mean", float(condition_mean.loc[row.condition])),
                    ("condition_median", float(condition_median.loc[row.condition])),
                    ("global_median", global_median),
                    ("global_mean", global_mean),
                ):
                    rows.append(
                        {
                            "fold_id": int(fold.fold_id),
                            "reference_set": "train7_plus_validation"
                            if include_validation
                            else "train7",
                            "participant": row.participant,
                            "condition": row.condition,
                            "target": target,
                            "baseline": baseline,
                            "prediction_normalized": prediction,
                            "truth_normalized": truth,
                            "absolute_error_points": SCALE * abs(truth - prediction),
                        }
                    )
    return pd.DataFrame(rows)


def participant_mae(predictions: pd.DataFrame) -> pd.DataFrame:
    counts = predictions.groupby(["reference_set", "baseline", "target", "participant"])[
        "condition"
    ].nunique()
    if not (counts == 9).all():
        raise ValueError(
            "Every participant must contribute nine conditions to the condition-balanced MAE"
        )
    return (
        predictions.groupby(["reference_set", "baseline", "target", "participant"], as_index=False)[
            "absolute_error_points"
        ]
        .mean()
        .rename(columns={"absolute_error_points": "mae_points"})
    )


def model_participant_mae(RQ2_PARTICIPANTS: Path) -> pd.DataFrame:
    metrics = pd.read_csv(RQ2_PARTICIPANTS)
    metrics = metrics[metrics["aggregation_level"].eq("seed_averaged")].copy()
    metrics["mae_points"] = SCALE * metrics["model_mae"].astype(float)
    metrics["anchor_points"] = SCALE * metrics["condition_only_mae"].astype(float)
    return metrics[["model_id", "target", "participant", "mae_points", "anchor_points"]]


def summarise(base: pd.DataFrame, models: pd.DataFrame) -> pd.DataFrame:
    rows = []

    # Fixed per-cell seeds: adding a row never shifts another row's interval.
    def cell_seed(reference_set: str, target: str, row: str) -> int:
        return BOOTSTRAP_SEED + int(
            hashlib.sha256(f"{reference_set}|{target}|{row}".encode()).hexdigest()[:6], 16
        )

    for (reference_set, target), frame in base.groupby(["reference_set", "target"], sort=False):
        wide = frame.pivot(
            index="participant", columns="baseline", values="mae_points"
        ).sort_index()
        anchor = wide["condition_mean"].to_numpy(float)
        for baseline in ("condition_mean", "condition_median", "global_median", "global_mean"):
            values = wide[baseline].to_numpy(float)
            low, high = bootstrap_interval(
                values, cell_seed(reference_set, target, f"{baseline}:mae")
            )
            record = {
                "reference_set": reference_set,
                "target": target,
                "row": baseline,
                "label": BASELINE_LABELS[baseline],
                "mae_points": float(values.mean()),
                "mae_ci_low": low,
                "mae_ci_high": high,
                "comparator": "",
                "difference_points": np.nan,
                "difference_ci_low": np.nan,
                "difference_ci_high": np.nan,
                "row_better": np.nan,
                "ties": np.nan,
                "comparator_better": np.nan,
            }
            if baseline != "condition_mean":
                diff = values - anchor
                dlow, dhigh = bootstrap_interval(
                    diff, cell_seed(reference_set, target, f"{baseline}:minus_anchor")
                )
                record.update(
                    comparator="condition_mean",
                    difference_points=float(diff.mean()),
                    difference_ci_low=dlow,
                    difference_ci_high=dhigh,
                    row_better=int(np.sum(diff < -1e-12)),
                    ties=int(np.sum(np.abs(diff) <= 1e-12)),
                    comparator_better=int(np.sum(diff > 1e-12)),
                )
            rows.append(record)
        if reference_set != "train7":
            continue
        # Context only: each model against the condition median (model minus median).
        for model_id, label in MODEL_LABELS.items():
            mframe = (
                models[(models["model_id"] == model_id) & (models["target"] == target)]
                .set_index("participant")
                .sort_index()
            )
            diff = mframe["mae_points"].to_numpy(float) - wide["condition_median"].to_numpy(float)
            dlow, dhigh = bootstrap_interval(
                diff, cell_seed(reference_set, target, f"{model_id}:minus_condition_median")
            )
            rows.append(
                {
                    "reference_set": reference_set,
                    "target": target,
                    "row": f"{model_id}_minus_condition_median",
                    "label": f"{label} minus condition median",
                    "mae_points": float(mframe["mae_points"].mean()),
                    "mae_ci_low": np.nan,
                    "mae_ci_high": np.nan,
                    "comparator": "condition_median",
                    "difference_points": float(diff.mean()),
                    "difference_ci_low": dlow,
                    "difference_ci_high": dhigh,
                    "row_better": int(np.sum(diff < -1e-12)),
                    "ties": int(np.sum(np.abs(diff) <= 1e-12)),
                    "comparator_better": int(np.sum(diff > 1e-12)),
                }
            )
    return pd.DataFrame(rows)


def latex_rows(summary: pd.DataFrame) -> list[str]:
    """Reference rows for the separated block under Table 5.4.

    Columns follow the existing table: Model | Target | Model MAE | Anchor MAE | Difference [95% CI].
    """
    main = summary[
        (summary["reference_set"] == "train7")
        & summary["row"].isin(["condition_median", "global_median"])
    ]
    anchor = summary[
        (summary["reference_set"] == "train7") & (summary["row"] == "condition_mean")
    ].set_index("target")
    lines = [
        r"\midrule",
        r"\multicolumn{5}{@{}l}{\textit{Reference baselines (not residual-training anchors; see Section~\ref{sec:method:formulation})}} \\",
    ]
    for baseline in ("condition_median", "global_median"):
        for index, target in enumerate(("relaxation", "discomfort")):
            row = main[(main["row"] == baseline) & (main["target"] == target)].iloc[0]
            name = BASELINE_LABELS[baseline] if index == 0 else ""
            lines.append(
                f"{name} & {target.capitalize()} & {row.mae_points:.3f} & {anchor.loc[target, 'mae_points']:.3f} & "
                f"${row.difference_points:.3f}\\ [{row.difference_ci_low:.3f},\\ {row.difference_ci_high:.3f}]$ \\\\"
            )
    return lines


def run(root: Path) -> None:
    OUT = root / "baselines"
    RATINGS = root / "rq1/ratings.csv"
    FOLDS = root / "contract/folds.csv"
    RQ2_PARTICIPANTS = root / "combined/participant_metrics.csv"
    OUT.mkdir(parents=True, exist_ok=True)
    ratings = load_ratings(RATINGS)
    folds = load_folds(FOLDS)
    predictions = pd.concat(
        [
            baseline_predictions(ratings, folds, include_validation=False),
            baseline_predictions(ratings, folds, include_validation=True),
        ],
        ignore_index=True,
    )
    base = participant_mae(predictions)
    models = model_participant_mae(RQ2_PARTICIPANTS)

    # Exact reproduction check: the recomputed condition-mean anchor must equal the
    # condition_only_mae saved in the RQ2 package for every participant and target.
    recomputed = base[
        (base["reference_set"] == "train7") & (base["baseline"] == "condition_mean")
    ].set_index(["target", "participant"])["mae_points"]
    saved = models[models["model_id"] == "frozen_simplex_full5"].set_index(
        ["target", "participant"]
    )["anchor_points"]
    max_abs = float((recomputed.sort_index() - saved.sort_index()).abs().max())
    if (
        len(saved) != 18
        or not saved.sort_index().index.equals(recomputed.sort_index().index)
        or not np.isfinite(max_abs)
        or max_abs > 1e-5
    ):
        raise AssertionError(
            f"Recomputed condition-mean anchor differs from the RQ2 package (max {max_abs:.2e})"
        )

    summary = summarise(base, models)
    base.to_csv(OUT / "median_baseline_participant_mae.csv", index=False)
    summary.to_csv(OUT / "median_baseline_summary.csv", index=False)
    rows = latex_rows(summary)
    (OUT / "median_baseline_rows.tex").write_text(
        "\n".join(line[:-2] + r"\tabularnewline" if line.endswith(r"\\") else line for line in rows)
        + "\n",
        encoding="utf-8",
    )
    verification = {
        "anchor_reproduction_max_abs_difference_points": max_abs,
        "anchor_reproduction_passed": True,
        "reference_participants": "seven outer-training participants per fold (validation and test excluded); "
        "train7_plus_validation rows are a sensitivity variant",
        "bootstrap": {
            "replicates": REPLICATES,
            "seed_rule": "20261021 + first 24 bits of sha256(reference_set|target|row)",
            "unit": "participant",
            "interval": "percentile 2.5/97.5",
        },
        "scale": "points on the original 1--7 scale (6 x normalized error)",
        "inputs": {
            str(path.relative_to(root)): sha256(path) for path in (RATINGS, FOLDS, RQ2_PARTICIPANTS)
        },
    }
    (OUT / "median_baseline_verification.json").write_text(
        json.dumps(verification, indent=2) + "\n", encoding="utf-8"
    )
    display = summary[summary["reference_set"] == "train7"][
        [
            "target",
            "label",
            "mae_points",
            "mae_ci_low",
            "mae_ci_high",
            "difference_points",
            "difference_ci_low",
            "difference_ci_high",
            "row_better",
            "ties",
            "comparator_better",
        ]
    ]
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(display.round(4).to_string(index=False))
    print(f"anchor reproduction max |diff| = {max_abs:.2e} points")
