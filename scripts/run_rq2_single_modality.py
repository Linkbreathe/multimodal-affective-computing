#!/usr/bin/env python3
"""Extend final FMQ-9 frozen-Simplex RQ2 with five single-modality runs.

The final downstream implementation and immutable representations are reused.
A fresh full-five reproduction gates the new runs. All writes are confined to
an exclusively created output directory; historical results are read-only.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence


import numpy as np
import pandas as pd
from threadpoolctl import threadpool_info

from scripts.rq2_pipeline import (
    BOOTSTRAP_REPLICATES,
    BOOTSTRAP_SEED,
    GAMMAS,
    MODALITY_ORDER,
    PCA_ALLOCATION,
    PREDICTION_CLIP,
    RIDGE_ALPHAS,
    TARGETS,
    WEIGHT_FLOOR,
    _bool_series,
    _package_versions,
    _window_counts,
    build_participant_metrics,
    run_simplex_family,
)
from scripts.run_rq2_modality_ablation import (
    ALL_MODEL_MODALITIES as ARCHIVED_MODEL_MODALITIES,
    EXPECTED_CONTRACT_HASH,
    REMOVED_MODALITY_MODEL,
    REQUIRED_SHARED_INPUTS,
    AblationAlignmentError,
    _hash_inventory,
    _load_pretrained_family,
    _validate_contract,
    _validate_indexed_artifacts,
    _validate_reused_baselines,
    _write_csv,
    _write_json,
)
from scripts.run_rq2_wsl import (
    EXPECTED_DIMENSIONS,
    EXPECTED_FALLBACK,
    EXPECTED_OBSERVATIONS,
    EXPECTED_SEEDS,
    EXPECTED_WINDOWS,
    SHARED_ROOT,
    file_sha256,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FULL_MODEL = "frozen_simplex_full5"
SINGLE_MODELS = {f"frozen_simplex_{m.lower()}_only": (m,) for m in MODALITY_ORDER}
MODEL_MODALITIES = {**ARCHIVED_MODEL_MODALITIES, **SINGLE_MODELS}
OOF_KEYS = ["model_id", "seed", "target", "participant", "condition"]
PREDICTION_COLUMNS = [
    "true_rating",
    "condition_anchor",
    "true_residual",
    "predicted_residual",
    "prediction_before_clipping",
    "final_prediction",
    "condition_only_prediction",
]
ERROR_METRICS = ["model_mae", "condition_only_mae", "mae_improvement", "residual_mae"]
COMPARISON_METRICS = [
    "condition_only_mae",
    "modality_only_mae",
    "full_five_mae",
    "full_five_minus_modality_mae",
    "modality_only_gain",
    "deletion_cost",
]
RATING_SPAN = 6.0
PRIMARY_AGGREGATION = "mean_predictions_then_participant_mae"
ALTERNATIVE_AGGREGATION = "mean_seed_participant_maes"
SCALE = "original_1_to_7_rating_points"
PREDICTION_ATOL = 1e-6
RAW_MAE_ATOL = 1e-6


def require(passed: bool, message: str) -> None:
    if not passed:
        raise AblationAlignmentError(message)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def json_safe(value: Any) -> Any:
    """Contract audit details key some group counts by tuples, which JSON cannot encode."""
    if isinstance(value, Mapping):
        return {
            "|".join(map(str, key)) if isinstance(key, tuple) else str(key): json_safe(item)
            for key, item in value.items()
        }
    if isinstance(value, (set, frozenset)):
        return [json_safe(item) for item in sorted(value, key=str)]
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return value


def normalize_outputs(
    predictions: pd.DataFrame,
    details: pd.DataFrame,
    weights: pd.DataFrame,
    model_id: str,
    modalities: Sequence[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Correct legacy recorder metadata without changing numerical outputs."""
    predictions, details, weights = predictions.copy(), details.copy(), weights.copy()
    predictions["modality_set"] = "+".join(modalities)
    predictions["comparison_scope"] = "FMQ-9_common_valid_545"
    predictions["comparison_track"] = "single_modality_secondary_exploratory"
    predictions["measurement_scale"] = "normalized_0_to_1"
    predictions["result_source"] = (
        "fresh_full_five_refit" if model_id == FULL_MODEL else "fresh_single_modality"
    )
    details["active_modalities"] = "+".join(modalities)
    details["pca_allocation_locked"] = json.dumps(
        {m: PCA_ALLOCATION[m] for m in modalities}, sort_keys=True
    )
    return predictions, details, weights


def validate_predictions(
    oof: pd.DataFrame, contract: Any, models: Mapping[str, Sequence[str]]
) -> None:
    require(set(oof.model_id) == set(models), "Unexpected or missing model IDs")
    require(
        len(oof) == len(models) * len(EXPECTED_SEEDS) * len(TARGETS) * EXPECTED_OBSERVATIONS,
        "Incomplete OOF matrix",
    )
    require(not oof.duplicated(OOF_KEYS).any(), "Duplicate OOF keys")
    require(
        set(oof.seed) == set(EXPECTED_SEEDS) and set(oof.target) == set(TARGETS),
        "Unexpected seeds or targets",
    )
    require(set(oof.contract_hash) == {contract.contract_hash}, "OOF contract hash mismatch")
    require(
        np.isfinite(oof[PREDICTION_COLUMNS].to_numpy(dtype=float)).all(), "Non-finite OOF values"
    )
    labels = contract.labels.set_index(["participant", "condition"])
    counts = _window_counts(contract)
    test_folds = {fold.test_participant: fold.fold for fold in contract.folds}
    keys = set(labels.index)
    for model_id, modalities in models.items():
        rows = oof[oof.model_id.eq(model_id)]
        require(set(rows.modality_set) == {"+".join(modalities)}, f"Wrong modalities: {model_id}")
        for (seed, target), group in rows.groupby(["seed", "target"]):
            require(
                set(zip(group.participant, group.condition)) == keys and len(group) == 81,
                f"Incomplete condition keys: {model_id}/{seed}/{target}",
            )
            require(
                int(group.valid_window_count.sum()) == EXPECTED_WINDOWS, "Common-valid mask changed"
            )
    for row in oof.itertuples(index=False):
        key = (row.participant, row.condition)
        require(
            row.fold == test_folds[row.participant] and row.test_participant == row.participant,
            f"Wrong held-out fold: {key}",
        )
        require(row.valid_window_count == counts.get(key, 0), f"Changed window count: {key}")
        require(
            np.isclose(row.true_rating, labels.loc[key, row.target], atol=1e-12, rtol=0),
            f"Changed target: {key}",
        )
        require(
            np.isclose(
                row.condition_anchor,
                contract.anchors[(row.fold, row.condition, row.target)],
                atol=1e-12,
                rtol=0,
            ),
            f"Changed condition anchor: {key}",
        )
    require(
        np.allclose(oof.condition_only_prediction, oof.condition_anchor, atol=1e-12, rtol=0),
        "Condition-only predictions differ from anchors",
    )
    require(
        np.allclose(oof.true_residual, oof.true_rating - oof.condition_anchor, atol=1e-12, rtol=0),
        "True residual formulation changed",
    )
    require(
        np.allclose(
            oof.prediction_before_clipping,
            oof.condition_anchor + oof.predicted_residual,
            atol=1e-12,
            rtol=0,
        ),
        "Prediction must be condition anchor + predicted residual",
    )
    require(
        np.allclose(
            oof.final_prediction,
            np.clip(oof.prediction_before_clipping, *PREDICTION_CLIP),
            atol=1e-12,
            rtol=0,
        ),
        "Final prediction clipping changed",
    )
    fallback = oof.participant.eq(EXPECTED_FALLBACK[0]) & oof.condition.eq(EXPECTED_FALLBACK[1])
    require(
        np.array_equal(_bool_series(oof.fallback_used).to_numpy(), fallback.to_numpy()),
        "Fallback flags changed",
    )
    require(
        (oof.loc[fallback, "predicted_residual"] == 0).all()
        and np.allclose(
            oof.loc[fallback, "final_prediction"],
            oof.loc[fallback, "condition_anchor"],
            atol=1e-12,
            rtol=0,
        ),
        "P004/C6 must retain its zero-residual anchor fallback",
    )


def validate_parameters(details: pd.DataFrame, models: Mapping[str, Sequence[str]]) -> None:
    require(
        len(details) == len(models) * 54 and set(details.model_id) == set(models),
        "Incomplete selected-parameter matrix",
    )
    require(
        not details.duplicated(["model_id", "seed", "target", "fold"]).any(),
        "Duplicate selected-parameter keys",
    )
    for row in details.itertuples(index=False):
        modalities = models[row.model_id]
        require(
            row.seed in EXPECTED_SEEDS and row.target in TARGETS and row.fold in range(1, 10),
            "Unexpected selected-parameter fold/seed/target",
        )
        require(
            row.active_modalities == "+".join(modalities), "Selected-parameter modality mismatch"
        )
        require(
            json.loads(row.selected_pca_dimensions) == {m: PCA_ALLOCATION[m] for m in modalities},
            "Locked PCA allocation changed",
        )
        require(
            json.loads(row.input_dimensions)
            == {m: EXPECTED_DIMENSIONS[m.lower()] for m in modalities},
            "Frozen representation dimensions changed",
        )
        weights = json.loads(row.simplex_weights)
        require(set(weights) == set(modalities), "Unexpected Simplex expert")
        values = np.array(list(weights.values()), dtype=float)
        require(
            np.isfinite(values).all()
            and (values >= WEIGHT_FLOOR - 1e-12).all()
            and np.isclose(values.sum(), 1, atol=1e-12, rtol=0),
            "Invalid Simplex weights",
        )
        if len(modalities) == 1:
            require(values[0] == 1.0, "Single-modality Simplex weight must be 1")
        require(
            row.ridge_setting in RIDGE_ALPHAS
            and row.correction_scale in GAMMAS
            and row.training_status == "complete",
            "Downstream selection protocol changed",
        )


def participant_metrics(oof: pd.DataFrame) -> pd.DataFrame:
    """Save both historical aggregation orders, with explicit original-scale units."""
    require(not oof.duplicated(OOF_KEYS).any(), "Duplicate OOF keys before aggregation")
    seed_sets = oof.groupby(["model_id", "target", "participant", "condition"]).seed.agg(set)
    require(
        all(seeds == set(EXPECTED_SEEDS) for seeds in seed_sets), "Missing seed before aggregation"
    )
    condition_counts = oof.groupby(
        ["model_id", "target", "participant", "seed"]
    ).condition.nunique()
    require((condition_counts == 9).all(), "Missing condition before participant aggregation")
    metrics = build_participant_metrics(oof)
    metrics["aggregation_method"] = np.where(
        metrics.aggregation_level.eq("seed_averaged"),
        PRIMARY_AGGREGATION,
        "per_seed_participant_mae",
    )
    seeds = metrics[metrics.aggregation_level.eq("seed")]
    group = ["model_id", "representation_family", "fusion_family", "target", "participant"]
    alternative = seeds.groupby(group, as_index=False)[
        ERROR_METRICS + ["condition_count", "fallback_count"]
    ].mean()
    alternative["seed"] = "mean"
    alternative["aggregation_level"] = "seed_mae_averaged"
    alternative["aggregation_method"] = ALTERNATIVE_AGGREGATION
    alternative["run_id"] = alternative.model_id + "_seed_mae_average"
    result = pd.concat([metrics, alternative], ignore_index=True)
    result[ERROR_METRICS] = result[ERROR_METRICS] * RATING_SPAN
    result["measurement_scale"] = SCALE
    return result


def build_comparisons(metrics: pd.DataFrame, method: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    source = metrics[metrics.aggregation_method.eq(method)]
    require(
        not source.duplicated(["model_id", "target", "participant"]).any(),
        "Duplicate participant metrics",
    )
    participant_rows = []
    summary_rows = []
    for modality_index, modality in enumerate(MODALITY_ORDER):
        single_model = f"frozen_simplex_{modality.lower()}_only"
        without_model = REMOVED_MODALITY_MODEL[modality]
        for target_index, target in enumerate(TARGETS):
            frames = []
            for model in (FULL_MODEL, single_model, without_model):
                frame = (
                    source[source.model_id.eq(model) & source.target.eq(target)]
                    .set_index("participant")
                    .sort_index()
                )
                require(len(frame) == 9, f"Participant pairing incomplete: {model}/{target}")
                frames.append(frame)
            full, single, without = frames
            require(
                full.index.equals(single.index) and full.index.equals(without.index),
                "Participant identities do not align",
            )
            require(
                np.allclose(full.condition_only_mae, single.condition_only_mae, atol=1e-12, rtol=0)
                and np.allclose(
                    full.condition_only_mae, without.condition_only_mae, atol=1e-12, rtol=0
                ),
                "Condition-only baseline differs between configurations",
            )
            rows = pd.DataFrame(
                {
                    "participant": full.index,
                    "condition_only_mae": full.condition_only_mae.to_numpy(),
                    "modality_only_mae": single.model_mae.to_numpy(),
                    "full_five_mae": full.model_mae.to_numpy(),
                    "full_five_minus_modality_mae": without.model_mae.to_numpy(),
                }
            )
            rows["modality_only_gain"] = rows.modality_only_mae - rows.condition_only_mae
            rows["deletion_cost"] = rows.full_five_minus_modality_mae - rows.full_five_mae
            metadata = {
                "modality": modality,
                "target": target,
                "single_model_id": single_model,
                "without_model_id": without_model,
                "seed_count": len(EXPECTED_SEEDS),
                "aggregation_method": method,
                "measurement_scale": SCALE,
            }
            for name, value in metadata.items():
                rows[name] = value
            participant_rows.append(rows)
            rng = np.random.default_rng(BOOTSTRAP_SEED + modality_index * 100 + target_index)
            indices = rng.choice(9, size=(BOOTSTRAP_REPLICATES, 9), replace=True)
            paired = rows[["modality_only_gain", "deletion_cost"]].to_numpy()
            lower, upper = np.quantile(paired[indices].mean(axis=1), [0.025, 0.975], axis=0)
            summary_rows.append(
                {
                    **metadata,
                    **rows[COMPARISON_METRICS].mean().to_dict(),
                    "modality_only_gain_ci_lower": lower[0],
                    "modality_only_gain_ci_upper": upper[0],
                    "deletion_cost_ci_lower": lower[1],
                    "deletion_cost_ci_upper": upper[1],
                    "standalone_participant_wins": int((paired[:, 0] < -1e-12).sum()),
                    "standalone_participant_ties": int((np.abs(paired[:, 0]) <= 1e-12).sum()),
                    "standalone_participant_losses": int((paired[:, 0] > 1e-12).sum()),
                    "deletion_cost_positive_participants": int((paired[:, 1] > 1e-12).sum()),
                    "participant_count": 9,
                    "bootstrap_replicates": BOOTSTRAP_REPLICATES,
                    "bootstrap_seed": BOOTSTRAP_SEED + modality_index * 100 + target_index,
                }
            )
    return pd.concat(participant_rows, ignore_index=True), pd.DataFrame(summary_rows)


def reproduction_check(actual: pd.DataFrame, archived: pd.DataFrame) -> pd.DataFrame:
    left = actual.sort_values(OOF_KEYS).reset_index(drop=True)
    right = archived.sort_values(OOF_KEYS).reset_index(drop=True)
    require(
        len(left) == len(right) and left[OOF_KEYS].equals(right[OOF_KEYS]),
        "Reproduction OOF keys do not match archive",
    )
    a = participant_metrics(left)
    b = participant_metrics(right)
    rows = []
    for target in TARGETS:
        selected = left.target.eq(target)
        max_difference = float(
            np.max(
                np.abs(
                    left.loc[selected, PREDICTION_COLUMNS].to_numpy(dtype=float)
                    - right.loc[selected, PREDICTION_COLUMNS].to_numpy(dtype=float)
                )
            )
        )
        actual_metrics = a[a.target.eq(target) & a.aggregation_method.eq(PRIMARY_AGGREGATION)]
        archive_metrics = b[b.target.eq(target) & b.aggregation_method.eq(PRIMARY_AGGREGATION)]
        metrics = {}
        passed = max_difference <= PREDICTION_ATOL
        for name in ("model_mae", "condition_only_mae"):
            actual_mae, archived_mae = (
                float(actual_metrics[name].mean()),
                float(archive_metrics[name].mean()),
            )
            difference = actual_mae - archived_mae
            metrics.update(
                {
                    f"fresh_{name}": actual_mae,
                    f"archived_{name}": archived_mae,
                    f"{name}_difference": difference,
                }
            )
            passed = passed and abs(difference) <= RAW_MAE_ATOL
        rows.append(
            {
                "target": target,
                **metrics,
                "maximum_normalized_prediction_difference": max_difference,
                "prediction_atol_normalized": PREDICTION_ATOL,
                "mae_atol_original_scale": RAW_MAE_ATOL,
                "measurement_scale": SCALE,
                "passed": bool(passed),
            }
        )
    return pd.DataFrame(rows)


def run_model(
    contract: Any,
    family: Any,
    model: str,
    modalities: Sequence[str],
    output: Path,
    code_hash: str,
    simplex_hash: str,
    records: list[dict],
) -> tuple[pd.DataFrame, ...]:
    predictions, parameters, weight_frames = [], [], []
    for seed in EXPECTED_SEEDS:
        started = utc_now()
        print(f"{started} Starting {model}, seed {seed} (9 folds, both targets)", flush=True)
        oof, details, weights = run_simplex_family(
            contract,
            family,
            seed,
            model,
            modalities,
            code_hash,
            simplex_hash,
            "single_modality_secondary_exploratory",
        )
        oof, details, weights = normalize_outputs(oof, details, weights, model, modalities)
        run_dir = output / "runs" / f"{model}_s{seed}"
        for name, frame in (
            ("oof_predictions", oof),
            ("fusion_details", details),
            ("simplex_weights", weights),
        ):
            _write_csv(frame, run_dir / f"{name}.csv")
        predictions.append(oof)
        parameters.append(details)
        weight_frames.append(weights)
        records.append(
            {
                "model_id": model,
                "seed": seed,
                "active_modalities": "+".join(modalities),
                "started_at_utc": started,
                "completed_at_utc": utc_now(),
                "status": "complete",
            }
        )
        _write_csv(pd.DataFrame(records), output / "run_manifest.csv")
        print(f"{utc_now()} Completed {model}, seed {seed}", flush=True)
    result = tuple(
        pd.concat(frames, ignore_index=True) for frames in (predictions, parameters, weight_frames)
    )
    validate_predictions(result[0], contract, {model: modalities})
    validate_parameters(result[1], {model: modalities})
    return result


def run_experiments(
    contract: Any,
    family: Any,
    archived_full: pd.DataFrame,
    output: Path,
    code_hash: str,
    simplex_hash: str,
    records: list[dict],
) -> tuple[pd.DataFrame, ...]:
    full = run_model(
        contract, family, FULL_MODEL, MODALITY_ORDER, output, code_hash, simplex_hash, records
    )
    reproduction = reproduction_check(full[0], archived_full)
    _write_csv(reproduction, output / "full_five_reproduction.csv")
    require(
        reproduction.passed.all(),
        "Fresh Full-five reproduction failed; no single-modality runs were started",
    )
    print("Full-five reproduction PASSED:\n" + reproduction.to_string(index=False), flush=True)
    results = [full]
    for model, modalities in SINGLE_MODELS.items():
        results.append(
            run_model(contract, family, model, modalities, output, code_hash, simplex_hash, records)
        )
    return (
        *(pd.concat([result[i] for result in results], ignore_index=True) for i in range(3)),
        reproduction,
    )


def markdown_table(frame: pd.DataFrame, columns: Sequence[str], headings: Sequence[str]) -> str:
    lines = [
        "| " + " | ".join(headings) + " |",
        "| " + " | ".join("---" if i == 0 else "---:" for i in range(len(columns))) + " |",
    ]
    for row in frame[list(columns)].itertuples(index=False, name=None):
        lines.append(
            "| "
            + " | ".join(f"{v:.6f}" if isinstance(v, (float, np.floating)) else str(v) for v in row)
            + " |"
        )
    return "\n".join(lines)


def write_report(
    output: Path, summary: pd.DataFrame, reproduction: pd.DataFrame, manifest: dict
) -> None:
    lines = [
        "# Final RQ2 single-modality experiments",
        "",
        "## Reproduction and protocol",
        "",
        "Fresh Full-five refits passed the prediction and MAE reproduction gates before any single-modality run began.",
        "",
        markdown_table(
            reproduction,
            ["target", "archived_model_mae", "fresh_model_mae", "fresh_condition_only_mae"],
            ["Target", "Archived Full-five", "Refitted Full-five", "Condition-only"],
        ),
        "",
        "All MAEs and differences below are in original 1–7 rating points (normalized errors × 6). "
        "The model still operates on normalized targets; conversion is reporting-only.",
        "",
        "FMQ-9 retains 9 participants, 81 participant-condition labels, 545 common-valid windows, "
        "the same nine 7-train/1-validation/1-test LOPO folds, and seeds 20260705/20260706/20260707. "
        "Representations are EEG REVE → PCA 3, ECG ECGFounder → PCA 4, Eye InceptionTime → PCA 1, "
        "Head handcrafted → PCA 1, and Video VideoMAE V2 → PCA 3. Each single-modality run uses "
        "the unchanged downstream function, including inner-fold fitting, train-only imputation/scaling/PCA, "
        "Ridge alpha selection, Simplex fitting, correction scaling, and clipping. Singleton Simplex weights are 1.",
        "",
        "`prediction_before_clipping = condition_anchor + predicted_residual`; the final prediction retains "
        "the archived clip to [0,1]. P004/C6 always has zero predicted residual and its fold-local anchor prediction.",
        "",
        "The primary aggregation averages the three final predictions within participant-condition, "
        "then computes each participant’s MAE over nine conditions and averages equally over nine participants. "
        "The archived deletion audit’s mean-of-seed-MAEs aggregation is saved separately. "
        "All five deletion configurations are reused from the validated archive; their primary metrics "
        "are recomputed from OOF predictions using the same aggregation as the new runs.",
        "",
        "## Results",
        "",
        "`modality-only gain = modality-only MAE − condition-only MAE` (negative favors the modality). "
        "`deletion cost = Full-five-minus-modality MAE − Full-five MAE` (positive means deletion worsens prediction).",
        "",
    ]
    for target in TARGETS:
        group = summary[summary.target.eq(target)]
        lines.extend(
            [
                f"### {target.capitalize()}",
                "",
                markdown_table(
                    group,
                    ["modality", *COMPARISON_METRICS],
                    [
                        "Modality",
                        "Condition-only MAE",
                        "Modality-only MAE",
                        "Full-five MAE",
                        "Full-five-minus-modality MAE",
                        "Modality-only gain",
                        "Deletion cost",
                    ],
                ),
                "",
            ]
        )
        winners = group[group.modality_only_gain < 0]
        names = ", ".join(winners.modality)
        lines.extend(
            [f"Modalities beating Condition-only by unrounded mean MAE: **{names or 'none'}**.", ""]
        )
    lines.extend(
        [
            "## Standalone information versus deletion contribution",
            "",
            "Lower modality-only MAE is observed standalone predictive benefit relative to the condition anchor. "
            "Deletion measures incremental contribution after the other four modalities are present and downstream "
            "fitting is repeated. A near-zero deletion effect is not proof that a modality contains no information. "
            "No fixed equivalence or small-effect cutoff is imposed.",
            "",
            "The intervals below are exploratory 95% participant-paired bootstrap intervals (10,000 resamples). "
            "They describe uncertainty across the nine participants; they do not establish equivalence, causal "
            "modality importance, or a new primary RQ2 winner.",
            "",
        ]
    )
    for row in summary.itertuples(index=False):
        prefix = (
            "Observed standalone benefit"
            if row.modality_only_gain < 0
            else "No observed standalone MAE benefit"
        )
        if row.deletion_cost_ci_lower > 0:
            direction = "The deletion interval is above zero."
        elif row.deletion_cost_ci_upper < 0:
            direction = "Deletion improves MAE in this exploratory interval."
        else:
            direction = "The deletion interval spans zero; its direction is uncertain."
        lines.append(
            f"- **{row.modality}, {row.target}:** {prefix}; gain {row.modality_only_gain:+.6f} "
            f"[{row.modality_only_gain_ci_lower:+.6f}, {row.modality_only_gain_ci_upper:+.6f}]. "
            f"Deletion cost {row.deletion_cost:+.6f} "
            f"[{row.deletion_cost_ci_lower:+.6f}, {row.deletion_cost_ci_upper:+.6f}]. {direction}"
        )
    lines.extend(
        [
            "",
            "## Artifacts and audit",
            "",
            "- `aggregate_comparisons.csv`: the primary ten-row comparison and paired intervals.",
            "- `participant_comparisons.csv`: the corresponding 90 participant rows.",
            "- `aggregate_comparisons_seed_mae_average.csv` and `participant_comparisons_seed_mae_average.csv`: alternative aggregation.",
            "- `participant_metrics.csv`: per-seed metrics and both aggregation orders, in original rating points.",
            "- `oof_predictions.csv`: normalized predictions for fresh Full-five, five fresh single-modality runs, and five archived deletions.",
            "- `fusion_details.csv`, `simplex_weights.csv`, `runs/`, and `run_manifest.csv`: fitted selections and run provenance.",
            "- `full_five_reproduction.csv`, `input_manifest.json`, and `SINGLE_MODALITY_DONE.json`: reproduction, checksums, environment, and acceptance checks.",
            "",
            f"Contract hash: `{manifest['contract_hash']}`. Shared Simplex code hash: `{manifest['simplex_code_hash']}`. "
            "All snapshotted inputs, code, and historical results were unchanged after execution.",
            "",
        ]
    )
    (output / "SINGLE_MODALITY_REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def run_analysis(shared_root: Path, ablation_dir: Path, output: Path, expected_hash: str) -> dict:
    """The exclusive mkdir is outside the failure handler to protect existing output."""
    output.mkdir(parents=True, exist_ok=False)
    records: list[dict] = []
    try:
        required_paths = [
            (str(shared_root / name), shared_root / name) for name in REQUIRED_SHARED_INPUTS
        ]
        require(
            all(path.is_file() for _, path in required_paths), "Missing required final RQ2 inputs"
        )
        contract, state, windows_index = _validate_contract(shared_root, expected_hash)
        require(
            contract.contract_payload["targets"]["normalization"] == "(raw_1_to_7 - 1) / 6",
            "Unexpected target normalization; rating-point conversion is not valid",
        )
        window_artifacts = _validate_indexed_artifacts(
            shared_root, windows_index, label="windows_representation"
        )
        family, _, pretrained_artifacts = _load_pretrained_family(shared_root, contract)
        reused, _, baseline_audit = _validate_reused_baselines(shared_root, contract)
        archive_done_path = ablation_dir / "ABLATION_DONE.json"
        archive_done = json.loads(archive_done_path.read_text(encoding="utf-8"))
        require(
            archive_done["status"] == "complete"
            and archive_done["contract_hash"] == contract.contract_hash,
            "Deletion archive is incomplete or uses a different contract",
        )
        require(
            all(check["passed"] for check in archive_done["acceptance_checks"].values()),
            "Deletion archive contains failed acceptance checks",
        )
        archive_paths = [archive_done_path]
        for item in archive_done["output_inventory"]:
            path = (ablation_dir / item["path"]).resolve()
            require(
                path.is_relative_to(ablation_dir), "Deletion inventory path escapes its archive"
            )
            require(file_sha256(path) == item["sha256"], f"Deletion archive hash mismatch: {path}")
            archive_paths.append(path)
        for item in archive_done["code_inventory"]:
            require(
                file_sha256(PROJECT_ROOT / item["path"]) == item["sha256"],
                f"Final RQ2 code differs from deletion archive: {item['path']}",
            )
        archived_oof = pd.read_csv(ablation_dir / "modality_ablation_oof_predictions.csv")
        archived_details = pd.read_csv(ablation_dir / "modality_ablation_fusion_details.csv")
        validate_predictions(archived_oof, contract, ARCHIVED_MODEL_MODALITIES)
        validate_parameters(archived_details, ARCHIVED_MODEL_MODALITIES)
        comparison_columns = OOF_KEYS + PREDICTION_COLUMNS
        archived_reused = archived_oof[archived_oof.model_id.isin(reused.model_id.unique())]
        left = archived_reused.sort_values(OOF_KEYS).reset_index(drop=True)[comparison_columns]
        right = reused.sort_values(OOF_KEYS).reset_index(drop=True)[comparison_columns]
        require(
            left[OOF_KEYS].equals(right[OOF_KEYS])
            and np.allclose(
                left[PREDICTION_COLUMNS], right[PREDICTION_COLUMNS], atol=1e-12, rtol=0
            ),
            "Deletion archive Full-five/no-video predictions differ from final RQ2",
        )
        code_paths = [
            Path(__file__).resolve(),
            PROJECT_ROOT / "scripts/rq2_pipeline.py",
            PROJECT_ROOT / "scripts/run_rq2_wsl.py",
            PROJECT_ROOT / "scripts/run_rq2_modality_ablation.py",
        ]
        code_hash, code_inventory = _hash_inventory([(str(path), path) for path in code_paths])
        simplex_hash = file_sha256(PROJECT_ROOT / "scripts/rq2_pipeline.py")
        paths = {
            path.resolve() for _, path in required_paths + window_artifacts + pretrained_artifacts
        }
        paths.update(archive_paths + code_paths)
        for historical_root in (shared_root / "combined", PROJECT_ROOT / "combined"):
            paths.update(
                path.resolve()
                for path in historical_root.rglob("*")
                if path.is_file() and not path.resolve().is_relative_to(output)
            )
        package = PROJECT_ROOT / "RQ2_final_package_20260823.zip"
        if package.is_file():
            paths.add(package)
        input_hash, inventory = _hash_inventory([(str(path), path) for path in paths])
        manifest = {
            "contract_hash": contract.contract_hash,
            "input_hash": input_hash,
            "input_inventory": inventory,
            "code_hash": code_hash,
            "simplex_code_hash": simplex_hash,
            "code_inventory": code_inventory,
            "package_versions": _package_versions(),
            "threadpools": threadpool_info(),
            "shared_root": str(shared_root),
            "ablation_dir": str(ablation_dir),
            "output_dir": str(output),
            "started_at_utc": utc_now(),
            "baseline_archive_audit": baseline_audit,
            "contract_checks": json_safe(state.checks),
            "seeds": list(EXPECTED_SEEDS),
            "pca_allocation": PCA_ALLOCATION,
            "primary_aggregation": PRIMARY_AGGREGATION,
            "alternative_aggregation": ALTERNATIVE_AGGREGATION,
            "mae_measurement_scale": SCALE,
            "normalized_error_to_rating_points_multiplier": RATING_SPAN,
        }
        _write_json(output / "input_manifest.json", manifest)
        print(f"Preflight passed. New output directory: {output}", flush=True)
        fresh_oof, fresh_details, weights, reproduction = run_experiments(
            contract,
            family,
            reused[reused.model_id.eq(FULL_MODEL)].copy(),
            output,
            code_hash,
            simplex_hash,
            records,
        )
        deletions = archived_oof[~archived_oof.model_id.eq(FULL_MODEL)].copy()
        deletions["result_source"] = "archived_leave_one_modality_out"
        deletions["measurement_scale"] = "normalized_0_to_1"
        oof = (
            pd.concat([fresh_oof, deletions], ignore_index=True)
            .sort_values(OOF_KEYS)
            .reset_index(drop=True)
        )
        details = pd.concat(
            [fresh_details, archived_details[~archived_details.model_id.eq(FULL_MODEL)]],
            ignore_index=True,
        )
        validate_predictions(oof, contract, MODEL_MODALITIES)
        validate_parameters(details, MODEL_MODALITIES)
        archived_weights = []
        for row in archived_details[~archived_details.model_id.eq(FULL_MODEL)].itertuples(
            index=False
        ):
            for modality, weight in json.loads(row.simplex_weights).items():
                archived_weights.append(
                    {
                        "fold": row.fold,
                        "seed": row.seed,
                        "target": row.target,
                        "model_id": row.model_id,
                        "representation_family": "pretrained",
                        "modality": modality,
                        "weight": weight,
                        "active_weight_floor": WEIGHT_FLOOR,
                    }
                )
        weights = pd.concat([weights, pd.DataFrame(archived_weights)], ignore_index=True)
        metrics = participant_metrics(oof)
        paired, summary = build_comparisons(metrics, PRIMARY_AGGREGATION)
        alternative_paired, alternative_summary = build_comparisons(
            metrics, ALTERNATIVE_AGGREGATION
        )
        for name, frame in (
            ("oof_predictions", oof),
            ("fusion_details", details),
            ("simplex_weights", weights),
            ("participant_metrics", metrics),
            ("participant_comparisons", paired),
            ("aggregate_comparisons", summary),
            ("participant_comparisons_seed_mae_average", alternative_paired),
            ("aggregate_comparisons_seed_mae_average", alternative_summary),
        ):
            _write_csv(frame, output / f"{name}.csv")
        after_hash, _ = _hash_inventory([(item["path"], Path(item["path"])) for item in inventory])
        require(
            after_hash == input_hash, "Input, code, or historical result changed during execution"
        )
        write_report(output, summary, reproduction, manifest)
        output_hash, output_inventory = _hash_inventory(
            [(str(path.relative_to(output)), path) for path in output.rglob("*") if path.is_file()]
        )
        done = {
            "status": "complete",
            "completed_at_utc": utc_now(),
            "contract_hash": contract.contract_hash,
            "input_hash": input_hash,
            "code_hash": code_hash,
            "simplex_code_hash": simplex_hash,
            "output_hash": output_hash,
            "output_inventory": output_inventory,
            "acceptance_checks": {
                "fresh_full_five_reproduced_before_singles": bool(reproduction.passed.all()),
                "complete_oof_keys_folds_seeds_targets_anchors_and_fallback": True,
                "locked_representations_pca_and_simplex_parameters": True,
                "inputs_code_and_archived_results_unchanged": after_hash == input_hash,
                "single_modality_oof_rows_2430": int(oof.model_id.isin(SINGLE_MODELS).sum())
                == 2430,
                "primary_comparison_rows_10_and_participant_rows_90": len(summary) == 10
                and len(paired) == 90,
            },
            "row_counts": {
                "oof": len(oof),
                "new_single_modality_oof": int(oof.model_id.isin(SINGLE_MODELS).sum()),
                "participant_metrics": len(metrics),
                "participant_comparisons": len(paired),
                "aggregate_comparisons": len(summary),
                "fusion_details": len(details),
            },
            "primary_aggregation": PRIMARY_AGGREGATION,
            "measurement_scale": SCALE,
        }
        require(all(done["acceptance_checks"].values()), "Final acceptance checks failed")
        _write_json(output / "SINGLE_MODALITY_DONE.json", done)
        print(
            summary[["modality", "target", *COMPARISON_METRICS]].to_string(index=False), flush=True
        )
        return done
    except Exception as exc:
        _write_json(
            output / "SINGLE_MODALITY_ERROR.json",
            {
                "status": "failed",
                "error": str(exc),
                "completed_runs": records,
                "failed_at_utc": utc_now(),
            },
        )
        raise


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shared-root", type=Path, default=SHARED_ROOT)
    parser.add_argument("--ablation-dir", type=Path)
    parser.add_argument("--expected-contract-hash", default=EXPECTED_CONTRACT_HASH)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    args.shared_root = args.shared_root.resolve()
    args.ablation_dir = (
        args.ablation_dir or args.shared_root / "combined/modality_ablation"
    ).resolve()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    args.output_dir = (
        args.output_dir or args.shared_root / "combined" / f"single_modality_{stamp}"
    ).resolve()
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        run_analysis(
            args.shared_root,
            args.ablation_dir,
            args.output_dir,
            args.expected_contract_hash.lower(),
        )
    except Exception as exc:
        print(f"RQ2 single-modality run stopped: {exc}", file=sys.stderr)
        return 2
    print(f"Completed: {args.output_dir / 'SINGLE_MODALITY_REPORT.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
