#!/usr/bin/env python3
"""Independently verify the completed FMQ-9 representation-content audit.

This verifier does not import the audit runner.  It reconstructs seed-averaged
predictions, participant metrics, bootstrap summaries, and the main table from
the saved OOF file, then checks provenance, leakage boundaries, hashes, and a
separate deterministic rerun.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score


PROJECT_ROOT = Path(__file__).resolve().parents[2]
AUDIT_ROOT = PROJECT_ROOT / "artifacts/thesis/rq3"
PARTICIPANTS = ("P003", "P004", "P007", "P008", "P009", "P011", "P012", "P013", "P015")
FAMILIES = ("handcrafted", "temporal_1dcnn", "frozen_pretrained")
FAMILY_LABELS = {
    "handcrafted": "Handcrafted",
    "temporal_1dcnn": "Temporal 1D-CNN",
    "frozen_pretrained": "Frozen pretrained",
}
TASKS = ("intensity", "frequency", "relaxation_residual", "discomfort_residual")
STIMULUS_TASKS = ("intensity", "frequency")
RESPONSE_TASKS = ("relaxation_residual", "discomfort_residual")
TEMPORAL_SEEDS = ("20260705", "20260706", "20260707")
PROBABILITY_COLUMNS = ("class_probability_0", "class_probability_1", "class_probability_2")
CLASS_LEVEL_COLUMNS = ("class_level_0", "class_level_1", "class_level_2")
COMPONENT_COLUMNS = (
    "eeg_pc1",
    "eeg_pc2",
    "eeg_pc3",
    "ecg_pc1",
    "ecg_pc2",
    "ecg_pc3",
    "ecg_pc4",
    "eye_pc1",
    "head_pc1",
    "video_pc1",
    "video_pc2",
    "video_pc3",
)
BOOTSTRAP_REPLICATES = 10000
BOOTSTRAP_SEED = 20260705
TOLERANCE = 1e-12
EXPECTED_EXCLUSION = ("P004", "C6")


class Verification:
    def __init__(self) -> None:
        self.checks: dict[str, dict[str, Any]] = {}
        self.failures: list[str] = []
        self.warnings: list[str] = []

    def check(self, name: str, passed: bool, detail: Any) -> None:
        self.checks[name] = {"passed": bool(passed), "detail": detail}
        if not passed:
            self.failures.append(f"{name}: {detail}")

    def warn(self, message: str) -> None:
        self.warnings.append(message)


def file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def vector_sha256(values: np.ndarray) -> str:
    canonical = np.ascontiguousarray(np.asarray(values, dtype="<f8"))
    return sha256(canonical.tobytes()).hexdigest()


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, default=_json_default)
        + "\n",
        encoding="utf-8",
    )


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def _bool(values: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(values):
        return values.astype(bool)
    return values.astype(str).str.strip().str.lower().isin(("true", "1", "yes"))


def _normalise_seed(frame: pd.DataFrame) -> pd.DataFrame:
    output = frame.copy()
    output["representation_seed"] = (
        output["representation_seed"].astype(str).str.replace(r"\.0$", "", regex=True)
    )
    return output


def independent_seed_average(oof: pd.DataFrame) -> pd.DataFrame:
    eligible = _normalise_seed(oof.loc[_bool(oof["eligible"])]).copy()
    rows: list[dict[str, Any]] = []
    keys = ["representation_family", "probe_target", "fold_id", "participant_id", "condition_id"]
    for key, group in eligible.groupby(keys, sort=False):
        family, task, fold_id, participant, condition = key
        expected = 3 if family == "temporal_1dcnn" else 1
        if len(group) != expected:
            raise ValueError(f"Seed count mismatch for {key}: {len(group)}")
        row: dict[str, Any] = {
            "representation_family": family,
            "probe_target": task,
            "fold_id": int(fold_id),
            "participant_id": participant,
            "condition_id": condition,
            "seed_count": expected,
            "true_value": float(group["true_value"].iloc[0]),
        }
        if task in STIMULUS_TASKS:
            probabilities = group.loc[:, PROBABILITY_COLUMNS].to_numpy(dtype=float).mean(axis=0)
            levels = group.loc[:, CLASS_LEVEL_COLUMNS].iloc[0].to_numpy(dtype=float)
            row.update(
                {
                    "predicted_value": float(levels[int(np.argmax(probabilities))]),
                    "condition_anchor": np.nan,
                    "final_clipped_prediction": np.nan,
                    **{
                        column: float(probabilities[index])
                        for index, column in enumerate(PROBABILITY_COLUMNS)
                    },
                    **{
                        column: float(levels[index])
                        for index, column in enumerate(CLASS_LEVEL_COLUMNS)
                    },
                }
            )
        else:
            anchors = group["condition_anchor"].to_numpy(dtype=float)
            if not np.allclose(anchors, anchors[0], rtol=0.0, atol=0.0):
                raise ValueError(f"Seed-specific anchors differ for {key}")
            residual = float(group["predicted_value"].mean())
            row.update(
                {
                    "predicted_value": residual,
                    "condition_anchor": float(anchors[0]),
                    "final_clipped_prediction": float(np.clip(anchors[0] + residual, 0.0, 1.0)),
                    **{column: np.nan for column in PROBABILITY_COLUMNS},
                    **{column: np.nan for column in CLASS_LEVEL_COLUMNS},
                }
            )
        rows.append(row)
    return pd.DataFrame(rows).sort_values(keys, kind="stable").reset_index(drop=True)


def _class_indexes(values: Iterable[float], levels: np.ndarray) -> np.ndarray:
    array = np.asarray(list(values), dtype=float)
    distances = np.abs(array[:, None] - np.asarray(levels, dtype=float)[None, :])
    indexes = np.argmin(distances, axis=1).astype(int)
    if not np.allclose(array, np.asarray(levels, dtype=float)[indexes], atol=1e-12, rtol=0.0):
        raise ValueError("Stimulus value does not map to a frozen class level")
    return indexes


def independent_participant_metrics(analysis: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (family, task, participant), group in analysis.groupby(
        ["representation_family", "probe_target", "participant_id"], sort=False
    ):
        if task in STIMULUS_TASKS:
            levels = np.sort(group["true_value"].unique().astype(float))
            true_indexes = _class_indexes(group["true_value"], levels)
            predicted_indexes = _class_indexes(group["predicted_value"], levels)
            matrix = confusion_matrix(
                true_indexes, predicted_indexes, labels=np.arange(len(levels))
            )
            value = float(balanced_accuracy_score(true_indexes, predicted_indexes))
            task_values = {
                "main_metric_name": "balanced_accuracy",
                "main_metric_value": value,
                "reference_value": 1.0 / 3.0,
                "balanced_accuracy": value,
                "macro_f1": float(
                    f1_score(
                        true_indexes,
                        predicted_indexes,
                        labels=np.arange(len(levels)),
                        average="macro",
                        zero_division=0,
                    )
                ),
                "confusion_matrix": json.dumps(matrix.tolist()),
                "class_levels": json.dumps(levels.tolist()),
                "probe_mae": np.nan,
                "anchor_mae": np.nan,
                "delta_mae": np.nan,
            }
        else:
            truth = group["true_value"].to_numpy(dtype=float)
            final = group["final_clipped_prediction"].to_numpy(dtype=float)
            anchor = group["condition_anchor"].to_numpy(dtype=float)
            probe_mae = float(np.mean(np.abs(truth - final)))
            anchor_mae = float(np.mean(np.abs(truth - anchor)))
            delta = probe_mae - anchor_mae
            task_values = {
                "main_metric_name": "delta_mae",
                "main_metric_value": delta,
                "reference_value": 0.0,
                "balanced_accuracy": np.nan,
                "macro_f1": np.nan,
                "confusion_matrix": "",
                "class_levels": "",
                "probe_mae": probe_mae,
                "anchor_mae": anchor_mae,
                "delta_mae": delta,
            }
        rows.append(
            {
                "representation_family": family,
                "probe_target": task,
                "participant_id": participant,
                "fold_id": int(group["fold_id"].iloc[0]),
                "condition_count": int(len(group)),
                **task_values,
            }
        )
    return (
        pd.DataFrame(rows)
        .sort_values(["representation_family", "probe_target", "fold_id"], kind="stable")
        .reset_index(drop=True)
    )


def _bootstrap_draws(participant_count: int) -> np.ndarray:
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    return rng.integers(0, participant_count, size=(BOOTSTRAP_REPLICATES, participant_count))


def independent_group_summary(metrics: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (family, task), group in metrics.groupby(
        ["representation_family", "probe_target"], sort=False
    ):
        ordered = group.set_index("participant_id").loc[list(PARTICIPANTS)]
        values = ordered["main_metric_value"].to_numpy(dtype=float)
        bootstrap = values[_bootstrap_draws(len(values))].mean(axis=1)
        low, high = np.quantile(bootstrap, [0.025, 0.975])
        estimate = float(values.mean())
        reference = 1.0 / 3.0 if task in STIMULUS_TASKS else 0.0
        if task in STIMULUS_TASKS:
            category = (
                "descriptively_recoverable"
                if low > reference + TOLERANCE
                else "directional_decoding_pattern"
                if estimate > reference + TOLERANCE
                else "not_recoverable_in_audit"
            )
            metric = "balanced_accuracy"
        else:
            category = (
                "robust_incremental_response_information"
                if high < -TOLERANCE
                else "directional_personal_response_increment"
                if estimate < -TOLERANCE
                else "no_increment_beyond_anchor"
            )
            metric = "delta_mae"
        rows.append(
            {
                "representation_family": family,
                "representation_label": FAMILY_LABELS[family],
                "probe_target": task,
                "metric_name": metric,
                "estimate": estimate,
                "ci95_low": float(low),
                "ci95_high": float(high),
                "reference_value": reference,
                "participant_count": 9,
                "bootstrap_unit": "participant",
                "bootstrap_replicates": BOOTSTRAP_REPLICATES,
                "bootstrap_seed": BOOTSTRAP_SEED,
                "interpretation_category": category,
            }
        )
    return (
        pd.DataFrame(rows)
        .sort_values(["representation_family", "probe_target"], kind="stable")
        .reset_index(drop=True)
    )


def independent_main_table(summary: pd.DataFrame) -> pd.DataFrame:
    labels = {
        "intensity": "Intensity balanced accuracy",
        "frequency": "Frequency balanced accuracy",
        "relaxation_residual": "Relaxation residual ΔMAE",
        "discomfort_residual": "Discomfort residual ΔMAE",
    }
    rows: list[dict[str, Any]] = []
    for family in FAMILIES:
        row: dict[str, Any] = {"Representation": FAMILY_LABELS[family]}
        for task in TASKS:
            value = summary.loc[
                summary["representation_family"].eq(family) & summary["probe_target"].eq(task)
            ].iloc[0]
            row[labels[task]] = (
                f"{float(value.estimate):.4f} "
                f"[{float(value.ci95_low):.4f}, {float(value.ci95_high):.4f}]"
            )
        rows.append(row)
    return pd.DataFrame(rows)


def compare_frames(
    observed: pd.DataFrame,
    expected: pd.DataFrame,
    keys: Sequence[str],
    tolerance: float = TOLERANCE,
) -> tuple[bool, dict[str, Any]]:
    if set(observed.columns) != set(expected.columns):
        return False, {
            "missing_columns": sorted(set(expected.columns) - set(observed.columns)),
            "extra_columns": sorted(set(observed.columns) - set(expected.columns)),
        }
    left = observed.sort_values(list(keys), kind="stable").reset_index(drop=True)
    right = expected.sort_values(list(keys), kind="stable").reset_index(drop=True)
    if len(left) != len(right):
        return False, {"observed_rows": len(left), "expected_rows": len(right)}
    mismatches: dict[str, Any] = {}
    for column in expected.columns:
        if column == "class_levels":
            column_mismatch = 0
            for left_value, right_value in zip(left[column], right[column], strict=True):
                left_text = "" if pd.isna(left_value) else str(left_value)
                right_text = "" if pd.isna(right_value) else str(right_value)
                if not left_text and not right_text:
                    continue
                try:
                    left_levels = np.asarray(json.loads(left_text), dtype=float)
                    right_levels = np.asarray(json.loads(right_text), dtype=float)
                    equal = np.allclose(
                        left_levels, right_levels, atol=tolerance, rtol=0.0, equal_nan=True
                    )
                except (ValueError, TypeError, json.JSONDecodeError):
                    equal = left_text == right_text
                if not equal:
                    column_mismatch += 1
            if column_mismatch:
                mismatches[column] = column_mismatch
            continue
        if pd.api.types.is_numeric_dtype(left[column]) and pd.api.types.is_numeric_dtype(
            right[column]
        ):
            left_values = pd.to_numeric(left[column], errors="coerce").to_numpy(dtype=float)
            right_values = pd.to_numeric(right[column], errors="coerce").to_numpy(dtype=float)
            if not np.allclose(left_values, right_values, atol=tolerance, rtol=0.0, equal_nan=True):
                difference = np.abs(left_values - right_values)
                finite = difference[np.isfinite(difference)]
                mismatches[column] = float(finite.max()) if finite.size else "NaN mismatch"
        else:
            left_values = left[column].fillna("").astype(str).to_numpy()
            right_values = right[column].fillna("").astype(str).to_numpy()
            if not np.array_equal(left_values, right_values):
                mismatches[column] = int(np.sum(left_values != right_values))
    return not mismatches, mismatches


def verify_source_hashes(audit_root: Path, verification: Verification) -> dict[str, str]:
    payload = json.loads((audit_root / "manifests/source_hashes.json").read_text(encoding="utf-8"))
    observed: dict[str, str] = {}
    failures: list[dict[str, str]] = []
    for record in payload["files"]:
        path = Path(record["path"])
        if not path.is_file():
            failures.append({"path": str(path), "reason": "missing"})
            continue
        digest = file_sha256(path)
        observed[str(path)] = digest
        if digest != str(record["sha256"]):
            failures.append({"path": str(path), "reason": "hash_mismatch"})
    verification.check(
        "source_file_hashes_reproduce",
        not failures,
        {"checked_records": len(payload["files"]), "failures": failures[:10]},
    )
    return observed


def verify_contract_and_keys(
    audit_root: Path, verification: Verification
) -> tuple[str, list[dict[str, str]]]:
    contract_path = audit_root / "contract/representation_audit_contract.json"
    contract_hash = file_sha256(contract_path)
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    verification.check(
        "audit_contract_expected_scope",
        contract["scope"]["rating_units"] == 81
        and contract["scope"]["source_windows"] == 567
        and contract["scope"]["common_valid_windows"] == 545
        and contract["scope"]["representation_eligible_units"] == 80,
        contract["scope"],
    )
    keys = pd.read_csv(audit_root / "manifests/input_keys.csv")
    condition = (
        keys.groupby(["participant_id", "condition_id"], sort=False)
        .agg(
            eligible=("representation_eligible", "first"),
            common=("common_valid_window", "sum"),
            source=("source_window", "sum"),
        )
        .reset_index()
    )
    excluded = condition.loc[~_bool(condition["eligible"]), ["participant_id", "condition_id"]]
    excluded_list = excluded.to_dict(orient="records")
    verification.check(
        "input_key_manifest_counts",
        len(keys) == 567
        and int(_bool(keys["common_valid_window"]).sum()) == 545
        and len(condition) == 81
        and int(_bool(condition["eligible"]).sum()) == 80,
        {
            "source_rows": len(keys),
            "common_valid": int(_bool(keys["common_valid_window"]).sum()),
            "conditions": len(condition),
            "eligible": int(_bool(condition["eligible"]).sum()),
        },
    )
    verification.check(
        "p004_c6_only_exclusion",
        excluded_list == [{"participant_id": "P004", "condition_id": "C6"}],
        excluded_list,
    )
    verification.check(
        "explicit_window_keys_unique",
        not keys.duplicated(["participant_id", "condition_id", "window_id"]).any(),
        int(keys.duplicated(["participant_id", "condition_id", "window_id"]).sum()),
    )
    fold_roles = pd.read_csv(audit_root / "contract/fold_roles.csv")
    fold_counts = fold_roles.groupby(["fold_index", "role"]).size().unstack(fill_value=0)
    verification.check(
        "fold_roles_nine_7_1_1",
        len(fold_counts) == 9
        and (fold_counts["train"] == 7).all()
        and (fold_counts["validation"] == 1).all()
        and (fold_counts["test"] == 1).all(),
        fold_counts.to_dict(),
    )
    return contract_hash, excluded_list


def verify_provenance(audit_root: Path, verification: Verification) -> bool:
    provenance = pd.read_csv(audit_root / "manifests/representation_provenance.csv")
    family_counts = provenance.groupby("representation_family").size().to_dict()
    verification.check(
        "representation_provenance_145_groups",
        family_counts == {"frozen_pretrained": 5, "handcrafted": 5, "temporal_1dcnn": 135},
        family_counts,
    )
    explicit = _bool(provenance["explicit_condition_context"])
    complete = _bool(provenance["provenance_complete"])
    verification.check(
        "context_origin_recorded",
        complete.all()
        and not explicit.any()
        and provenance["audit_mode"].eq("sensor_derived").all(),
        {
            "complete": int(complete.sum()),
            "explicit_context": int(explicit.sum()),
            "modes": provenance["audit_mode"].value_counts().to_dict(),
        },
    )
    supervised = _bool(provenance["encoder_target_supervised"])
    temporal = provenance["representation_family"].eq("temporal_1dcnn")
    verification.check(
        "temporal_supervision_disclosed",
        supervised.eq(temporal).all()
        and provenance.loc[temporal, "encoder_supervision_targets"]
        .str.contains("relaxation_residual")
        .all()
        and provenance.loc[temporal, "encoder_supervision_targets"]
        .str.contains("discomfort_residual")
        .all(),
        {"supervised_groups": int(supervised.sum())},
    )
    return bool(explicit.any() or not complete.all())


def verify_fit_manifest(audit_root: Path, verification: Verification) -> pd.DataFrame:
    fits = _normalise_seed(pd.read_csv(audit_root / "outputs/fit_manifest.csv"))
    fold_roles = pd.read_csv(audit_root / "contract/fold_roles.csv")
    verification.check(
        "completed_fit_count_180",
        len(fits) == 180 and fits["fit_status"].eq("complete").all(),
        {"rows": len(fits), "status": fits["fit_status"].value_counts().to_dict()},
    )
    expected_counts = {
        "handcrafted": 36,
        "frozen_pretrained": 36,
        "temporal_1dcnn": 108,
    }
    verification.check(
        "fit_family_counts",
        fits.groupby("representation_family").size().to_dict() == expected_counts,
        fits.groupby("representation_family").size().to_dict(),
    )
    unique_fit = ["representation_family", "representation_seed", "probe_target", "fold_id"]
    verification.check(
        "fit_units_unique",
        not fits.duplicated(unique_fit).any(),
        int(fits.duplicated(unique_fit).sum()),
    )
    leakage_errors: list[str] = []
    tie_errors: list[str] = []
    for row in fits.itertuples(index=False):
        fold = fold_roles.loc[fold_roles["fold_index"].eq(int(row.fold_id))]
        train = tuple(fold.loc[fold["role"].eq("train"), "participant"].astype(str))
        validation = str(fold.loc[fold["role"].eq("validation"), "participant"].iloc[0])
        test = str(fold.loc[fold["role"].eq("test"), "participant"].iloc[0])
        recorded_train = tuple(str(row.train_participants).split(";"))
        if set(recorded_train) != set(train):
            leakage_errors.append(f"fold {row.fold_id} train set")
        for field in (
            "imputation_fit_participants",
            "scaling_fit_participants",
            "pca_fit_participants",
            "probe_scaler_fit_participants",
            "probe_model_fit_participants",
        ):
            if set(str(getattr(row, field)).split(";")) != set(train):
                leakage_errors.append(f"fold {row.fold_id} {field}")
        if (
            str(row.validation_participant) != validation
            or str(row.hyperparameter_selection_participant) != validation
            or str(row.test_participant) != test
            or bool(row.validation_merged_into_training)
            or bool(row.test_used_for_preprocessing)
            or bool(row.test_used_for_model_fitting)
            or bool(row.test_used_for_hyperparameter_selection)
        ):
            leakage_errors.append(f"fold {row.fold_id} role boundary")
        candidates = json.loads(row.candidate_results)
        if row.probe_target in STIMULUS_TASKS:
            expected = min(
                candidates, key=lambda value: (-float(value["validation_score"]), float(value["C"]))
            )
            if not np.isclose(
                float(row.selected_hyperparameter), float(expected["C"]), atol=0.0, rtol=0.0
            ):
                tie_errors.append(f"{row.representation_family}/{row.fold_id}/{row.probe_target}")
        else:
            expected = min(
                candidates,
                key=lambda value: (float(value["validation_mae"]), -float(value["alpha"])),
            )
            if not np.isclose(
                float(row.selected_hyperparameter), float(expected["alpha"]), atol=0.0, rtol=0.0
            ):
                tie_errors.append(f"{row.representation_family}/{row.fold_id}/{row.probe_target}")
    verification.check("no_test_or_validation_leakage", not leakage_errors, leakage_errors[:20])
    verification.check("hyperparameter_tie_breaks_recompute", not tie_errors, tie_errors[:20])
    convergence = fits["convergence_status"].isin(("converged", "closed_form_complete"))
    verification.check(
        "probe_convergence_recorded",
        convergence.all(),
        fits.loc[
            ~convergence,
            [
                "representation_family",
                "representation_seed",
                "fold_id",
                "probe_target",
                "convergence_status",
            ],
        ].to_dict(orient="records"),
    )
    return fits


def verify_vectors_and_oof(
    audit_root: Path, contract_hash: str, verification: Verification
) -> pd.DataFrame:
    oof = _normalise_seed(pd.read_csv(audit_root / "outputs/oof_probe_predictions.csv"))
    vectors = _normalise_seed(
        pd.read_csv(audit_root / "outputs/pre_fusion_vectors.csv", float_precision="round_trip")
    )
    oof_eligible = _bool(oof["eligible"])
    vector_eligible = _bool(vectors["eligible"])
    verification.check(
        "oof_expected_rows",
        len(oof) == 1620 and int(oof_eligible.sum()) == 1600,
        {"rows": len(oof), "eligible": int(oof_eligible.sum())},
    )
    oof_key = [
        "representation_family",
        "representation_seed",
        "probe_target",
        "fold_id",
        "participant_id",
        "condition_id",
    ]
    verification.check(
        "oof_keys_unique", not oof.duplicated(oof_key).any(), int(oof.duplicated(oof_key).sum())
    )
    excluded = oof.loc[~oof_eligible]
    excluded_keys = set(
        map(tuple, excluded[["participant_id", "condition_id"]].to_numpy(dtype=str))
    )
    verification.check(
        "oof_exclusion_is_p004_c6",
        len(excluded) == 20
        and excluded_keys == {EXPECTED_EXCLUSION}
        and excluded["exclusion_reason"].eq("all_missing_common_windows").all(),
        {"rows": len(excluded), "keys": sorted(excluded_keys)},
    )
    finite_columns = ["true_value", "predicted_value"]
    finite = np.isfinite(oof.loc[oof_eligible, finite_columns].to_numpy(dtype=float)).all()
    response = oof_eligible & oof["probe_target"].isin(RESPONSE_TASKS)
    stimulus = oof_eligible & oof["probe_target"].isin(STIMULUS_TASKS)
    finite = (
        finite
        and np.isfinite(
            oof.loc[
                response, ["condition_anchor", "final_clipped_prediction", "true_residual"]
            ].to_numpy(dtype=float)
        ).all()
    )
    finite = (
        finite and np.isfinite(oof.loc[stimulus, PROBABILITY_COLUMNS].to_numpy(dtype=float)).all()
    )
    verification.check("eligible_predictions_finite", bool(finite), finite_columns)
    probability_sums = oof.loc[stimulus, PROBABILITY_COLUMNS].to_numpy(dtype=float).sum(axis=1)
    verification.check(
        "stimulus_probabilities_sum_to_one",
        np.allclose(probability_sums, 1.0, atol=TOLERANCE, rtol=0.0),
        float(np.max(np.abs(probability_sums - 1.0))),
    )
    verification.check(
        "contract_hash_propagated",
        oof["contract_hash"].eq(contract_hash).all()
        and vectors["contract_hash"].eq(contract_hash).all(),
        {
            "oof": oof["contract_hash"].unique().tolist(),
            "vectors": vectors["contract_hash"].unique().tolist(),
        },
    )
    verification.check(
        "prefusion_vector_inventory",
        len(vectors) == 3645
        and int(vector_eligible.sum()) == 3600
        and len(COMPONENT_COLUMNS) == 12,
        {"rows": len(vectors), "eligible": int(vector_eligible.sum())},
    )
    hash_errors: list[dict[str, Any]] = []
    for row in vectors.loc[vector_eligible].itertuples(index=False):
        values = np.asarray([getattr(row, column) for column in COMPONENT_COLUMNS], dtype=float)
        if vector_sha256(values) != str(row.input_vector_hash):
            hash_errors.append(
                {
                    "family": row.representation_family,
                    "seed": row.representation_seed,
                    "fold": row.fold_id,
                    "participant": row.participant_id,
                    "condition": row.condition_id,
                }
            )
    verification.check("prefusion_vector_hashes_recompute", not hash_errors, hash_errors[:10])
    vector_test = vectors.loc[vectors["split_role"].eq("test")]
    join_key = [
        "representation_family",
        "representation_seed",
        "fold_id",
        "participant_id",
        "condition_id",
    ]
    joined = oof.merge(
        vector_test[join_key + ["input_vector_hash"]],
        on=join_key,
        how="left",
        validate="many_to_one",
        suffixes=("_oof", "_vector"),
    )
    matching_hash = (
        joined.loc[_bool(joined["eligible"]), "input_vector_hash_oof"].astype(str).to_numpy()
        == joined.loc[_bool(joined["eligible"]), "input_vector_hash_vector"].astype(str).to_numpy()
    ).all()
    verification.check(
        "oof_to_prefusion_hash_join", bool(matching_hash) and len(joined) == len(oof), len(joined)
    )
    verification.check(
        "probe_input_schema_has_only_12_components",
        tuple(column for column in vectors.columns if column in COMPONENT_COLUMNS)
        == COMPONENT_COLUMNS,
        [column for column in vectors.columns if column in COMPONENT_COLUMNS],
    )
    return oof


def verify_metrics_and_table(
    audit_root: Path, oof: pd.DataFrame, verification: Verification
) -> None:
    analysis = independent_seed_average(oof)
    saved_analysis = pd.read_csv(audit_root / "outputs/seed_averaged_predictions.csv")
    passed, detail = compare_frames(
        saved_analysis,
        analysis,
        ["representation_family", "probe_target", "fold_id", "participant_id", "condition_id"],
    )
    verification.check("seed_averaged_predictions_recompute", passed, detail)
    metrics = independent_participant_metrics(analysis)
    saved_metrics = pd.read_csv(audit_root / "outputs/participant_metrics.csv")
    passed, detail = compare_frames(
        saved_metrics,
        metrics,
        ["representation_family", "probe_target", "participant_id"],
    )
    verification.check("participant_metrics_recompute", passed, detail)
    fold_metrics = pd.read_csv(audit_root / "outputs/fold_metrics.csv")
    passed_fold, detail_fold = compare_frames(
        fold_metrics,
        metrics,
        ["representation_family", "probe_target", "participant_id"],
    )
    verification.check(
        "family_task_fold_cells_108", passed_fold and len(fold_metrics) == 108, detail_fold
    )
    summary = independent_group_summary(metrics)
    saved_summary = pd.read_csv(audit_root / "outputs/group_summary.csv")
    passed, detail = compare_frames(
        saved_summary,
        summary,
        ["representation_family", "probe_target"],
    )
    verification.check("group_summary_bootstrap_recompute", passed and len(summary) == 12, detail)
    table = independent_main_table(summary)
    saved_table = pd.read_csv(audit_root / "outputs/main_table.csv")
    passed, detail = compare_frames(saved_table, table, ["Representation"])
    verification.check(
        "main_table_3_by_4_recompute", passed and saved_table.shape == (3, 5), detail
    )
    report_text = (audit_root / "REPRESENTATION_AUDIT_REPORT.md").read_text(encoding="utf-8")
    table_values = [
        str(value) for column in saved_table.columns[1:] for value in saved_table[column]
    ]
    verification.check(
        "report_numbers_match_main_table",
        all(value in report_text for value in table_values),
        {"main_cells": len(table_values)},
    )
    interpretation_path = audit_root / "SCIENTIFIC_INTERPRETATION_FREEZE.md"
    interpretation_text = (
        interpretation_path.read_text(encoding="utf-8") if interpretation_path.is_file() else ""
    )
    categories = saved_summary["interpretation_category"].astype(str).tolist()
    verification.check(
        "scientific_interpretation_freeze_complete",
        interpretation_path.is_file()
        and all(category in interpretation_text for category in categories)
        and "## Observed" in interpretation_text
        and "## Interpretation" in interpretation_text
        and "## Unknown" in interpretation_text,
        {"path": str(interpretation_path), "categories": len(categories)},
    )
    plot_data = pd.read_csv(audit_root / "outputs/plot_data.csv")
    verification.check(
        "plot_data_complete",
        len(plot_data.loc[plot_data["record_type"].eq("group")]) == 12
        and len(plot_data.loc[plot_data["record_type"].eq("participant")]) == 108,
        plot_data["record_type"].value_counts().to_dict(),
    )
    verification.check(
        "main_figures_exist",
        (audit_root / "outputs/figure_representation_content_audit.png").is_file()
        and (audit_root / "outputs/figure_representation_content_audit.pdf").is_file(),
        "png+pdf",
    )
    confusion = pd.read_csv(audit_root / "outputs/confusion_matrices.csv")
    pooled = confusion.loc[confusion["participant_id"].eq("pooled")]
    pooled_totals = pooled.groupby(["representation_family", "probe_target"])["count"].sum()
    verification.check(
        "confusion_matrices_complete",
        len(confusion) == 3 * 2 * 10 * 9 and set(pooled_totals.astype(int)) == {80},
        {
            "rows": len(confusion),
            "pooled_totals": [
                {
                    "representation_family": str(key[0]),
                    "probe_target": str(key[1]),
                    "count": int(value),
                }
                for key, value in pooled_totals.items()
            ],
        },
    )
    stability = pd.read_csv(audit_root / "outputs/temporal_seed_stability.csv")
    verification.check(
        "temporal_seed_stability_complete",
        len(stability) == 3 * 4 * 9,
        {"rows": len(stability)},
    )


def verify_reproduction(
    audit_root: Path,
    reproduction_root: Path | None,
    verification: Verification,
) -> dict[str, Any]:
    if reproduction_root is None:
        verification.check(
            "fixed_environment_reproduction", False, "--reproduction-root was not supplied"
        )
        return {"performed": False}
    files = (
        "oof_probe_predictions.csv",
        "fit_manifest.csv",
        "pre_fusion_vectors.csv",
        "seed_averaged_predictions.csv",
        "fold_metrics.csv",
        "participant_metrics.csv",
        "group_summary.csv",
        "main_table.csv",
        "confusion_matrices.csv",
        "temporal_seed_stability.csv",
        "plot_data.csv",
    )
    failures: dict[str, Any] = {}
    compared: dict[str, str] = {}
    for name in files:
        left_path = audit_root / "outputs" / name
        right_path = reproduction_root / "outputs" / name
        if not right_path.is_file():
            failures[name] = "missing"
            continue
        left = pd.read_csv(left_path)
        right = pd.read_csv(right_path)
        keys = [
            column
            for column in (
                "representation_family",
                "representation_seed",
                "probe_target",
                "fold_id",
                "participant_id",
                "condition_id",
                "record_type",
                "Representation",
                "true_level",
                "predicted_level",
            )
            if column in left.columns and column in right.columns
        ]
        if not keys:
            keys = [left.columns[0]]
        passed, detail = compare_frames(left, right, keys)
        if not passed:
            failures[name] = detail
        else:
            compared[name] = file_sha256(left_path)
    verification.check(
        "fixed_environment_reproduction",
        not failures and len(compared) == len(files),
        {"compared": len(compared), "failures": failures},
    )
    return {
        "performed": True,
        "reproduction_root": str(reproduction_root),
        "compared_files": compared,
        "tolerance": TOLERANCE,
        "failures": failures,
    }


def _code_hash(audit_root: Path) -> tuple[str, dict[str, str]]:
    paths = [
        PROJECT_ROOT / "analysis/thesis/run_representation_audit.py",
        PROJECT_ROOT / "analysis/thesis/verify_representation_audit.py",
        PROJECT_ROOT / "tests/test_representation_audit.py",
    ]
    per_file = {
        str(
            path.relative_to(audit_root)
            if path.is_relative_to(audit_root)
            else path.relative_to(PROJECT_ROOT)
        ): file_sha256(path)
        for path in paths
    }
    digest = sha256()
    for name, value in sorted(per_file.items()):
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(bytes.fromhex(value))
    return digest.hexdigest(), per_file


def _update_report_status(audit_root: Path, status: str) -> None:
    path = audit_root / "REPRESENTATION_AUDIT_REPORT.md"
    text = path.read_text(encoding="utf-8")
    text = text.replace(
        "Status before independent verification: **COMPLETE, VERIFICATION PENDING**",
        f"Final independently verified status: **{status}**",
    )
    marker = "\n## Independent verification\n"
    if marker not in text:
        text += (
            f"{marker}\nThe independent verifier assigned **{status}**. Detailed gate checks, "
            "source hashes, and deterministic rerun comparisons are recorded in "
            "`outputs/verifier_report.json` and `REP_AUDIT_DONE.json`.\n"
        )
    path.write_text(text, encoding="utf-8")


def verify(audit_root: Path, reproduction_root: Path | None) -> dict[str, Any]:
    verification = Verification()
    contract_hash, excluded_keys = verify_contract_and_keys(audit_root, verification)
    context_limited = verify_provenance(audit_root, verification)
    source_hashes = verify_source_hashes(audit_root, verification)
    fits = verify_fit_manifest(audit_root, verification)
    oof = verify_vectors_and_oof(audit_root, contract_hash, verification)
    verify_metrics_and_table(audit_root, oof, verification)
    reproduction = verify_reproduction(audit_root, reproduction_root, verification)

    if verification.failures:
        status = "FAIL"
    elif context_limited:
        status = "CONDITIONAL_PASS"
    else:
        status = "PASS"
    _update_report_status(audit_root, status)

    code_hash, code_files = _code_hash(audit_root)
    plot_data_path = audit_root / "outputs/plot_data.csv"
    report_payload = {
        "schema_version": "representation_audit_verifier_v1",
        "overall_status": status,
        "checks": verification.checks,
        "failure_count": len(verification.failures),
        "failures": verification.failures,
        "warnings": verification.warnings,
        "floating_point_tolerance": TOLERANCE,
        "reproducibility": reproduction,
    }
    write_json(audit_root / "outputs/verifier_report.json", report_payload)
    done = {
        "overall_status": status,
        "contract_hash": contract_hash,
        "parent_contract_hash": json.loads(
            (audit_root / "contract/representation_audit_contract.json").read_text(encoding="utf-8")
        )["parent_rq2_contract_hash"],
        "source_file_hashes": source_hashes,
        "source_hashes_manifest_hash": file_sha256(audit_root / "manifests/source_hashes.json"),
        "code_hash": code_hash,
        "code_file_hashes": code_files,
        "participant_list": list(PARTICIPANTS),
        "eligible_participant_condition_count": 80,
        "excluded_key_list": excluded_keys,
        "completed_fit_count": int(len(fits)),
        "family_task_fold_result_count": 108,
        "leakage_checks": {
            name: value
            for name, value in verification.checks.items()
            if "leakage" in name or "fit_" in name or "prefusion" in name or "context" in name
        },
        "reproducibility_checks": reproduction,
        "main_table_hash": file_sha256(audit_root / "outputs/main_table.csv"),
        "figure_source_data_hash": file_sha256(plot_data_path),
        "figure_png_hash": file_sha256(
            audit_root / "outputs/figure_representation_content_audit.png"
        ),
        "figure_pdf_hash": file_sha256(
            audit_root / "outputs/figure_representation_content_audit.pdf"
        ),
        "scientific_interpretation_freeze_hash": file_sha256(
            audit_root / "SCIENTIFIC_INTERPRETATION_FREEZE.md"
        ),
        "verifier_report_hash": file_sha256(audit_root / "outputs/verifier_report.json"),
        "warnings": verification.warnings,
        "failures": verification.failures,
    }
    write_json(audit_root / "REP_AUDIT_DONE.json", done)
    return done


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-root", type=Path, default=AUDIT_ROOT)
    parser.add_argument("--reproduction-root", type=Path)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        payload = verify(args.audit_root, args.reproduction_root)
    except Exception as error:
        payload = {
            "overall_status": "FAIL",
            "error_type": type(error).__name__,
            "error": str(error),
        }
        write_json(args.audit_root / "REP_AUDIT_DONE.json", payload)
        print(json.dumps(payload, indent=2, sort_keys=True), file=sys.stderr)
        return 2
    print(
        json.dumps(
            {
                "overall_status": payload["overall_status"],
                "completed_fit_count": payload["completed_fit_count"],
                "main_table_hash": payload["main_table_hash"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0 if payload["overall_status"] in ("PASS", "CONDITIONAL_PASS") else 2


if __name__ == "__main__":
    raise SystemExit(main())
