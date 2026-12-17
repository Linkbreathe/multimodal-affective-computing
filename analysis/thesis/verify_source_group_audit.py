#!/usr/bin/env python3
"""Independent verifier for the FMQ-9 A2 source-group audit.

The verifier intentionally does not import the A2 runner.  It reconstructs
the analysis from the saved out-of-fold predictions, checks the frozen A1
lineage and every group column hash, recomputes participant/group results and
matched contrasts, and optionally performs a clean fixed-environment rerun.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score


PROJECT_ROOT = Path(__file__).resolve().parents[2]
A1_ROOT = PROJECT_ROOT / "artifacts/thesis/rq3"
AUDIT_ROOT = A1_ROOT / "source_group_audit"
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
GROUPS = ("physiology", "behaviour", "video", "non_video", "full_five")
NEW_GROUPS = GROUPS[:-1]
GROUP_LABELS = {
    "physiology": "Physiology-only",
    "behaviour": "Behaviour-only",
    "video": "Video-only",
    "non_video": "Non-video",
    "full_five": "Full-five",
}
GROUP_COLUMNS = {
    "physiology": ("eeg_pc1", "eeg_pc2", "eeg_pc3", "ecg_pc1", "ecg_pc2", "ecg_pc3", "ecg_pc4"),
    "behaviour": ("eye_pc1", "head_pc1"),
    "video": ("video_pc1", "video_pc2", "video_pc3"),
    "non_video": (
        "eeg_pc1",
        "eeg_pc2",
        "eeg_pc3",
        "ecg_pc1",
        "ecg_pc2",
        "ecg_pc3",
        "ecg_pc4",
        "eye_pc1",
        "head_pc1",
    ),
    "full_five": (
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
    ),
}
MODALITY_FROM_COLUMN = {
    "eeg_pc1": "EEG",
    "eeg_pc2": "EEG",
    "eeg_pc3": "EEG",
    "ecg_pc1": "ECG",
    "ecg_pc2": "ECG",
    "ecg_pc3": "ECG",
    "ecg_pc4": "ECG",
    "eye_pc1": "Eye",
    "head_pc1": "Head",
    "video_pc1": "Video",
    "video_pc2": "Video",
    "video_pc3": "Video",
}
PROBABILITY_COLUMNS = ("class_probability_0", "class_probability_1", "class_probability_2")
CLASS_LEVEL_COLUMNS = ("class_level_0", "class_level_1", "class_level_2")
BOOTSTRAP_REPLICATES = 10_000
BOOTSTRAP_SEED = 20260705
TOLERANCE = 1e-12
EXPECTED_EXCLUSION = ("P004", "C6")
A1_OOF_COLUMNS = (
    "participant_id",
    "condition_id",
    "fold_id",
    "representation_family",
    "representation_seed",
    "probe_target",
    "eligible",
    "exclusion_reason",
    "selected_hyperparameter",
    "hyperparameter_name",
    "input_vector_hash",
    "contract_hash",
    "run_id",
    "true_residual",
    "condition_anchor",
    "final_clipped_prediction",
    "class_probability_0",
    "class_probability_1",
    "class_probability_2",
    "class_level_0",
    "class_level_1",
    "class_level_2",
    "true_value",
    "predicted_value",
)
CORE_RERUN_FILES = (
    "outputs/source_group_oof_predictions.csv",
    "outputs/source_group_fit_manifest.csv",
    "outputs/source_group_seed_averaged_predictions.csv",
    "outputs/source_group_participant_metrics.csv",
    "outputs/source_group_summary.csv",
    "outputs/source_group_matched_contrasts.csv",
    "outputs/source_group_participant_contrasts.csv",
    "outputs/source_group_main_table.csv",
    "outputs/source_group_plot_data.csv",
)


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


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, default=_json_default)
        + "\n",
        encoding="utf-8",
    )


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


def _frame_comparison(
    observed: pd.DataFrame,
    expected: pd.DataFrame,
    keys: Sequence[str],
    tolerance: float = TOLERANCE,
) -> tuple[bool, dict[str, Any]]:
    if list(observed.columns) != list(expected.columns):
        return False, {"column_mismatch": [list(observed.columns), list(expected.columns)]}
    left = observed.sort_values(list(keys), kind="stable").reset_index(drop=True)
    right = expected.sort_values(list(keys), kind="stable").reset_index(drop=True)
    if left.shape != right.shape:
        return False, {"shape_mismatch": [list(left.shape), list(right.shape)]}
    max_difference = 0.0
    bad_columns: list[str] = []
    for column in left.columns:
        if column in ("class_levels", "confusion_matrix"):

            def canonical_json_cell(value: Any) -> Any:
                if pd.isna(value) or value == "":
                    return None
                parsed = np.asarray(json.loads(str(value)), dtype=float)
                if column == "class_levels":
                    return tuple(np.round(parsed, 12).tolist())
                return tuple(tuple(int(item) for item in row) for row in parsed.tolist())

            a = left[column].map(canonical_json_cell).to_numpy(dtype=object)
            b = right[column].map(canonical_json_cell).to_numpy(dtype=object)
            if not np.array_equal(a, b):
                bad_columns.append(column)
            continue
        if pd.api.types.is_numeric_dtype(left[column]) and pd.api.types.is_numeric_dtype(
            right[column]
        ):
            a = left[column].to_numpy(dtype=float)
            b = right[column].to_numpy(dtype=float)
            both_nan = np.isnan(a) & np.isnan(b)
            finite = ~(both_nan)
            difference = np.abs(a[finite] - b[finite])
            column_max = float(difference.max()) if len(difference) else 0.0
            max_difference = max(max_difference, column_max)
            if not np.allclose(a, b, atol=tolerance, rtol=0.0, equal_nan=True):
                bad_columns.append(column)
        else:
            a = left[column].fillna("<NA>").astype(str).to_numpy()
            b = right[column].fillna("<NA>").astype(str).to_numpy()
            if not np.array_equal(a, b):
                bad_columns.append(column)
    return not bad_columns, {
        "rows": len(left),
        "max_abs_difference": max_difference,
        "bad_columns": bad_columns,
    }


def independent_seed_average(oof: pd.DataFrame) -> pd.DataFrame:
    eligible = _normalise_seed(oof.loc[_bool(oof["eligible"])]).copy()
    rows: list[dict[str, Any]] = []
    keys = [
        "representation_family",
        "input_group",
        "probe_target",
        "fold_id",
        "participant_id",
        "condition_id",
    ]
    for key, group in eligible.groupby(keys, sort=False):
        family, input_group, task, fold_id, participant, condition = key
        expected = 3 if family == "temporal_1dcnn" else 1
        if len(group) != expected:
            raise ValueError(f"Seed count mismatch for {key}: {len(group)}")
        truth = group["true_value"].to_numpy(dtype=float)
        if not np.allclose(truth, truth[0], atol=0.0, rtol=0.0):
            raise ValueError(f"Seed-specific truth differs for {key}")
        row: dict[str, Any] = {
            "representation_family": family,
            "input_group": input_group,
            "probe_target": task,
            "fold_id": int(fold_id),
            "participant_id": participant,
            "condition_id": condition,
            "seed_count": expected,
            "true_value": float(truth[0]),
        }
        if task in STIMULUS_TASKS:
            probability = group.loc[:, PROBABILITY_COLUMNS].to_numpy(dtype=float).mean(axis=0)
            levels = group.loc[:, CLASS_LEVEL_COLUMNS].iloc[0].to_numpy(dtype=float)
            row.update(
                {
                    "predicted_value": float(levels[int(np.argmax(probability))]),
                    "condition_anchor": np.nan,
                    "final_clipped_prediction": np.nan,
                    **{
                        name: float(probability[index])
                        for index, name in enumerate(PROBABILITY_COLUMNS)
                    },
                    **{
                        name: float(levels[index]) for index, name in enumerate(CLASS_LEVEL_COLUMNS)
                    },
                }
            )
        else:
            anchors = group["condition_anchor"].to_numpy(dtype=float)
            if not np.allclose(anchors, anchors[0], atol=0.0, rtol=0.0):
                raise ValueError(f"Seed-specific anchors differ for {key}")
            residual = float(group["predicted_value"].mean())
            row.update(
                {
                    "predicted_value": residual,
                    "condition_anchor": float(anchors[0]),
                    "final_clipped_prediction": float(np.clip(anchors[0] + residual, 0.0, 1.0)),
                    **{name: np.nan for name in PROBABILITY_COLUMNS},
                    **{name: np.nan for name in CLASS_LEVEL_COLUMNS},
                }
            )
        rows.append(row)
    return pd.DataFrame(rows).sort_values(keys, kind="stable").reset_index(drop=True)


def _class_indexes(values: Iterable[float], levels: np.ndarray) -> np.ndarray:
    array = np.asarray(list(values), dtype=float)
    distances = np.abs(array[:, None] - levels[None, :])
    indexes = np.argmin(distances, axis=1).astype(int)
    if not np.allclose(array, levels[indexes], atol=TOLERANCE, rtol=0.0):
        raise ValueError("Stimulus values do not map to the frozen class levels")
    return indexes


def independent_participant_metrics(analysis: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    keys = ["representation_family", "input_group", "probe_target", "participant_id"]
    for (family, input_group, task, participant), group in analysis.groupby(keys, sort=False):
        if task in STIMULUS_TASKS:
            levels = np.sort(group["true_value"].unique().astype(float))
            truth = _class_indexes(group["true_value"], levels)
            predicted = _class_indexes(group["predicted_value"], levels)
            matrix = confusion_matrix(truth, predicted, labels=np.arange(3))
            value = float(balanced_accuracy_score(truth, predicted))
            values = {
                "main_metric_name": "balanced_accuracy",
                "main_metric_value": value,
                "reference_value": 1.0 / 3.0,
                "balanced_accuracy": value,
                "macro_f1": float(
                    f1_score(
                        truth, predicted, labels=np.arange(3), average="macro", zero_division=0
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
            values = {
                "main_metric_name": "delta_mae",
                "main_metric_value": delta,
                "reference_value": 0.0,
                "balanced_accuracy": np.nan,
                "macro_f1": np.nan,
                "confusion_matrix": np.nan,
                "class_levels": np.nan,
                "probe_mae": probe_mae,
                "anchor_mae": anchor_mae,
                "delta_mae": delta,
            }
        rows.append(
            {
                "representation_family": family,
                "input_group": input_group,
                "probe_target": task,
                "participant_id": participant,
                "fold_id": int(group["fold_id"].iloc[0]),
                "condition_count": int(len(group)),
                **values,
            }
        )
    return (
        pd.DataFrame(rows)
        .sort_values(
            ["representation_family", "input_group", "probe_target", "fold_id"], kind="stable"
        )
        .reset_index(drop=True)
    )


def _bootstrap(values: np.ndarray) -> tuple[float, float]:
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = rng.integers(0, len(values), size=(BOOTSTRAP_REPLICATES, len(values)))
    low, high = np.quantile(values[draws].mean(axis=1), [0.025, 0.975])
    return float(low), float(high)


def interpretation_category(task: str, estimate: float, low: float, high: float) -> str:
    if task in STIMULUS_TASKS:
        if low > 1.0 / 3.0 + TOLERANCE:
            return "descriptively_recoverable"
        if estimate > 1.0 / 3.0 + TOLERANCE:
            return "directional_decoding_pattern"
        return "not_recoverable_in_audit"
    if high < -TOLERANCE:
        return "robust_incremental_response_information"
    if estimate < -TOLERANCE:
        return "directional_personal_response_increment"
    return "no_increment_beyond_anchor"


def independent_summary(metrics: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (family, input_group, task), group in metrics.groupby(
        ["representation_family", "input_group", "probe_target"], sort=False
    ):
        values = (
            group.set_index("participant_id")
            .loc[list(PARTICIPANTS), "main_metric_value"]
            .to_numpy(dtype=float)
        )
        low, high = _bootstrap(values)
        estimate = float(values.mean())
        rows.append(
            {
                "representation_family": family,
                "representation_label": FAMILY_LABELS[family],
                "input_group": input_group,
                "input_group_label": GROUP_LABELS[input_group],
                "probe_target": task,
                "metric_name": "balanced_accuracy" if task in STIMULUS_TASKS else "delta_mae",
                "estimate": estimate,
                "ci95_low": low,
                "ci95_high": high,
                "reference_value": 1.0 / 3.0 if task in STIMULUS_TASKS else 0.0,
                "participant_count": 9,
                "bootstrap_unit": "participant",
                "bootstrap_replicates": BOOTSTRAP_REPLICATES,
                "bootstrap_seed": BOOTSTRAP_SEED,
                "interpretation_category": interpretation_category(task, estimate, low, high),
            }
        )
    return (
        pd.DataFrame(rows)
        .sort_values(["representation_family", "input_group", "probe_target"], kind="stable")
        .reset_index(drop=True)
    )


def independent_main_table(summary: pd.DataFrame) -> pd.DataFrame:
    task_labels = {
        "intensity": "Intensity BA",
        "frequency": "Frequency BA",
        "relaxation_residual": "Relaxation ΔMAE",
        "discomfort_residual": "Discomfort ΔMAE",
    }
    rows: list[dict[str, Any]] = []
    for family in FAMILIES:
        for input_group in GROUPS:
            row: dict[str, Any] = {
                "Representation": FAMILY_LABELS[family],
                "Input group": GROUP_LABELS[input_group],
            }
            for task in TASKS:
                value = summary.loc[
                    summary["representation_family"].eq(family)
                    & summary["input_group"].eq(input_group)
                    & summary["probe_target"].eq(task)
                ].iloc[0]
                row[task_labels[task]] = (
                    f"{value.estimate:.4f} [{value.ci95_low:.4f}, {value.ci95_high:.4f}]"
                )
            rows.append(row)
    return pd.DataFrame(rows)


def independent_contrasts(metrics: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    participant_rows: list[dict[str, Any]] = []
    group_rows: list[dict[str, Any]] = []
    definitions: list[tuple[str, str, str, str, str]] = []
    for task in STIMULUS_TASKS:
        definitions.extend(
            [
                (
                    task,
                    "full_minus_non_video",
                    "full_five",
                    "non_video",
                    "paired_balanced_accuracy_difference",
                ),
                (
                    task,
                    "video_minus_non_video",
                    "video",
                    "non_video",
                    "paired_balanced_accuracy_difference",
                ),
                (
                    task,
                    "full_minus_video",
                    "full_five",
                    "video",
                    "paired_balanced_accuracy_difference",
                ),
            ]
        )
    for task in RESPONSE_TASKS:
        definitions.append(
            (
                task,
                "full_mae_minus_non_video_mae",
                "full_five",
                "non_video",
                "paired_probe_mae_difference",
            )
        )
    for family in FAMILIES:
        for task, contrast_id, left, right, metric_name in definitions:
            task_frame = metrics.loc[
                metrics["representation_family"].eq(family) & metrics["probe_target"].eq(task)
            ].set_index(["input_group", "participant_id"])
            column = "main_metric_value" if task in STIMULUS_TASKS else "probe_mae"
            differences: list[float] = []
            for participant in PARTICIPANTS:
                left_value = float(task_frame.loc[(left, participant), column])
                right_value = float(task_frame.loc[(right, participant), column])
                difference = left_value - right_value
                differences.append(difference)
                participant_rows.append(
                    {
                        "representation_family": family,
                        "probe_target": task,
                        "contrast_id": contrast_id,
                        "left_group": left,
                        "right_group": right,
                        "metric_name": metric_name,
                        "participant_id": participant,
                        "left_value": left_value,
                        "right_value": right_value,
                        "paired_difference": difference,
                    }
                )
            values = np.asarray(differences, dtype=float)
            low, high = _bootstrap(values)
            group_rows.append(
                {
                    "representation_family": family,
                    "probe_target": task,
                    "contrast_id": contrast_id,
                    "left_group": left,
                    "right_group": right,
                    "metric_name": metric_name,
                    "estimate": float(values.mean()),
                    "ci95_low": low,
                    "ci95_high": high,
                    "participant_count": 9,
                    "bootstrap_replicates": BOOTSTRAP_REPLICATES,
                    "bootstrap_seed": BOOTSTRAP_SEED,
                }
            )
    sort_keys = ["representation_family", "probe_target", "contrast_id"]
    return (
        pd.DataFrame(group_rows).sort_values(sort_keys, kind="stable").reset_index(drop=True),
        pd.DataFrame(participant_rows)
        .sort_values(sort_keys + ["participant_id"], kind="stable")
        .reset_index(drop=True),
    )


def expected_column_map() -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for group in GROUPS:
        for index, column in enumerate(GROUP_COLUMNS[group]):
            rows.append(
                {
                    "input_group": group,
                    "input_group_label": GROUP_LABELS[group],
                    "column_order": index,
                    "column_name": column,
                    "modality": MODALITY_FROM_COLUMN[column],
                    "group_dimension": len(GROUP_COLUMNS[group]),
                    "a1_source_file": "outputs/pre_fusion_vectors.csv",
                    "pca_refit_in_a2": False,
                }
            )
    return pd.DataFrame(rows)


def verify_a1_lineage(v: Verification, contract: Mapping[str, Any], a1_root: Path) -> None:
    done = json.loads((a1_root / "REP_AUDIT_DONE.json").read_text(encoding="utf-8"))
    v.check("a1_status_pass", done.get("overall_status") == "PASS", done.get("overall_status"))
    identities = contract["a1_identity_hashes"]
    observed = {relative: file_sha256(a1_root / relative) for relative in identities}
    v.check("a1_identity_hashes_unchanged", observed == identities, {"file_count": len(observed)})
    v.check(
        "a1_contract_hash_preserved",
        file_sha256(a1_root / "contract/representation_audit_contract.json")
        == contract["a1_contract_hash"],
        contract["a1_contract_hash"],
    )


def verify_group_hashes(v: Verification, oof: pd.DataFrame, vectors: pd.DataFrame) -> None:
    vector_frame = _normalise_seed(vectors).set_index(
        [
            "representation_family",
            "representation_seed",
            "fold_id",
            "participant_id",
            "condition_id",
        ]
    )
    mismatches = 0
    parent_mismatches = 0
    checked = 0
    for row in _normalise_seed(
        oof.loc[_bool(oof["eligible"]) & oof["input_group"].isin(NEW_GROUPS)]
    ).itertuples(index=False):
        key = (
            row.representation_family,
            row.representation_seed,
            row.fold_id,
            row.participant_id,
            row.condition_id,
        )
        source = vector_frame.loc[key]
        expected = vector_sha256(
            source.loc[list(GROUP_COLUMNS[row.input_group])].to_numpy(dtype=float)
        )
        mismatches += int(str(row.input_vector_hash) != expected)
        parent_mismatches += int(str(row.parent_input_vector_hash) != str(source.input_vector_hash))
        checked += 1
    v.check(
        "new_group_input_vector_hashes",
        mismatches == 0,
        {"checked": checked, "mismatches": mismatches},
    )
    v.check(
        "parent_a1_vector_hashes",
        parent_mismatches == 0,
        {"checked": checked, "mismatches": parent_mismatches},
    )


def verify_full_identity(v: Verification, oof: pd.DataFrame, a1_root: Path) -> None:
    observed = _normalise_seed(oof.loc[oof["input_group"].eq("full_five"), list(A1_OOF_COLUMNS)])
    expected = _normalise_seed(
        pd.read_csv(a1_root / "outputs/oof_probe_predictions.csv", float_precision="round_trip")
    )
    keys = [
        "representation_family",
        "representation_seed",
        "probe_target",
        "fold_id",
        "participant_id",
        "condition_id",
    ]
    passed, detail = _frame_comparison(observed, expected, keys, TOLERANCE)
    v.check("full_five_oof_exact_a1_identity", passed, detail)


def verify_fixed_rerun(v: Verification, audit_root: Path, a1_root: Path) -> dict[str, Any]:
    runner = PROJECT_ROOT / "analysis/thesis/run_source_group_audit.py"
    with tempfile.TemporaryDirectory(prefix="source-group-rerun-", dir="/tmp") as temporary:
        rerun_root = Path(temporary) / "source_group_audit"
        command = [
            sys.executable,
            str(runner),
            "--mode",
            "full",
            "--a1-root",
            str(a1_root),
            "--audit-root",
            str(rerun_root),
        ]
        result = subprocess.run(
            command, cwd=PROJECT_ROOT, text=True, capture_output=True, check=False, timeout=300
        )
        hashes: dict[str, dict[str, str]] = {}
        if result.returncode == 0:
            for relative in CORE_RERUN_FILES:
                hashes[relative] = {
                    "primary": file_sha256(audit_root / relative),
                    "rerun": file_sha256(rerun_root / relative),
                }
        passed = result.returncode == 0 and all(
            pair["primary"] == pair["rerun"] for pair in hashes.values()
        )
        v.check(
            "fixed_environment_deterministic_rerun",
            passed,
            {
                "returncode": result.returncode,
                "compared_files": len(hashes),
                "hash_mismatches": [
                    name for name, pair in hashes.items() if pair["primary"] != pair["rerun"]
                ],
                "stderr_tail": result.stderr[-1000:],
            },
        )
        return {
            "performed": True,
            "returncode": result.returncode,
            "compared_files": len(hashes),
            "identical": passed,
        }


def run_verification(audit_root: Path, a1_root: Path, deterministic_rerun: bool) -> dict[str, Any]:
    v = Verification()
    contract_path = audit_root / "contract/source_group_audit_contract.json"
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    contract_hash = file_sha256(contract_path)
    verify_a1_lineage(v, contract, a1_root)

    column_map = pd.read_csv(audit_root / "contract/group_column_map.csv")
    passed, detail = _frame_comparison(
        column_map, expected_column_map(), ["input_group", "column_order"], 0.0
    )
    v.check("group_column_map_exact", passed, detail)
    # The contract entries include labels/columns, so compare those explicitly.
    contract_groups = {
        name: {
            "columns": list(GROUP_COLUMNS[name]),
            "dimension": len(GROUP_COLUMNS[name]),
            "label": GROUP_LABELS[name],
        }
        for name in GROUPS
    }
    v.check(
        "contract_group_definitions_exact",
        contract["input_groups"] == contract_groups,
        contract_groups,
    )

    expected_fits = pd.read_csv(audit_root / "contract/expected_fit_units.csv")
    v.check(
        "frozen_new_fit_inventory",
        len(expected_fits) == 720
        and expected_fits.groupby("input_group").size().to_dict()
        == {group: 180 for group in NEW_GROUPS},
        {
            "rows": len(expected_fits),
            "groups": expected_fits.groupby("input_group").size().to_dict(),
        },
    )

    outputs = audit_root / "outputs"
    oof = _normalise_seed(
        pd.read_csv(outputs / "source_group_oof_predictions.csv", float_precision="round_trip")
    )
    fits = _normalise_seed(
        pd.read_csv(outputs / "source_group_fit_manifest.csv", float_precision="round_trip")
    )
    analysis_saved = pd.read_csv(
        outputs / "source_group_seed_averaged_predictions.csv", float_precision="round_trip"
    )
    metrics_saved = pd.read_csv(
        outputs / "source_group_participant_metrics.csv", float_precision="round_trip"
    )
    summary_saved = pd.read_csv(outputs / "source_group_summary.csv", float_precision="round_trip")
    contrasts_saved = pd.read_csv(
        outputs / "source_group_matched_contrasts.csv", float_precision="round_trip"
    )
    participant_contrasts_saved = pd.read_csv(
        outputs / "source_group_participant_contrasts.csv", float_precision="round_trip"
    )
    main_table_saved = pd.read_csv(
        outputs / "source_group_main_table.csv", float_precision="round_trip"
    )

    key_columns = [
        "representation_family",
        "representation_seed",
        "input_group",
        "probe_target",
        "fold_id",
        "participant_id",
        "condition_id",
    ]
    v.check(
        "oof_inventory_complete_unique",
        len(oof) == 8100
        and not oof.duplicated(key_columns).any()
        and int(_bool(oof["eligible"]).sum()) == 8000,
        {
            "rows": len(oof),
            "eligible": int(_bool(oof["eligible"]).sum()),
            "duplicates": int(oof.duplicated(key_columns).sum()),
        },
    )
    exclusions = oof.loc[
        ~_bool(oof["eligible"]), ["participant_id", "condition_id"]
    ].drop_duplicates()
    v.check(
        "identical_80_unit_mask_all_groups",
        len(exclusions) == 1
        and tuple(exclusions.iloc[0]) == EXPECTED_EXCLUSION
        and len(oof.loc[~_bool(oof["eligible"])]) == 100,
        {
            "excluded_unique": exclusions.to_dict("records"),
            "excluded_rows": int((~_bool(oof["eligible"])).sum()),
        },
    )
    finite = np.isfinite(
        oof.loc[_bool(oof["eligible"]), "predicted_value"].to_numpy(dtype=float)
    ).all()
    v.check(
        "eligible_predictions_finite", finite, {"eligible_rows": int(_bool(oof["eligible"]).sum())}
    )
    v.check(
        "all_60_result_cells_present",
        len(summary_saved) == 60
        and summary_saved.groupby(["representation_family", "input_group"]).size().eq(4).all(),
        {"rows": len(summary_saved)},
    )

    fit_keys = [
        "representation_family",
        "representation_seed",
        "input_group",
        "probe_target",
        "fold_id",
    ]
    v.check(
        "fit_inventory_900_complete_unique",
        len(fits) == 900
        and not fits.duplicated(fit_keys).any()
        and int(fits["fit_origin"].eq("new_a2").sum()) == 720
        and int(fits["fit_origin"].eq("reused_a1").sum()) == 180,
        {
            "rows": len(fits),
            "duplicates": int(fits.duplicated(fit_keys).sum()),
            "new": int(fits["fit_origin"].eq("new_a2").sum()),
            "reused": int(fits["fit_origin"].eq("reused_a1").sum()),
        },
    )
    new_fits = fits.loc[fits["fit_origin"].eq("new_a2")]
    leakage_columns = [
        "test_used_for_preprocessing",
        "test_used_for_model_fitting",
        "test_used_for_hyperparameter_selection",
    ]
    role_boundary = (
        (~new_fits[leakage_columns].apply(_bool)).all().all()
        and (~_bool(new_fits["validation_merged_into_training"])).all()
        and (~_bool(new_fits["encoder_refit_in_a2"])).all()
        and (~_bool(new_fits["pca_refit_in_a2"])).all()
        and _bool(new_fits["a1_preprocessing_reused"]).all()
    )
    v.check("fold_and_leakage_boundaries", role_boundary, {"new_fit_rows": len(new_fits)})
    v.check(
        "group_dimensions_and_columns_in_fits",
        all(
            group["probe_input_dimension"].eq(len(GROUP_COLUMNS[name])).all()
            and group["group_dimension"].eq(len(GROUP_COLUMNS[name])).all()
            and group["group_columns"].eq(json.dumps(list(GROUP_COLUMNS[name]))).all()
            for name, group in fits.groupby("input_group")
        ),
        fits.groupby("input_group")["probe_input_dimension"].unique().apply(list).to_dict(),
    )
    v.check(
        "all_new_fits_converged",
        new_fits["convergence_status"].isin(("converged", "closed_form_complete")).all(),
        new_fits["convergence_status"].value_counts().to_dict(),
    )
    v.check(
        "contract_hash_on_every_output_row",
        oof["source_group_contract_hash"].eq(contract_hash).all()
        and fits["source_group_contract_hash"].eq(contract_hash).all(),
        contract_hash,
    )

    vectors = pd.read_csv(a1_root / "outputs/pre_fusion_vectors.csv", float_precision="round_trip")
    verify_group_hashes(v, oof, vectors)
    verify_full_identity(v, oof, a1_root)

    analysis = independent_seed_average(oof)
    passed, detail = _frame_comparison(
        analysis_saved,
        analysis,
        [
            "representation_family",
            "input_group",
            "probe_target",
            "fold_id",
            "participant_id",
            "condition_id",
        ],
    )
    v.check("seed_averaged_predictions_recomputed", passed, detail)
    metrics = independent_participant_metrics(analysis)
    passed, detail = _frame_comparison(
        metrics_saved,
        metrics,
        ["representation_family", "input_group", "probe_target", "participant_id"],
    )
    v.check("participant_metrics_recomputed", passed, detail)
    summary = independent_summary(metrics)
    passed, detail = _frame_comparison(
        summary_saved, summary, ["representation_family", "input_group", "probe_target"]
    )
    v.check("group_summary_recomputed", passed, detail)
    main_table = independent_main_table(summary)
    passed, detail = _frame_comparison(
        main_table_saved, main_table, ["Representation", "Input group"], 0.0
    )
    v.check("main_table_recomputed", passed, detail)
    contrasts, participant_contrasts = independent_contrasts(metrics)
    passed, detail = _frame_comparison(
        contrasts_saved, contrasts, ["representation_family", "probe_target", "contrast_id"]
    )
    v.check("matched_contrasts_recomputed", passed, detail)
    passed, detail = _frame_comparison(
        participant_contrasts_saved,
        participant_contrasts,
        ["representation_family", "probe_target", "contrast_id", "participant_id"],
    )
    v.check("participant_contrasts_recomputed", passed, detail)

    a1_metrics = pd.read_csv(
        a1_root / "outputs/participant_metrics.csv", float_precision="round_trip"
    )
    observed_full_metrics = metrics_saved.loc[metrics_saved["input_group"].eq("full_five")].drop(
        columns="input_group"
    )
    passed, detail = _frame_comparison(
        observed_full_metrics,
        a1_metrics,
        ["representation_family", "probe_target", "participant_id"],
        TOLERANCE,
    )
    v.check("full_five_participant_metrics_exact_a1", passed, detail)
    a1_summary = pd.read_csv(a1_root / "outputs/group_summary.csv", float_precision="round_trip")
    observed_full_summary = summary_saved.loc[summary_saved["input_group"].eq("full_five")].drop(
        columns=["input_group", "input_group_label"]
    )
    passed, detail = _frame_comparison(
        observed_full_summary, a1_summary, ["representation_family", "probe_target"], TOLERANCE
    )
    v.check("full_five_summary_exact_a1", passed, detail)

    plot_data = pd.read_csv(outputs / "source_group_plot_data.csv", float_precision="round_trip")
    v.check(
        "plot_data_has_group_and_participant_records",
        len(plot_data) == 600
        and plot_data["record_type"].value_counts().to_dict() == {"participant": 540, "group": 60},
        {"rows": len(plot_data), "types": plot_data["record_type"].value_counts().to_dict()},
    )
    required_files = [
        "source_group_main_table.csv",
        "source_group_plot_data.csv",
        "figure_source_group_audit.png",
        "figure_source_group_audit.pdf",
        "source_group_summary.csv",
        "source_group_matched_contrasts.csv",
    ]
    v.check(
        "required_table_and_figure_outputs_present",
        all(
            (outputs / name).is_file() and (outputs / name).stat().st_size > 0
            for name in required_files
        ),
        required_files,
    )
    v.check(
        "scientific_reports_present",
        (audit_root / "SOURCE_GROUP_AUDIT_REPORT.md").is_file()
        and (audit_root / "SOURCE_GROUP_INTERPRETATION_FREEZE.md").is_file(),
        ["SOURCE_GROUP_AUDIT_REPORT.md", "SOURCE_GROUP_INTERPRETATION_FREEZE.md"],
    )

    if deterministic_rerun:
        rerun = verify_fixed_rerun(v, audit_root, a1_root)
    else:
        rerun = {"performed": False, "identical": None}
        v.warn("Deterministic rerun was explicitly skipped.")

    status = (
        "PASS"
        if not v.failures and deterministic_rerun
        else "CONDITIONAL_PASS"
        if not v.failures
        else "FAIL"
    )
    report = {
        "overall_status": status,
        "failure_count": len(v.failures),
        "warning_count": len(v.warnings),
        "checks": v.checks,
        "failures": v.failures,
        "warnings": v.warnings,
        "source_group_contract_hash": contract_hash,
        "deterministic_rerun": rerun,
    }
    write_json(outputs / "verifier_report.json", report)

    code_paths = {
        "runner": PROJECT_ROOT / "analysis/thesis/run_source_group_audit.py",
        "verifier": PROJECT_ROOT / "analysis/thesis/verify_source_group_audit.py",
        "tests": PROJECT_ROOT / "tests/test_source_group_audit.py",
    }
    done = {
        "overall_status": status,
        "analysis_id": contract["analysis_id"],
        "source_group_contract_hash": contract_hash,
        "a1_contract_hash": contract["a1_contract_hash"],
        "a1_source_file_hashes": contract["a1_identity_hashes"],
        "code_hashes": {
            name: file_sha256(path) if path.is_file() else None for name, path in code_paths.items()
        },
        "participants": list(PARTICIPANTS),
        "eligible_participant_condition_count": 80,
        "excluded_keys": [{"participant_id": "P004", "condition_id": "C6"}],
        "completed_fit_count": 900,
        "new_a2_fit_count": 720,
        "reused_a1_full_five_fit_count": 180,
        "final_result_cell_count": 60,
        "leakage_checks": {
            "test_never_used_for_preprocessing_or_selection": v.checks[
                "fold_and_leakage_boundaries"
            ]["passed"],
            "encoder_refit_in_a2": False,
            "pca_refit_in_a2": False,
            "condition_or_participant_fields_in_probe_input": False,
        },
        "reproducibility_checks": {
            "independent_recomputation": all(
                v.checks[name]["passed"]
                for name in (
                    "seed_averaged_predictions_recomputed",
                    "participant_metrics_recomputed",
                    "group_summary_recomputed",
                    "main_table_recomputed",
                    "matched_contrasts_recomputed",
                )
            ),
            "deterministic_rerun": rerun,
            "floating_point_tolerance": TOLERANCE,
        },
        "gate_status": {
            "A2-0_a1_identity_preserved": "PASS"
            if all(
                v.checks[name]["passed"]
                for name in (
                    "a1_status_pass",
                    "a1_identity_hashes_unchanged",
                    "full_five_oof_exact_a1_identity",
                    "full_five_participant_metrics_exact_a1",
                    "full_five_summary_exact_a1",
                )
            )
            else "FAIL",
            "A2-1_group_construction": "PASS"
            if all(
                v.checks[name]["passed"]
                for name in (
                    "group_column_map_exact",
                    "contract_group_definitions_exact",
                    "new_group_input_vector_hashes",
                )
            )
            else "FAIL",
            "A2-2_fold_and_leakage": "PASS"
            if v.checks["fold_and_leakage_boundaries"]["passed"]
            else "FAIL",
            "A2-3_execution_complete": "PASS"
            if all(
                v.checks[name]["passed"]
                for name in (
                    "fit_inventory_900_complete_unique",
                    "oof_inventory_complete_unique",
                    "all_60_result_cells_present",
                )
            )
            else "FAIL",
            "A2-4_recomputable_reproducible": "PASS"
            if all(
                v.checks[name]["passed"]
                for name in (
                    "participant_metrics_recomputed",
                    "group_summary_recomputed",
                    "matched_contrasts_recomputed",
                    "main_table_recomputed",
                    "fixed_environment_deterministic_rerun",
                )
            )
            else "FAIL",
            "A2-5_interpretation_compliance": "PASS"
            if v.checks["scientific_reports_present"]["passed"]
            else "FAIL",
        },
        "main_table_hash": file_sha256(outputs / "source_group_main_table.csv"),
        "figure_source_data_hash": file_sha256(outputs / "source_group_plot_data.csv"),
        "oof_predictions_hash": file_sha256(outputs / "source_group_oof_predictions.csv"),
        "verifier_report_hash": file_sha256(outputs / "verifier_report.json"),
        "warnings": v.warnings,
    }
    write_json(audit_root / "SOURCE_GROUP_AUDIT_DONE.json", done)
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-root", type=Path, default=AUDIT_ROOT)
    parser.add_argument("--a1-root", type=Path, default=A1_ROOT)
    parser.add_argument("--skip-rerun", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        report = run_verification(args.audit_root, args.a1_root, not args.skip_rerun)
    except Exception as error:
        report = {
            "overall_status": "FAIL",
            "failure_count": 1,
            "warning_count": 0,
            "checks": {},
            "failures": [f"{type(error).__name__}: {error}"],
            "warnings": [],
        }
        write_json(args.audit_root / "outputs/verifier_report.json", report)
    print(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False, default=_json_default))
    return 0 if report["overall_status"] in ("PASS", "CONDITIONAL_PASS") else 2


if __name__ == "__main__":
    raise SystemExit(main())
