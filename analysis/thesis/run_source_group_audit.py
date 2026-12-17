#!/usr/bin/env python3
"""Run A2: modality-source decomposition from frozen A1 pre-fusion vectors."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import warnings
from typing import Any, Iterable, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler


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
    **{f"eeg_pc{index}": "EEG" for index in range(1, 4)},
    **{f"ecg_pc{index}": "ECG" for index in range(1, 5)},
    "eye_pc1": "Eye",
    "head_pc1": "Head",
    **{f"video_pc{index}": "Video" for index in range(1, 4)},
}
TEMPORAL_SEEDS = (20260705, 20260706, 20260707)
DETERMINISTIC_SEED = "deterministic"
LOGISTIC_CS = (0.01, 0.1, 1.0, 10.0, 100.0)
RIDGE_ALPHAS = (10.0, 100.0, 1000.0)
MAX_ITER = 10000
BOOTSTRAP_REPLICATES = 10000
BOOTSTRAP_SEED = 20260705
TOLERANCE = 1e-12
RUN_ID = "source_group_audit_fmq9_v1"
PROBABILITY_COLUMNS = ("class_probability_0", "class_probability_1", "class_probability_2")
CLASS_LEVEL_COLUMNS = ("class_level_0", "class_level_1", "class_level_2")
A1_IDENTITY_FILES = (
    "REP_AUDIT_DONE.json",
    "contract/representation_audit_contract.json",
    "contract/fold_roles.csv",
    "manifests/input_keys.csv",
    "manifests/representation_provenance.csv",
    "manifests/source_hashes.json",
    "outputs/pre_fusion_vectors.csv",
    "outputs/oof_probe_predictions.csv",
    "outputs/fit_manifest.csv",
    "outputs/participant_metrics.csv",
    "outputs/group_summary.csv",
    "outputs/main_table.csv",
    "outputs/plot_data.csv",
)


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, default=_json_default)
        + "\n",
        encoding="utf-8",
    )


def write_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, lineterminator="\n", float_format="%.17g")


def file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def vector_sha256(values: np.ndarray) -> str:
    return sha256(np.ascontiguousarray(np.asarray(values, dtype="<f8")).tobytes()).hexdigest()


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


def _family_seeds(family: str) -> tuple[str | int, ...]:
    return TEMPORAL_SEEDS if family == "temporal_1dcnn" else (DETERMINISTIC_SEED,)


def select_logistic(candidates: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]:
    return min(candidates, key=lambda item: (-float(item["validation_score"]), float(item["C"])))


def select_ridge(candidates: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]:
    return min(candidates, key=lambda item: (float(item["validation_mae"]), -float(item["alpha"])))


def _class_indexes(values: Iterable[float], levels: np.ndarray) -> np.ndarray:
    array = np.asarray(list(values), dtype=float)
    distances = np.abs(array[:, None] - np.asarray(levels, dtype=float)[None, :])
    indexes = np.argmin(distances, axis=1).astype(int)
    if not np.allclose(array, np.asarray(levels, dtype=float)[indexes], atol=TOLERANCE, rtol=0.0):
        raise ValueError("Stimulus value does not map to a frozen class level")
    return indexes


def a1_identity(a1_root: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for relative in A1_IDENTITY_FILES:
        path = a1_root / relative
        if not path.is_file():
            raise FileNotFoundError(f"Required A1 input is missing: {path}")
        values[relative] = file_sha256(path)
    return values


def load_a1(a1_root: Path) -> dict[str, Any]:
    done = json.loads((a1_root / "REP_AUDIT_DONE.json").read_text(encoding="utf-8"))
    if done.get("overall_status") != "PASS":
        raise ValueError(f"A1 is not PASS: {done.get('overall_status')}")
    identity = a1_identity(a1_root)
    compared = done.get("reproducibility_checks", {}).get("compared_files", {})
    for filename in (
        "pre_fusion_vectors.csv",
        "oof_probe_predictions.csv",
        "fit_manifest.csv",
        "participant_metrics.csv",
        "group_summary.csv",
        "main_table.csv",
        "plot_data.csv",
    ):
        expected = compared.get(filename)
        observed = identity[f"outputs/{filename}"]
        if expected != observed:
            raise ValueError(f"A1 identity differs from its PASS marker: {filename}")
    vectors = _normalise_seed(
        pd.read_csv(a1_root / "outputs/pre_fusion_vectors.csv", float_precision="round_trip")
    )
    oof = _normalise_seed(pd.read_csv(a1_root / "outputs/oof_probe_predictions.csv"))
    fits = _normalise_seed(pd.read_csv(a1_root / "outputs/fit_manifest.csv"))
    participant = pd.read_csv(a1_root / "outputs/participant_metrics.csv")
    summary = pd.read_csv(a1_root / "outputs/group_summary.csv")
    table = pd.read_csv(a1_root / "outputs/main_table.csv")
    folds = pd.read_csv(a1_root / "contract/fold_roles.csv")
    if len(vectors) != 3645 or len(oof) != 1620 or len(fits) != 180:
        raise ValueError("A1 input row counts changed")
    component_columns = tuple(
        column for column in vectors.columns if column in GROUP_COLUMNS["full_five"]
    )
    if component_columns != GROUP_COLUMNS["full_five"]:
        raise ValueError(f"A1 PCA component order changed: {component_columns}")
    return {
        "done": done,
        "identity": identity,
        "vectors": vectors,
        "oof": oof,
        "fits": fits,
        "participant": participant,
        "summary": summary,
        "table": table,
        "folds": folds,
    }


def build_column_map() -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for group in GROUPS:
        columns = GROUP_COLUMNS[group]
        for index, column in enumerate(columns):
            rows.append(
                {
                    "input_group": group,
                    "input_group_label": GROUP_LABELS[group],
                    "column_order": index,
                    "column_name": column,
                    "modality": MODALITY_FROM_COLUMN[column],
                    "group_dimension": len(columns),
                    "a1_source_file": "outputs/pre_fusion_vectors.csv",
                    "pca_refit_in_a2": False,
                }
            )
    return pd.DataFrame(rows)


def build_expected_fit_units() -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for family in FAMILIES:
        for seed in _family_seeds(family):
            for group in NEW_GROUPS:
                for fold_id in range(1, 10):
                    for task in TASKS:
                        rows.append(
                            {
                                "representation_family": family,
                                "representation_seed": seed,
                                "input_group": group,
                                "fold_id": fold_id,
                                "probe_target": task,
                                "expected_group_dimension": len(GROUP_COLUMNS[group]),
                                "execution": "new_a2_fit",
                            }
                        )
    result = pd.DataFrame(rows)
    if len(result) != 720:
        raise ValueError(f"Expected 720 A2 fit units, observed {len(result)}")
    return result


def contract_payload(a1: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": "source_group_audit_v1",
        "analysis_id": RUN_ID,
        "a1_status": a1["done"]["overall_status"],
        "a1_contract_hash": a1["done"]["contract_hash"],
        "a1_code_hash": a1["done"]["code_hash"],
        "a1_identity_hashes": a1["identity"],
        "scope": {
            "participants": list(PARTICIPANTS),
            "ratings": 81,
            "common_valid_windows": 545,
            "eligible_participant_condition_units": 80,
            "excluded_key": {"participant_id": "P004", "condition_id": "C6"},
            "folds": 9,
            "fold_roles": "7 train / 1 validation / 1 test",
            "known_condition": True,
            "test_calibration": False,
        },
        "input_groups": {
            group: {
                "label": GROUP_LABELS[group],
                "columns": list(GROUP_COLUMNS[group]),
                "dimension": len(GROUP_COLUMNS[group]),
            }
            for group in GROUPS
        },
        "input_policy": {
            "source": "A1 outputs/pre_fusion_vectors.csv only",
            "encoder_refit": False,
            "pca_refit": False,
            "smaller_group_zero_padding": False,
            "eligibility_mask": "A1 fixed 80 units for every group",
            "full_five": "keywise reuse of A1 OOF predictions, fits, participant metrics, summary, and table cells",
        },
        "probe_policy": {
            "tasks": list(TASKS),
            "logistic_C": list(LOGISTIC_CS),
            "ridge_alpha": list(RIDGE_ALPHAS),
            "train_only_standardization": True,
            "validation_refit_into_training": False,
            "logistic_tie_break": "smaller C",
            "ridge_tie_break": "larger alpha",
            "response_prediction_clip": [0.0, 1.0],
            "temporal_seed_aggregation": "mean probabilities for stimulus; mean residual prediction for response",
        },
        "execution_counts": {
            "new_a2_fit_units": 720,
            "reused_a1_full_five_fit_units": 180,
            "matrix_fit_units": 900,
            "final_result_cells": 60,
        },
        "uncertainty": {
            "unit": "participant",
            "replicates": BOOTSTRAP_REPLICATES,
            "seed": BOOTSTRAP_SEED,
            "new_holm_family": False,
        },
        "floating_point_tolerance": TOLERANCE,
    }


def freeze_contract(a1_root: Path, audit_root: Path) -> tuple[dict[str, Any], str]:
    a1 = load_a1(a1_root)
    column_map = build_column_map()
    expected = build_expected_fit_units()
    write_csv(audit_root / "contract/group_column_map.csv", column_map)
    write_csv(audit_root / "contract/expected_fit_units.csv", expected)
    payload = contract_payload(a1)
    path = audit_root / "contract/source_group_audit_contract.json"
    if path.is_file():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing != payload:
            raise ValueError(
                "Frozen A2 contract differs from current A1 identity or group definitions"
            )
    else:
        write_json(path, payload)
    contract_hash = file_sha256(path)
    checkpoint = {
        "status": "PASS",
        "source_group_contract_hash": contract_hash,
        "a1_contract_hash": a1["done"]["contract_hash"],
        "a1_identity_files": len(a1["identity"]),
        "column_map_rows": len(column_map),
        "group_dimensions": {group: len(GROUP_COLUMNS[group]) for group in GROUPS},
        "expected_new_fit_units": len(expected),
        "a1_files_modified": False,
    }
    write_json(audit_root / "contract/CHECKPOINT_F.json", checkpoint)
    return a1, contract_hash


def extract_targets(
    a1_oof: pd.DataFrame,
) -> tuple[
    dict[tuple[str, str, str], float], dict[tuple[int, str, str], float], dict[str, np.ndarray]
]:
    labels: dict[tuple[str, str, str], float] = {}
    for (participant, condition, task), group in a1_oof.groupby(
        ["participant_id", "condition_id", "probe_target"], sort=False
    ):
        values = group["true_value"].dropna().unique().astype(float)
        if len(values) != 1:
            raise ValueError(f"A1 true label is ambiguous for {participant}/{condition}/{task}")
        labels[(str(participant), str(condition), str(task))] = float(values[0])
    anchors: dict[tuple[int, str, str], float] = {}
    response = a1_oof.loc[a1_oof["probe_target"].isin(RESPONSE_TASKS)]
    for (fold_id, condition, task), group in response.groupby(
        ["fold_id", "condition_id", "probe_target"], sort=False
    ):
        values = group["condition_anchor"].dropna().unique().astype(float)
        if len(values) != 1:
            raise ValueError(f"A1 anchor is ambiguous for fold {fold_id}/{condition}/{task}")
        anchors[(int(fold_id), str(condition), str(task))] = float(values[0])
    levels = {
        task: np.sort(
            np.unique(
                [
                    value
                    for (participant, condition, label_task), value in labels.items()
                    if label_task == task
                ]
            )
        )
        for task in STIMULUS_TASKS
    }
    if any(len(value) != 3 for value in levels.values()):
        raise ValueError(f"Stimulus targets are not three-level: {levels}")
    return labels, anchors, levels


def _fit_stimulus(
    train_x: np.ndarray,
    validation_x: np.ndarray,
    test_x: np.ndarray,
    train_values: np.ndarray,
    validation_values: np.ndarray,
    levels: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, Mapping[str, Any], list[dict[str, Any]]]:
    train_y = _class_indexes(train_values, levels)
    validation_y = _class_indexes(validation_values, levels)
    candidates: list[dict[str, Any]] = []
    for c_value in LOGISTIC_CS:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model = LogisticRegression(C=c_value, penalty="l2", solver="lbfgs", max_iter=MAX_ITER)
            model.fit(train_x, train_y)
        convergence = [
            str(item.message) for item in caught if issubclass(item.category, ConvergenceWarning)
        ]
        validation_prediction = model.predict(validation_x)
        candidates.append(
            {
                "C": float(c_value),
                "validation_score": float(
                    balanced_accuracy_score(validation_y, validation_prediction)
                ),
                "model": model,
                "n_iter": int(np.max(model.n_iter_)),
                "converged": not convergence and int(np.max(model.n_iter_)) < MAX_ITER,
                "warnings": convergence,
            }
        )
    selected = select_logistic(candidates)
    probabilities = np.asarray(selected["model"].predict_proba(test_x), dtype=float)
    predicted = levels[np.argmax(probabilities, axis=1)]
    records = [
        {key: value for key, value in candidate.items() if key != "model"}
        for candidate in candidates
    ]
    return predicted, probabilities, selected, records


def _fit_response(
    train_x: np.ndarray,
    validation_x: np.ndarray,
    test_x: np.ndarray,
    train_residual: np.ndarray,
    validation_truth: np.ndarray,
    validation_anchor: np.ndarray,
) -> tuple[np.ndarray, Mapping[str, Any], list[dict[str, Any]]]:
    candidates: list[dict[str, Any]] = []
    for alpha in RIDGE_ALPHAS:
        model = Ridge(alpha=alpha).fit(train_x, train_residual)
        residual = np.asarray(model.predict(validation_x), dtype=float)
        prediction = np.clip(validation_anchor + residual, 0.0, 1.0)
        candidates.append(
            {
                "alpha": float(alpha),
                "validation_mae": float(np.mean(np.abs(validation_truth - prediction))),
                "model": model,
            }
        )
    selected = select_ridge(candidates)
    test_residual = np.asarray(selected["model"].predict(test_x), dtype=float)
    records = [
        {key: value for key, value in candidate.items() if key != "model"}
        for candidate in candidates
    ]
    return test_residual, selected, records


def run_new_fit_units(
    a1: Mapping[str, Any],
    source_group_contract_hash: str,
    fold_ids: Sequence[int],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    vectors = a1["vectors"]
    labels, anchors, class_levels = extract_targets(a1["oof"])
    prediction_rows: list[dict[str, Any]] = []
    fit_rows: list[dict[str, Any]] = []
    for family in FAMILIES:
        for seed in _family_seeds(family):
            seed_text = str(seed)
            for fold_id in fold_ids:
                frame = vectors.loc[
                    vectors["representation_family"].eq(family)
                    & vectors["representation_seed"].eq(seed_text)
                    & vectors["fold_id"].eq(fold_id)
                ].copy()
                if len(frame) != 81 or frame.duplicated(["participant_id", "condition_id"]).any():
                    raise ValueError(f"A1 vector set is incomplete: {family}/{seed}/{fold_id}")
                frame = frame.sort_values(
                    ["participant_id", "condition_id"], kind="stable"
                ).reset_index(drop=True)
                eligible = _bool(frame["eligible"])
                role = frame["split_role"].astype(str)
                train_rows = np.flatnonzero((role.eq("train") & eligible).to_numpy())
                validation_rows = np.flatnonzero((role.eq("validation") & eligible).to_numpy())
                test_rows = np.flatnonzero((role.eq("test") & eligible).to_numpy())
                train_participants = tuple(
                    sorted(frame.loc[role.eq("train"), "participant_id"].unique())
                )
                validation_participant = str(
                    frame.loc[role.eq("validation"), "participant_id"].iloc[0]
                )
                test_participant = str(frame.loc[role.eq("test"), "participant_id"].iloc[0])
                for input_group in NEW_GROUPS:
                    columns = GROUP_COLUMNS[input_group]
                    raw = frame.loc[:, columns].to_numpy(dtype=float)
                    if not np.isfinite(raw[eligible]).all():
                        raise ValueError(
                            f"Non-finite eligible group vector: {family}/{seed}/{fold_id}/{input_group}"
                        )
                    scaler = StandardScaler().fit(raw[train_rows])
                    scaled = np.full(raw.shape, np.nan, dtype=float)
                    scaled[eligible] = scaler.transform(raw[eligible])
                    for task in TASKS:
                        train_truth = np.asarray(
                            [
                                labels[
                                    (
                                        str(frame.iloc[index].participant_id),
                                        str(frame.iloc[index].condition_id),
                                        task,
                                    )
                                ]
                                for index in train_rows
                            ],
                            dtype=float,
                        )
                        validation_truth = np.asarray(
                            [
                                labels[
                                    (
                                        str(frame.iloc[index].participant_id),
                                        str(frame.iloc[index].condition_id),
                                        task,
                                    )
                                ]
                                for index in validation_rows
                            ],
                            dtype=float,
                        )
                        if task in STIMULUS_TASKS:
                            predicted, probabilities, selected, candidates = _fit_stimulus(
                                scaled[train_rows],
                                scaled[validation_rows],
                                scaled[test_rows],
                                train_truth,
                                validation_truth,
                                class_levels[task],
                            )
                            prediction_lookup = {
                                int(row_index): (float(predicted[local]), probabilities[local])
                                for local, row_index in enumerate(test_rows)
                            }
                            hyper_name = "C"
                            selected_hyper = float(selected["C"])
                            validation_name = "balanced_accuracy"
                            validation_metric = float(selected["validation_score"])
                            convergence_status = (
                                "converged" if bool(selected["converged"]) else "warning"
                            )
                            convergence_n_iter = int(selected["n_iter"])
                        else:
                            train_anchor = np.asarray(
                                [
                                    anchors[(fold_id, str(frame.iloc[index].condition_id), task)]
                                    for index in train_rows
                                ],
                                dtype=float,
                            )
                            validation_anchor = np.asarray(
                                [
                                    anchors[(fold_id, str(frame.iloc[index].condition_id), task)]
                                    for index in validation_rows
                                ],
                                dtype=float,
                            )
                            test_anchor = np.asarray(
                                [
                                    anchors[(fold_id, str(frame.iloc[index].condition_id), task)]
                                    for index in test_rows
                                ],
                                dtype=float,
                            )
                            residual, selected, candidates = _fit_response(
                                scaled[train_rows],
                                scaled[validation_rows],
                                scaled[test_rows],
                                train_truth - train_anchor,
                                validation_truth,
                                validation_anchor,
                            )
                            prediction_lookup = {
                                int(row_index): (float(residual[local]), float(test_anchor[local]))
                                for local, row_index in enumerate(test_rows)
                            }
                            hyper_name = "alpha"
                            selected_hyper = float(selected["alpha"])
                            validation_name = "clipped_rating_mae"
                            validation_metric = float(selected["validation_mae"])
                            convergence_status = "closed_form_complete"
                            convergence_n_iter = 0
                        joined_train = ";".join(train_participants)
                        fit_rows.append(
                            {
                                "input_group": input_group,
                                "input_group_label": GROUP_LABELS[input_group],
                                "group_dimension": len(columns),
                                "group_columns": json.dumps(list(columns)),
                                "fit_origin": "new_a2",
                                "fit_executed_in_a2": True,
                                "a1_preprocessing_reused": True,
                                "encoder_refit_in_a2": False,
                                "pca_refit_in_a2": False,
                                "fold_id": fold_id,
                                "representation_family": family,
                                "representation_seed": seed,
                                "train_participants": joined_train,
                                "validation_participant": validation_participant,
                                "test_participant": test_participant,
                                "imputation_fit_participants": joined_train,
                                "scaling_fit_participants": joined_train,
                                "pca_fit_participants": joined_train,
                                "probe_scaler_fit_participants": joined_train,
                                "probe_model_fit_participants": joined_train,
                                "hyperparameter_selection_participant": validation_participant,
                                "validation_merged_into_training": False,
                                "test_used_for_preprocessing": False,
                                "test_used_for_model_fitting": False,
                                "test_used_for_hyperparameter_selection": False,
                                "pca_dimensions": json.dumps(
                                    {"EEG": 3, "ECG": 4, "Eye": 1, "Head": 1, "Video": 3},
                                    sort_keys=True,
                                ),
                                "pre_fusion_dimension": 12,
                                "probe_input_dimension": len(columns),
                                "train_eligible_units": len(train_rows),
                                "validation_eligible_units": len(validation_rows),
                                "test_eligible_units": len(test_rows),
                                "contract_hash": a1["done"]["contract_hash"],
                                "source_group_contract_hash": source_group_contract_hash,
                                "run_id": RUN_ID,
                                "probe_target": task,
                                "task_type": "stimulus_classification"
                                if task in STIMULUS_TASKS
                                else "response_residual_regression",
                                "hyperparameter_name": hyper_name,
                                "selected_hyperparameter": selected_hyper,
                                "validation_metric_name": validation_name,
                                "validation_metric": validation_metric,
                                "candidate_results": json.dumps(candidates, sort_keys=True),
                                "convergence_status": convergence_status,
                                "convergence_n_iter": convergence_n_iter,
                                "fit_status": "complete",
                            }
                        )
                        for row_index in np.flatnonzero(role.eq("test").to_numpy()):
                            row = frame.iloc[row_index]
                            participant = str(row.participant_id)
                            condition = str(row.condition_id)
                            is_eligible = bool(eligible.iloc[row_index])
                            base: dict[str, Any] = {
                                "participant_id": participant,
                                "condition_id": condition,
                                "fold_id": fold_id,
                                "representation_family": family,
                                "representation_seed": seed,
                                "probe_target": task,
                                "true_value": labels[(participant, condition, task)],
                                "predicted_value": np.nan,
                                "condition_anchor": np.nan,
                                "final_clipped_prediction": np.nan,
                                "eligible": is_eligible,
                                "exclusion_reason": ""
                                if is_eligible
                                else "all_missing_common_windows",
                                "selected_hyperparameter": selected_hyper,
                                "hyperparameter_name": hyper_name,
                                "input_vector_hash": vector_sha256(raw[row_index])
                                if is_eligible
                                else "",
                                "parent_input_vector_hash": str(row.input_vector_hash)
                                if is_eligible
                                else "",
                                "contract_hash": a1["done"]["contract_hash"],
                                "source_group_contract_hash": source_group_contract_hash,
                                "run_id": RUN_ID,
                                "true_residual": np.nan,
                                **{column: np.nan for column in PROBABILITY_COLUMNS},
                                **{column: np.nan for column in CLASS_LEVEL_COLUMNS},
                                "input_group": input_group,
                                "input_group_label": GROUP_LABELS[input_group],
                                "group_dimension": len(columns),
                                "group_columns": json.dumps(list(columns)),
                                "fit_origin": "new_a2",
                            }
                            if task in STIMULUS_TASKS:
                                levels = class_levels[task]
                                for index, column in enumerate(CLASS_LEVEL_COLUMNS):
                                    base[column] = float(levels[index])
                                if is_eligible:
                                    value, probability = prediction_lookup[row_index]
                                    base["predicted_value"] = value
                                    for index, column in enumerate(PROBABILITY_COLUMNS):
                                        base[column] = float(probability[index])
                            else:
                                anchor = anchors[(fold_id, condition, task)]
                                truth = labels[(participant, condition, task)]
                                base["condition_anchor"] = anchor
                                base["true_residual"] = truth - anchor
                                if is_eligible:
                                    residual_value, saved_anchor = prediction_lookup[row_index]
                                    if not np.isclose(anchor, saved_anchor, atol=0.0, rtol=0.0):
                                        raise ValueError("A2 response anchor changed")
                                    base["predicted_value"] = residual_value
                                    base["final_clipped_prediction"] = float(
                                        np.clip(anchor + residual_value, 0.0, 1.0)
                                    )
                            prediction_rows.append(base)
    predictions = _normalise_seed(pd.DataFrame(prediction_rows))
    fits = _normalise_seed(pd.DataFrame(fit_rows))
    predictions = predictions.sort_values(
        [
            "representation_family",
            "representation_seed",
            "input_group",
            "probe_target",
            "fold_id",
            "condition_id",
        ],
        kind="stable",
    ).reset_index(drop=True)
    fits = fits.sort_values(
        ["representation_family", "representation_seed", "input_group", "probe_target", "fold_id"],
        kind="stable",
    ).reset_index(drop=True)
    return predictions, fits


def reuse_full_five(
    a1: Mapping[str, Any], source_group_contract_hash: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    oof = a1["oof"].copy()
    oof["parent_input_vector_hash"] = oof["input_vector_hash"]
    oof["source_group_contract_hash"] = source_group_contract_hash
    oof["input_group"] = "full_five"
    oof["input_group_label"] = GROUP_LABELS["full_five"]
    oof["group_dimension"] = 12
    oof["group_columns"] = json.dumps(list(GROUP_COLUMNS["full_five"]))
    oof["fit_origin"] = "reused_a1"
    fits = a1["fits"].copy()
    fits.insert(0, "input_group", "full_five")
    fits.insert(1, "input_group_label", GROUP_LABELS["full_five"])
    fits.insert(2, "group_dimension", 12)
    fits.insert(3, "group_columns", json.dumps(list(GROUP_COLUMNS["full_five"])))
    fits.insert(4, "fit_origin", "reused_a1")
    fits.insert(5, "fit_executed_in_a2", False)
    fits.insert(6, "a1_preprocessing_reused", True)
    fits.insert(7, "encoder_refit_in_a2", False)
    fits.insert(8, "pca_refit_in_a2", False)
    fits.insert(fits.columns.get_loc("pre_fusion_dimension") + 1, "probe_input_dimension", 12)
    fits.insert(
        fits.columns.get_loc("contract_hash") + 1,
        "source_group_contract_hash",
        source_group_contract_hash,
    )
    fits["fit_status"] = "reused_complete"
    return _normalise_seed(oof), _normalise_seed(fits)


def seed_average(oof: pd.DataFrame) -> pd.DataFrame:
    eligible = oof.loc[_bool(oof["eligible"])].copy()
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
            raise ValueError(f"Unexpected seed count for {key}: {len(group)}")
        row: dict[str, Any] = {
            "representation_family": family,
            "input_group": input_group,
            "probe_target": task,
            "fold_id": int(fold_id),
            "participant_id": participant,
            "condition_id": condition,
            "seed_count": expected,
            "true_value": float(group["true_value"].iloc[0]),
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
                        column: float(probability[index])
                        for index, column in enumerate(PROBABILITY_COLUMNS)
                    },
                    **{
                        column: float(levels[index])
                        for index, column in enumerate(CLASS_LEVEL_COLUMNS)
                    },
                }
            )
        else:
            anchor_values = group["condition_anchor"].to_numpy(dtype=float)
            if not np.allclose(anchor_values, anchor_values[0], atol=0.0, rtol=0.0):
                raise ValueError(f"Seed anchors differ for {key}")
            residual = float(group["predicted_value"].mean())
            row.update(
                {
                    "predicted_value": residual,
                    "condition_anchor": float(anchor_values[0]),
                    "final_clipped_prediction": float(
                        np.clip(anchor_values[0] + residual, 0.0, 1.0)
                    ),
                    **{column: np.nan for column in PROBABILITY_COLUMNS},
                    **{column: np.nan for column in CLASS_LEVEL_COLUMNS},
                }
            )
        rows.append(row)
    result = pd.DataFrame(rows).sort_values(keys, kind="stable").reset_index(drop=True)
    if len(result) != 3 * 5 * 4 * 80:
        raise ValueError(f"Expected 4,800 matrix predictions, observed {len(result)}")
    return result


def participant_metrics(analysis: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (family, input_group, task, participant), group in analysis.groupby(
        ["representation_family", "input_group", "probe_target", "participant_id"], sort=False
    ):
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
                "confusion_matrix": "",
                "class_levels": "",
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
                "condition_count": len(group),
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
    return tuple(float(value) for value in np.quantile(values[draws].mean(axis=1), [0.025, 0.975]))


def interpretation_category(task: str, estimate: float, low: float, high: float) -> str:
    reference = 1.0 / 3.0 if task in STIMULUS_TASKS else 0.0
    if task in STIMULUS_TASKS:
        return (
            "descriptively_recoverable"
            if low > reference + TOLERANCE
            else "directional_decoding_pattern"
            if estimate > reference + TOLERANCE
            else "not_recoverable_in_audit"
        )
    return (
        "robust_incremental_response_information"
        if high < -TOLERANCE
        else "directional_personal_response_increment"
        if estimate < -TOLERANCE
        else "no_increment_beyond_anchor"
    )


def group_summary(metrics: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (family, input_group, task), group in metrics.groupby(
        ["representation_family", "input_group", "probe_target"], sort=False
    ):
        ordered = group.set_index("participant_id").loc[list(PARTICIPANTS)]
        values = ordered["main_metric_value"].to_numpy(dtype=float)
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


def replace_full_metrics_with_a1(
    metrics: pd.DataFrame, summary: pd.DataFrame, a1: Mapping[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    new_metrics = metrics.loc[~metrics["input_group"].eq("full_five")].copy()
    full_metrics = a1["participant"].copy()
    full_metrics.insert(1, "input_group", "full_five")
    metrics_out = pd.concat([new_metrics, full_metrics], ignore_index=True)[metrics.columns]
    new_summary = summary.loc[~summary["input_group"].eq("full_five")].copy()
    full_summary = a1["summary"].copy()
    full_summary.insert(2, "input_group", "full_five")
    full_summary.insert(3, "input_group_label", GROUP_LABELS["full_five"])
    summary_out = pd.concat([new_summary, full_summary], ignore_index=True)[summary.columns]
    return (
        metrics_out.sort_values(
            ["representation_family", "input_group", "probe_target", "fold_id"], kind="stable"
        ).reset_index(drop=True),
        summary_out.sort_values(
            ["representation_family", "input_group", "probe_target"], kind="stable"
        ).reset_index(drop=True),
    )


def build_main_table(summary: pd.DataFrame) -> pd.DataFrame:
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


def build_contrasts(metrics: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    participant_rows: list[dict[str, Any]] = []
    group_rows: list[dict[str, Any]] = []
    stimulus_contrasts = (
        ("full_minus_non_video", "full_five", "non_video"),
        ("video_minus_non_video", "video", "non_video"),
        ("full_minus_video", "full_five", "video"),
    )
    for family in FAMILIES:
        for task in STIMULUS_TASKS:
            task_frame = metrics.loc[
                metrics["representation_family"].eq(family) & metrics["probe_target"].eq(task)
            ]
            indexed = task_frame.set_index(["input_group", "participant_id"])
            for contrast_id, left, right in stimulus_contrasts:
                differences: list[float] = []
                for participant in PARTICIPANTS:
                    left_value = float(indexed.loc[(left, participant), "main_metric_value"])
                    right_value = float(indexed.loc[(right, participant), "main_metric_value"])
                    difference = left_value - right_value
                    differences.append(difference)
                    participant_rows.append(
                        {
                            "representation_family": family,
                            "probe_target": task,
                            "contrast_id": contrast_id,
                            "left_group": left,
                            "right_group": right,
                            "metric_name": "paired_balanced_accuracy_difference",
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
                        "metric_name": "paired_balanced_accuracy_difference",
                        "estimate": float(values.mean()),
                        "ci95_low": low,
                        "ci95_high": high,
                        "participant_count": 9,
                        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
                        "bootstrap_seed": BOOTSTRAP_SEED,
                    }
                )
        for task in RESPONSE_TASKS:
            task_frame = metrics.loc[
                metrics["representation_family"].eq(family) & metrics["probe_target"].eq(task)
            ].set_index(["input_group", "participant_id"])
            differences = []
            for participant in PARTICIPANTS:
                left_value = float(task_frame.loc[("full_five", participant), "probe_mae"])
                right_value = float(task_frame.loc[("non_video", participant), "probe_mae"])
                difference = left_value - right_value
                differences.append(difference)
                participant_rows.append(
                    {
                        "representation_family": family,
                        "probe_target": task,
                        "contrast_id": "full_mae_minus_non_video_mae",
                        "left_group": "full_five",
                        "right_group": "non_video",
                        "metric_name": "paired_probe_mae_difference",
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
                    "contrast_id": "full_mae_minus_non_video_mae",
                    "left_group": "full_five",
                    "right_group": "non_video",
                    "metric_name": "paired_probe_mae_difference",
                    "estimate": float(values.mean()),
                    "ci95_low": low,
                    "ci95_high": high,
                    "participant_count": 9,
                    "bootstrap_replicates": BOOTSTRAP_REPLICATES,
                    "bootstrap_seed": BOOTSTRAP_SEED,
                }
            )
    return pd.DataFrame(group_rows), pd.DataFrame(participant_rows)


def build_plot_data(metrics: pd.DataFrame, summary: pd.DataFrame) -> pd.DataFrame:
    group = summary[
        [
            "representation_family",
            "representation_label",
            "input_group",
            "input_group_label",
            "probe_target",
            "estimate",
            "ci95_low",
            "ci95_high",
        ]
    ].copy()
    group.insert(0, "record_type", "group")
    group["participant_id"] = ""
    group = group.rename(columns={"estimate": "value"})
    participant = metrics[
        [
            "representation_family",
            "input_group",
            "probe_target",
            "participant_id",
            "main_metric_value",
        ]
    ].copy()
    participant.insert(0, "record_type", "participant")
    participant["representation_label"] = participant["representation_family"].map(FAMILY_LABELS)
    participant["input_group_label"] = participant["input_group"].map(GROUP_LABELS)
    participant = participant.rename(columns={"main_metric_value": "value"})
    participant["ci95_low"] = np.nan
    participant["ci95_high"] = np.nan
    return pd.concat([group, participant], ignore_index=True)[group.columns]


def draw_figure(plot_path: Path, png_path: Path, pdf_path: Path) -> None:
    data = pd.read_csv(plot_path)
    colors = {
        "physiology": "#2166ac",
        "behaviour": "#67a9cf",
        "video": "#b2182b",
        "non_video": "#ef8a62",
        "full_five": "#4d4d4d",
    }
    offsets = dict(zip(GROUPS, np.linspace(-0.28, 0.28, len(GROUPS)), strict=True))
    family_x = {family: index for index, family in enumerate(FAMILIES)}
    participant_jitter = dict(
        zip(PARTICIPANTS, np.linspace(-0.018, 0.018, len(PARTICIPANTS)), strict=True)
    )
    panel_titles = {
        "intensity": "A  Intensity balanced accuracy",
        "frequency": "B  Frequency balanced accuracy",
        "relaxation_residual": "C  Relaxation residual ΔMAE",
        "discomfort_residual": "D  Discomfort residual ΔMAE",
    }
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0))
    for axis, task in zip(axes.flat, TASKS, strict=True):
        reference = 1.0 / 3.0 if task in STIMULUS_TASKS else 0.0
        axis.axhline(reference, color="#666666", linestyle="--", linewidth=1.1)
        for input_group in GROUPS:
            groups = data.loc[
                data["record_type"].eq("group")
                & data["probe_target"].eq(task)
                & data["input_group"].eq(input_group)
            ]
            for row in groups.itertuples(index=False):
                x = family_x[row.representation_family] + offsets[input_group]
                axis.errorbar(
                    x,
                    row.value,
                    yerr=[[row.value - row.ci95_low], [row.ci95_high - row.value]],
                    fmt="o",
                    color=colors[input_group],
                    capsize=3,
                    markersize=6,
                    linewidth=1.5,
                    label=GROUP_LABELS[input_group]
                    if row.representation_family == FAMILIES[0]
                    else None,
                    zorder=3,
                )
                points = data.loc[
                    data["record_type"].eq("participant")
                    & data["probe_target"].eq(task)
                    & data["input_group"].eq(input_group)
                    & data["representation_family"].eq(row.representation_family)
                ]
                axis.scatter(
                    [x + participant_jitter[str(value)] for value in points["participant_id"]],
                    points["value"],
                    s=13,
                    facecolors="white",
                    edgecolors=colors[input_group],
                    linewidths=0.7,
                    alpha=0.72,
                    zorder=2,
                )
        axis.set_xticks(range(3), [FAMILY_LABELS[family] for family in FAMILIES])
        axis.set_title(panel_titles[task])
        axis.set_ylabel("Balanced accuracy" if task in STIMULUS_TASKS else "ΔMAE (probe − anchor)")
        axis.grid(axis="y", color="#dddddd", linewidth=0.7)
        if task == "intensity":
            axis.legend(frameon=False, ncol=2, fontsize=9)
        if task in RESPONSE_TASKS:
            axis.annotate(
                "negative = better than anchor",
                xy=(0.02, 0.03),
                xycoords="axes fraction",
                fontsize=8,
                color="#555555",
            )
    fig.suptitle("FMQ-9 modality-source decomposition audit", fontsize=14)
    fig.tight_layout()
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def markdown_table(frame: pd.DataFrame) -> str:
    headers = [str(column) for column in frame.columns]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    lines.extend(
        "| " + " | ".join(str(value) for value in row) + " |"
        for row in frame.itertuples(index=False, name=None)
    )
    return "\n".join(lines)


def write_reports(
    audit_root: Path,
    table: pd.DataFrame,
    summary: pd.DataFrame,
    contrasts: pd.DataFrame,
    participant_contrasts: pd.DataFrame,
    source_group_contract_hash: str,
) -> None:
    response_increment = summary.loc[
        summary["probe_target"].isin(RESPONSE_TASKS) & summary["estimate"].lt(-TOLERANCE)
    ]
    report = f"""# Modality-source decomposition audit

Status before independent verification: **COMPLETE, VERIFICATION PENDING**

This A2 diagnostic used A1 PASS artifacts as read-only inputs. It reused the same
9 participants, 81 ratings, 545 common-valid windows, 80 eligible
participant-condition units, P004/C6 exclusion, 7/1/1 roles, fold-local PCA scores,
labels, and anchors. No encoder or PCA was refit.

Source-group contract SHA-256: `{source_group_contract_hash}`. A2 executed 720 new
linear/Ridge fit units and reused 180 A1 Full-five units keywise.

## Main 15 × 4 table

{markdown_table(table)}

## Matched contrasts

{markdown_table(contrasts[["representation_family", "probe_target", "contrast_id", "estimate", "ci95_low", "ci95_high"]])}

## Scope

These results concern extractability from the tested PCA interface. Source-group
association is not modality causality, stimulus decoding is not emotion recognition,
and probe-readable information need not be used by the final fusion model. No new
Holm family or post-hoc winner claim was introduced.

Independent verification is recorded in `outputs/source_group_verifier_report.json`.
The final status is recorded only in `SOURCE_GROUP_AUDIT_DONE.json`.
"""
    (audit_root / "SOURCE_GROUP_AUDIT_REPORT.md").write_text(report, encoding="utf-8")

    lines = [
        "# Source-group scientific interpretation freeze",
        "",
        "## Observed",
        "",
    ]
    for row in summary.itertuples(index=False):
        lines.append(
            f"- {row.representation_label} / {row.input_group_label} / {row.probe_target}: "
            f"{row.interpretation_category}; estimate={row.estimate:.4f}, 95% CI [{row.ci95_low:.4f}, {row.ci95_high:.4f}]."
        )
    lines.extend(["", "## Matched source evidence", ""])
    for row in contrasts.itertuples(index=False):
        lines.append(
            f"- {FAMILY_LABELS[row.representation_family]} / {row.probe_target} / {row.contrast_id}: "
            f"paired difference={row.estimate:.4f}, 95% CI [{row.ci95_low:.4f}, {row.ci95_high:.4f}]."
        )
    lines.extend(["", "## Largest participant contributions", ""])
    for (family, task, contrast_id), group in participant_contrasts.groupby(
        ["representation_family", "probe_target", "contrast_id"], sort=False
    ):
        row = group.iloc[np.argmax(np.abs(group["paired_difference"].to_numpy(dtype=float)))]
        lines.append(
            f"- {FAMILY_LABELS[family]} / {task} / {contrast_id}: largest absolute paired difference was "
            f"{row.paired_difference:.4f} for {row.participant_id}."
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- Video dominance may be described only where Video-only is clearly recoverable, Non-video is not comparably clear, and Full-five has no clear additional paired gain over Video-only.",
            f"- Groups with a negative response ΔMAE point estimate: {len(response_increment)} of 30 response cells; interval categories above determine whether any increment is directional or robust.",
            "- Differences among Physiology, Behaviour, Video, and their combinations describe accessible information at the frozen interface, not causal effects of a modality.",
            "",
            "## Unknown",
            "",
            "- Whether the final fusion model uses any source-group information decoded here.",
            "- Whether information discarded before the frozen PCA interface would change source attribution.",
            "- Whether participant calibration, larger N, or unseen conditions would preserve these directions.",
            "- Whether a group-level effect is distributed across its constituent modalities.",
            "",
        ]
    )
    (audit_root / "SOURCE_GROUP_INTERPRETATION_FREEZE.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def run_audit(
    a1_root: Path, audit_root: Path, fold_ids: Sequence[int], dry_run: bool
) -> dict[str, Any]:
    a1, contract_hash = freeze_contract(a1_root, audit_root)
    new_oof, new_fits = run_new_fit_units(a1, contract_hash, fold_ids)
    output_root = audit_root / "outputs"
    if dry_run:
        write_csv(output_root / "source_group_oof_predictions.csv", new_oof)
        write_csv(output_root / "source_group_fit_manifest.csv", new_fits)
        payload = {
            "status": "PASS" if len(new_fits) == 80 * len(fold_ids) else "FAIL",
            "fold_ids": list(fold_ids),
            "new_fit_units": len(new_fits),
            "expected_fit_units": 80 * len(fold_ids),
            "prediction_rows": len(new_oof),
            "eligible_prediction_rows": int(_bool(new_oof["eligible"]).sum()),
            "group_dimensions": {group: len(GROUP_COLUMNS[group]) for group in NEW_GROUPS},
            "all_converged": bool(
                new_fits["convergence_status"].isin(("converged", "closed_form_complete")).all()
            ),
            "test_leakage_flags_false": bool(
                (
                    ~new_fits[
                        [
                            "test_used_for_preprocessing",
                            "test_used_for_model_fitting",
                            "test_used_for_hyperparameter_selection",
                        ]
                    ].astype(bool)
                )
                .all()
                .all()
            ),
            "pca_refit_false": bool((~new_fits["pca_refit_in_a2"].astype(bool)).all()),
        }
        write_json(audit_root / "CHECKPOINT_G_DRY_RUN.json", payload)
        return payload
    if len(new_fits) != 720:
        raise ValueError(f"Expected 720 new fit units, observed {len(new_fits)}")
    full_oof, full_fits = reuse_full_five(a1, contract_hash)
    all_oof = pd.concat([new_oof, full_oof], ignore_index=True, sort=False)
    all_fits = pd.concat([new_fits, full_fits], ignore_index=True, sort=False)
    all_oof = (
        _normalise_seed(all_oof)
        .sort_values(
            [
                "representation_family",
                "representation_seed",
                "input_group",
                "probe_target",
                "fold_id",
                "condition_id",
            ],
            kind="stable",
        )
        .reset_index(drop=True)
    )
    all_fits = (
        _normalise_seed(all_fits)
        .sort_values(
            [
                "representation_family",
                "representation_seed",
                "input_group",
                "probe_target",
                "fold_id",
            ],
            kind="stable",
        )
        .reset_index(drop=True)
    )
    if len(all_fits) != 900 or len(all_oof) != 8100:
        raise ValueError(f"Matrix inventory mismatch: fits={len(all_fits)}, oof={len(all_oof)}")
    analysis = seed_average(all_oof)
    metrics = participant_metrics(analysis)
    summary = group_summary(metrics)
    metrics, summary = replace_full_metrics_with_a1(metrics, summary, a1)
    table = build_main_table(summary)
    contrasts, participant_contrast = build_contrasts(metrics)
    plot_data = build_plot_data(metrics, summary)
    write_csv(output_root / "source_group_oof_predictions.csv", all_oof)
    write_csv(output_root / "source_group_fit_manifest.csv", all_fits)
    write_csv(output_root / "source_group_seed_averaged_predictions.csv", analysis)
    write_csv(output_root / "source_group_participant_metrics.csv", metrics)
    write_csv(output_root / "source_group_summary.csv", summary)
    write_csv(output_root / "source_group_matched_contrasts.csv", contrasts)
    write_csv(output_root / "source_group_participant_contrasts.csv", participant_contrast)
    write_csv(output_root / "source_group_main_table.csv", table)
    plot_path = output_root / "source_group_plot_data.csv"
    write_csv(plot_path, plot_data)
    draw_figure(
        plot_path,
        output_root / "figure_source_group_audit.png",
        output_root / "figure_source_group_audit.pdf",
    )
    write_reports(audit_root, table, summary, contrasts, participant_contrast, contract_hash)
    checkpoint = {
        "status": "PASS",
        "new_fit_units": len(new_fits),
        "reused_a1_fit_units": len(full_fits),
        "matrix_fit_units": len(all_fits),
        "oof_rows": len(all_oof),
        "eligible_oof_rows": int(_bool(all_oof["eligible"]).sum()),
        "result_cells": len(summary),
        "matched_contrasts": len(contrasts),
        "verification_pending": True,
    }
    write_json(output_root / "CHECKPOINT_H.json", checkpoint)
    return checkpoint


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("preflight", "dry-run", "full"), default="full")
    parser.add_argument("--a1-root", type=Path, default=A1_ROOT)
    parser.add_argument("--audit-root", type=Path, default=AUDIT_ROOT)
    parser.add_argument("--fold", type=int, default=2)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    args.audit_root.mkdir(parents=True, exist_ok=True)
    try:
        if args.mode == "preflight":
            _, contract_hash = freeze_contract(args.a1_root, args.audit_root)
            payload = {
                "status": "PASS",
                "source_group_contract_hash": contract_hash,
                "expected_new_fit_units": 720,
            }
        elif args.mode == "dry-run":
            if not 1 <= args.fold <= 9:
                raise ValueError("--fold must be 1..9")
            payload = run_audit(args.a1_root, args.audit_root, [args.fold], True)
        else:
            payload = run_audit(args.a1_root, args.audit_root, list(range(1, 10)), False)
        print(json.dumps(payload, indent=2, sort_keys=True, default=_json_default))
        return 0
    except Exception as error:
        payload = {
            "overall_status": "BLOCKED" if args.mode in ("preflight", "dry-run") else "FAIL",
            "mode": args.mode,
            "error_type": type(error).__name__,
            "error": str(error),
        }
        write_json(args.audit_root / "SOURCE_GROUP_AUDIT_BLOCKED.json", payload)
        print(json.dumps(payload, indent=2, sort_keys=True), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
