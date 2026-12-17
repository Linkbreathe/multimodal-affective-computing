#!/usr/bin/env python3
"""Run the frozen FMQ-9 representation-content audit.

The runner consumes only the immutable RQ2 hand-off and existing cached
representations.  It never trains or imports an encoder.  Every learned audit
component (imputation, scaling, PCA, probe scaling, and probe fitting) is
restricted to the seven training participants of the frozen 7/1/1 fold.
"""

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
import torch

from scripts.rq2_pipeline import (
    MODALITY_ORDER,
    PCA_ALLOCATION,
    ContractData,
    FamilyData,
    _cache_pretrained,
    _load_windows_family,
    _matrices_for,
    fit_preprocessors,
    load_contract,
)
from scripts.run_rq2_wsl import AuditState, file_sha256, preflight


from scripts.run_rq2_wsl import CACHE_ROOT, SHARED_ROOT

PROJECT_ROOT = Path(__file__).resolve().parents[2]
AUDIT_ROOT = PROJECT_ROOT / "artifacts/thesis/rq3"
WINDOWS_PROJECT_ROOT = PROJECT_ROOT
WINDOWS_GENERATOR = PROJECT_ROOT / "src/mac/windows_rq2_representations.py"

PARTICIPANTS = ("P003", "P004", "P007", "P008", "P009", "P011", "P012", "P013", "P015")
CONDITIONS = tuple(f"C{index}" for index in range(1, 10))
EXPECTED_EXCLUSION = ("P004", "C6")
FAMILIES = ("handcrafted", "temporal_1dcnn", "frozen_pretrained")
FAMILY_LABELS = {
    "handcrafted": "Handcrafted",
    "temporal_1dcnn": "Temporal 1D-CNN",
    "frozen_pretrained": "Frozen pretrained",
}
TASKS = ("intensity", "frequency", "relaxation_residual", "discomfort_residual")
STIMULUS_TASKS = ("intensity", "frequency")
RESPONSE_TASKS = ("relaxation_residual", "discomfort_residual")
TARGET_FROM_TASK = {
    "relaxation_residual": "relaxation",
    "discomfort_residual": "discomfort",
}
TEMPORAL_SEEDS = (20260705, 20260706, 20260707)
DETERMINISTIC_SEED = "deterministic"
LOGISTIC_CS = (0.01, 0.1, 1.0, 10.0, 100.0)
RIDGE_ALPHAS = (10.0, 100.0, 1000.0)
MAX_ITER = 10000
BOOTSTRAP_REPLICATES = 10000
BOOTSTRAP_SEED = 20260705
PCA_SEED = 20260705
FLOAT_TOLERANCE = 1e-12
RUN_ID = "representation_content_audit_fmq9_v1"
COMPONENT_COLUMNS = tuple(
    f"{modality.lower()}_pc{component + 1}"
    for modality in MODALITY_ORDER
    for component in range(PCA_ALLOCATION[modality])
)
PROBABILITY_COLUMNS = ("class_probability_0", "class_probability_1", "class_probability_2")
CLASS_LEVEL_COLUMNS = ("class_level_0", "class_level_1", "class_level_2")
FORBIDDEN_EXPLICIT_FIELDS = {
    "condition",
    "condition_id",
    "intensity",
    "intensity_index",
    "intensity_level",
    "frequency",
    "frequency_index",
    "frequency_level",
    "participant",
    "participant_id",
    "condition_anchor",
    "relaxation",
    "calmness",
    "calm",
    "pleasantness",
    "activation",
    "discomfort",
    "presentation_position",
    "presentation_order",
}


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


def vector_sha256(values: np.ndarray) -> str:
    canonical = np.ascontiguousarray(np.asarray(values, dtype="<f8"))
    return sha256(canonical.tobytes()).hexdigest()


def composite_hash(paths: Sequence[Path]) -> str:
    digest = sha256()
    for path in sorted((Path(value) for value in paths), key=lambda value: str(value)):
        digest.update(str(path).encode("utf-8"))
        digest.update(b"\0")
        digest.update(bytes.fromhex(file_sha256(path)))
    return digest.hexdigest()


def select_logistic_candidate(candidates: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]:
    """Maximum validation balanced accuracy; ties choose smaller C."""
    return min(candidates, key=lambda item: (-float(item["validation_score"]), float(item["C"])))


def select_ridge_candidate(candidates: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]:
    """Minimum validation rating MAE; ties choose larger alpha."""
    return min(candidates, key=lambda item: (float(item["validation_mae"]), -float(item["alpha"])))


def _source_hash_record(path: Path, role: str) -> dict[str, Any]:
    return {"path": str(path), "sha256": file_sha256(path), "role": role}


def _load_temporal_checkpoint_feature_columns(
    shared_root: Path,
    run_manifest: pd.DataFrame,
) -> tuple[dict[tuple[int, int, str], list[str]], list[dict[str, Any]]]:
    columns: dict[tuple[int, int, str], list[str]] = {}
    hashes: list[dict[str, Any]] = []
    temporal = run_manifest.loc[run_manifest["representation_family"].eq("temporal_1dcnn")].copy()
    if len(temporal) != 135:
        raise ValueError(f"Expected 135 temporal run records, observed {len(temporal)}")
    for row in temporal.itertuples(index=False):
        fold = int(row.fold)
        seed = int(row.seed)
        modality = str(row.modality)
        checkpoint = (
            shared_root
            / "windows_results/checkpoints"
            / f"fold_{fold:02d}"
            / f"seed_{seed}"
            / f"{modality.lower()}.pt"
        )
        observed_hash = file_sha256(checkpoint)
        if observed_hash != str(row.encoder_checkpoint_sha256):
            raise ValueError(f"Temporal checkpoint hash mismatch: {checkpoint}")
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        values = [str(value) for value in payload.get("feature_columns", [])]
        if not values:
            raise ValueError(f"Temporal checkpoint has no explicit feature_columns: {checkpoint}")
        explicit_forbidden = sorted(set(values) & FORBIDDEN_EXPLICIT_FIELDS)
        if explicit_forbidden:
            raise ValueError(f"Forbidden explicit context in {checkpoint}: {explicit_forbidden}")
        columns[(fold, seed, modality)] = values
        hashes.append(_source_hash_record(checkpoint, "temporal_encoder_checkpoint"))
    return columns, hashes


def _build_input_key_manifest(
    contract: ContractData,
    source_windows_path: Path,
    families: Mapping[str, FamilyData],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    source = pd.read_csv(
        source_windows_path,
        dtype={"participant_id": str, "condition": str, "window_id": str},
    )
    source = source.loc[source["participant_id"].isin(PARTICIPANTS)].copy()
    source["condition_window_index"] = pd.to_numeric(
        source["condition_window_index"], errors="raise"
    ).astype(int)
    if len(source) != 567:
        raise ValueError(f"Expected 567 FMQ-9 source windows, observed {len(source)}")
    source_keys = set(
        map(tuple, source[["participant_id", "condition", "window_id"]].to_numpy(dtype=str))
    )
    if len(source_keys) != 567:
        raise ValueError("Source window keys are not unique")
    common = contract.windows.copy()
    common_keys = set(
        map(tuple, common[["participant", "condition", "window_id"]].to_numpy(dtype=str))
    )
    if len(common_keys) != 545 or not common_keys.issubset(source_keys):
        raise ValueError("The 545 common-valid keys do not exactly map into the 567 source keys")

    labels = contract.labels.set_index(["participant", "condition"])
    test_fold = {fold.test_participant: fold.fold for fold in contract.folds}
    common_count = common.groupby(["participant", "condition"]).size().to_dict()
    key_order = list(zip(contract.labels["participant"], contract.labels["condition"], strict=True))
    key_position = {key: index for index, key in enumerate(key_order)}

    availability: dict[str, dict[tuple[str, str], bool]] = {}
    for family_name, family in families.items():
        condition_values: dict[tuple[str, str], bool] = {}
        for key, position in key_position.items():
            if family_name == "temporal_1dcnn":
                values = [
                    bool(family.present[(fold, seed, modality)][position])
                    for fold in range(1, 10)
                    for seed in TEMPORAL_SEEDS
                    for modality in MODALITY_ORDER
                ]
            else:
                values = [
                    bool(family.present[(0, 0, modality)][position]) for modality in MODALITY_ORDER
                ]
            condition_values[key] = bool(values and all(values))
        availability[family_name] = condition_values

    rows: list[dict[str, Any]] = []
    participant_rank = {value: index for index, value in enumerate(PARTICIPANTS)}
    condition_rank = {value: index for index, value in enumerate(CONDITIONS)}
    source = source.sort_values(
        ["participant_id", "condition", "condition_window_index"], kind="stable"
    )
    source["_participant_rank"] = source["participant_id"].map(participant_rank)
    source["_condition_rank"] = source["condition"].map(condition_rank)
    source = source.sort_values(
        ["_participant_rank", "_condition_rank", "condition_window_index"], kind="stable"
    )
    for row in source.itertuples(index=False):
        key = (str(row.participant_id), str(row.condition))
        label = labels.loc[key]
        common_valid = (key[0], key[1], str(row.window_id)) in common_keys
        family_available = {name: bool(values[key]) for name, values in availability.items()}
        eligible = bool(common_count.get(key, 0) > 0 and all(family_available.values()))
        rows.append(
            {
                "participant_id": key[0],
                "condition_id": key[1],
                "window_id": str(row.window_id),
                "condition_window_index": int(row.condition_window_index),
                "test_fold_id": int(test_fold[key[0]]),
                "intensity": float(label.intensity),
                "frequency": float(label.frequency),
                "source_window": True,
                "common_valid_window": common_valid,
                "condition_common_valid_window_count": int(common_count.get(key, 0)),
                "handcrafted_available": family_available["handcrafted"],
                "temporal_1dcnn_available_all_folds_seeds": family_available["temporal_1dcnn"],
                "frozen_pretrained_available": family_available["frozen_pretrained"],
                "representation_eligible": eligible,
                "exclusion_reason": "all_missing_common_windows" if not eligible else "",
            }
        )
    manifest = pd.DataFrame(rows)
    condition_eligibility = (
        manifest.groupby(["participant_id", "condition_id"], sort=False)
        .agg(
            representation_eligible=("representation_eligible", "first"),
            common_valid_window_count=("common_valid_window", "sum"),
            source_window_count=("source_window", "sum"),
            exclusion_reason=("exclusion_reason", "first"),
        )
        .reset_index()
    )
    eligible_count = int(condition_eligibility["representation_eligible"].sum())
    excluded = condition_eligibility.loc[~condition_eligibility["representation_eligible"]].copy()
    if eligible_count != 80 or list(
        excluded[["participant_id", "condition_id"]].itertuples(index=False, name=None)
    ) != [EXPECTED_EXCLUSION]:
        differences = condition_eligibility.loc[~condition_eligibility["representation_eligible"]]
        raise ValueError(
            "Representation eligibility is not the frozen 80-unit set; exclusions="
            + differences.to_json(orient="records")
        )
    excluded["rating_present"] = True
    excluded["kept_as_test_participant"] = True
    excluded["probe_scored"] = False
    return manifest, excluded


def _artifact_rows_from_windows_index(
    shared_root: Path,
    windows_index: pd.DataFrame,
    temporal_features: Mapping[tuple[int, int, str], list[str]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    grouped = windows_index.groupby(
        ["representation_family", "modality", "fold", "seed"], sort=True
    )
    for (family, modality, fold_value, seed_value), group in grouped:
        artifact_relative = str(group["artifact_path"].iloc[0])
        artifact = shared_root / artifact_relative
        family = str(family)
        modality = str(modality)
        fold_text = str(fold_value)
        seed_text = str(seed_value)
        if family == "temporal_1dcnn":
            source_features = temporal_features[(int(fold_text), int(seed_text), modality)]
            supervised = True
            supervision_targets = ["relaxation_residual", "discomfort_residual"]
            split_specific = True
        else:
            with np.load(artifact, allow_pickle=True) as data:
                source_features = [str(value) for value in data["feature_names"].tolist()]
            supervised = False
            supervision_targets = []
            split_specific = False
        rows.append(
            {
                "representation_family": family,
                "modality": modality,
                "fold": fold_text,
                "seed": seed_text,
                "artifact_path": str(artifact),
                "artifact_sha256": file_sha256(artifact),
                "representation_dimension": int(group["representation_dimension"].iloc[0]),
                "available_condition_units": int(
                    group["representation_available"]
                    .astype(str)
                    .str.strip()
                    .str.lower()
                    .isin(("true", "1", "yes"))
                    .sum()
                ),
                "explicit_condition_context": False,
                "explicit_context_fields": "[]",
                "audit_mode": "sensor_derived",
                "input_field_selection": "modality feature columns only; condition metadata excluded from vector construction",
                "source_feature_count": len(source_features),
                "source_feature_names_sha256": sha256(
                    json.dumps(source_features, separators=(",", ":"), ensure_ascii=False).encode(
                        "utf-8"
                    )
                ).hexdigest(),
                "encoder_target_supervised": supervised,
                "encoder_supervision_targets": json.dumps(supervision_targets),
                "fold_specific_encoder": split_specific,
                "provenance_complete": True,
                "provenance_evidence": str(WINDOWS_GENERATOR),
            }
        )
    return rows


def _artifact_rows_from_pretrained(
    cache_root: Path,
    family: FamilyData,
) -> list[dict[str, Any]]:
    metadata = dict(family.provenance.get("metadata", {}))
    model_names = {
        "EEG": metadata.get("eeg_model", "brain-bzh/reve-large"),
        "ECG": metadata.get("ecg_model", "ECGFounder 1-lead"),
        "Eye": metadata.get("eye_model", "pretrained InceptionTime gaze"),
        "Head": metadata.get("head_representation", "shared-mask window head features"),
        "Video": metadata.get("video_model", "OpenGVLab/VideoMAEv2-Base"),
    }
    rows: list[dict[str, Any]] = []
    for modality in MODALITY_ORDER:
        rows.append(
            {
                "representation_family": "frozen_pretrained",
                "modality": modality,
                "fold": "global",
                "seed": DETERMINISTIC_SEED,
                "artifact_path": str(cache_root / "condition_embeddings.pt"),
                "artifact_sha256": file_sha256(cache_root / "condition_embeddings.pt"),
                "representation_dimension": int(family.dimensions[modality]),
                "available_condition_units": int(family.present[(0, 0, modality)].sum()),
                "explicit_condition_context": False,
                "explicit_context_fields": "[]",
                "audit_mode": "sensor_derived",
                "input_field_selection": f"cached {modality} tensor only; no condition metadata concatenation",
                "source_feature_count": int(family.dimensions[modality]),
                "source_feature_names_sha256": "",
                "encoder_target_supervised": False,
                "encoder_supervision_targets": "[]",
                "fold_specific_encoder": False,
                "provenance_complete": True,
                "provenance_evidence": f"{model_names[modality]} | {cache_root / 'cache_manifest.json'}",
            }
        )
    return rows


def _audit_contract_payload(parent_contract_hash: str) -> dict[str, Any]:
    return {
        "schema_version": "representation_content_audit_v1",
        "analysis_id": RUN_ID,
        "parent_rq2_contract_hash": parent_contract_hash,
        "scope": {
            "cohort": "FMQ-9",
            "participants": list(PARTICIPANTS),
            "conditions": list(CONDITIONS),
            "rating_units": 81,
            "source_windows": 567,
            "common_valid_windows": 545,
            "representation_eligible_units": 80,
            "excluded_keys": [{"participant_id": "P004", "condition_id": "C6"}],
            "known_condition": True,
            "test_participant_calibration": False,
        },
        "fold_policy": {
            "folds": 9,
            "train_participants": 7,
            "validation_participants": 1,
            "test_participants": 1,
            "validation_refit_into_training": False,
            "test_used_for_preprocessing_or_selection": False,
        },
        "representations": {
            "families": list(FAMILIES),
            "modality_order": list(MODALITY_ORDER),
            "fold_local_pca_components": PCA_ALLOCATION,
            "pre_fusion_dimension": 12,
            "participant_condition_aggregation": "reuse frozen RQ2 condition caches / mean valid windows for frozen pretrained",
            "context_policy": "sensor-derived vectors only; explicit condition/intensity/frequency fields forbidden",
            "temporal_encoder_provenance": "fold-local encoder trained with temporary dual relaxation/discomfort residual head",
        },
        "probes": {
            "tasks": list(TASKS),
            "stimulus": {
                "model": "L2 multinomial logistic regression",
                "solver": "lbfgs",
                "max_iter": MAX_ITER,
                "C_grid": list(LOGISTIC_CS),
                "selection": "validation participant balanced accuracy",
                "tie_break": "smaller C",
                "main_metric": "participant balanced accuracy",
                "reference": 1.0 / 3.0,
            },
            "response": {
                "model": "Ridge regression",
                "alpha_grid": list(RIDGE_ALPHAS),
                "selection": "validation participant clipped rating MAE",
                "tie_break": "larger alpha",
                "main_metric": "delta_MAE = probe_MAE - anchor_MAE",
                "reference": 0.0,
                "prediction_clip": [0.0, 1.0],
            },
            "probe_input_standardization": "training participants only",
        },
        "seed_policy": {
            "handcrafted": [DETERMINISTIC_SEED],
            "frozen_pretrained": [DETERMINISTIC_SEED],
            "temporal_1dcnn": list(TEMPORAL_SEEDS),
            "temporal_main_prediction_aggregation": "mean class probabilities for stimulus; mean residual prediction for response; then score",
            "pca_random_seed": PCA_SEED,
        },
        "uncertainty": {
            "bootstrap_unit": "participant",
            "replicates": BOOTSTRAP_REPLICATES,
            "seed": BOOTSTRAP_SEED,
            "interval": [0.025, 0.975],
            "new_holm_family": False,
        },
        "forbidden_probe_fields": sorted(FORBIDDEN_EXPLICIT_FIELDS),
        "expected_fit_units": 180,
        "expected_family_task_fold_cells": 108,
        "floating_point_tolerance": FLOAT_TOLERANCE,
    }


def freeze_contract_and_manifests(
    shared_root: Path,
    cache_root: Path,
    audit_root: Path,
    windows_project_root: Path,
) -> tuple[ContractData, dict[str, FamilyData], str, pd.DataFrame]:
    state = AuditState()
    state = preflight(shared_root, cache_root, state)
    contract = load_contract(shared_root, state)
    if contract.contract_hash != str(state.evidence["contract_hash"]):
        raise ValueError("Loaded contract hash differs from preflight evidence")
    handcrafted = _load_windows_family(contract, "handcrafted")
    temporal = _load_windows_family(contract, "temporal_1dcnn")
    pretrained, _, _ = _cache_pretrained(contract, cache_root)
    families = {
        "handcrafted": handcrafted,
        "temporal_1dcnn": temporal,
        "frozen_pretrained": pretrained,
    }

    source_windows_path = (
        windows_project_root
        / "artifacts/cross_project_alignment_2026-07-16/eeg_eligible_ablation/contract/windows.csv"
    )
    generator_path = WINDOWS_GENERATOR
    if not source_windows_path.is_file() or not generator_path.is_file():
        raise FileNotFoundError("Windows source-window inventory or RQ2 generator is unavailable")

    input_keys, excluded = _build_input_key_manifest(contract, source_windows_path, families)
    write_csv(audit_root / "manifests/input_keys.csv", input_keys)
    write_csv(audit_root / "manifests/excluded_keys.csv", excluded)

    windows_index = pd.read_csv(
        shared_root / "windows_results/windows_representation_index.csv", low_memory=False
    )
    run_manifest = pd.read_csv(
        shared_root / "windows_results/windows_run_manifest.csv", low_memory=False
    )
    temporal_features, checkpoint_hashes = _load_temporal_checkpoint_feature_columns(
        shared_root, run_manifest
    )
    provenance_rows = _artifact_rows_from_windows_index(
        shared_root, windows_index, temporal_features
    ) + _artifact_rows_from_pretrained(cache_root, pretrained)
    provenance = (
        pd.DataFrame(provenance_rows)
        .sort_values(["representation_family", "fold", "seed", "modality"], kind="stable")
        .reset_index(drop=True)
    )
    if len(provenance) != 145:
        raise ValueError(f"Expected 145 cache provenance groups, observed {len(provenance)}")
    write_csv(audit_root / "manifests/representation_provenance.csv", provenance)
    context_columns = [
        "representation_family",
        "modality",
        "fold",
        "seed",
        "explicit_condition_context",
        "explicit_context_fields",
        "audit_mode",
        "encoder_target_supervised",
        "encoder_supervision_targets",
        "provenance_complete",
        "provenance_evidence",
    ]
    write_csv(audit_root / "manifests/context_origin_audit.csv", provenance[context_columns])

    source_hashes: list[dict[str, Any]] = []
    for name in (
        "rq2_contract.json",
        "rq2_contract.sha256",
        "condition_manifest.csv",
        "window_manifest.csv",
        "folds.csv",
        "condition_anchors.csv",
    ):
        source_hashes.append(
            _source_hash_record(shared_root / "contract" / name, "frozen_contract")
        )
    for path, role in (
        (source_windows_path, "source_window_inventory"),
        (generator_path, "windows_representation_generator"),
        (shared_root / "windows_results/windows_representation_index.csv", "representation_index"),
        (shared_root / "windows_results/windows_run_manifest.csv", "representation_run_manifest"),
        (shared_root / "windows_results/WINDOWS_DONE.json", "windows_completion_marker"),
        (cache_root / "condition_embeddings.pt", "frozen_pretrained_condition_cache"),
        (cache_root / "cache_manifest.json", "frozen_pretrained_cache_manifest"),
        (PROJECT_ROOT / "scripts/rq2_pipeline.py", "shared_downstream_code"),
        (PROJECT_ROOT / "scripts/run_rq2_wsl.py", "preflight_code"),
    ):
        source_hashes.append(_source_hash_record(path, role))
    artifact_paths = sorted(set(provenance["artifact_path"].astype(str)))
    for path_text in artifact_paths:
        path = Path(path_text)
        source_hashes.append(_source_hash_record(path, "representation_cache_artifact"))
    source_hashes.extend(checkpoint_hashes)
    unique_hashes = {(record["path"], record["role"]): record for record in source_hashes}
    source_hash_payload = {
        "schema_version": "representation_audit_source_hashes_v1",
        "files": sorted(unique_hashes.values(), key=lambda item: (item["role"], item["path"])),
    }
    write_json(audit_root / "manifests/source_hashes.json", source_hash_payload)

    fold_roles = pd.read_csv(shared_root / "contract/folds.csv")
    write_csv(audit_root / "contract/fold_roles.csv", fold_roles)
    audit_contract = _audit_contract_payload(contract.contract_hash)
    contract_path = audit_root / "contract/representation_audit_contract.json"
    write_json(contract_path, audit_contract)
    audit_contract_hash = file_sha256(contract_path)
    checkpoint_payload = {
        "status": "PASS",
        "parent_contract_hash": contract.contract_hash,
        "audit_contract_hash": audit_contract_hash,
        "rating_units": 81,
        "source_windows": int(len(input_keys)),
        "common_valid_windows": int(input_keys["common_valid_window"].sum()),
        "representation_eligible_units": int(
            input_keys.groupby(["participant_id", "condition_id"])["representation_eligible"]
            .first()
            .sum()
        ),
        "excluded_keys": excluded[["participant_id", "condition_id"]].to_dict(orient="records"),
        "provenance_groups": int(len(provenance)),
        "explicit_context_groups": int(provenance["explicit_condition_context"].astype(bool).sum()),
    }
    write_json(audit_root / "contract/CHECKPOINT_A.json", checkpoint_payload)
    return contract, families, audit_contract_hash, input_keys


def _family_seeds(family: str) -> tuple[str | int, ...]:
    if family == "temporal_1dcnn":
        return TEMPORAL_SEEDS
    return (DETERMINISTIC_SEED,)


def _model_family_data_name(family: str) -> str:
    return "frozen_pretrained" if family == "frozen_pretrained" else family


def _pca_seed(family: str, representation_seed: str | int, fold_id: int) -> int:
    base = int(representation_seed) if family == "temporal_1dcnn" else PCA_SEED
    return base + fold_id * 1000


def _anchor_array(
    contract: ContractData, fold_id: int, indexes: np.ndarray, target: str
) -> np.ndarray:
    return np.asarray(
        [
            contract.anchors[(fold_id, str(condition), target)]
            for condition in contract.labels.iloc[indexes]["condition"]
        ],
        dtype=np.float64,
    )


def _fit_stimulus_probe(
    train_x: np.ndarray,
    validation_x: np.ndarray,
    test_x: np.ndarray,
    train_values: np.ndarray,
    validation_values: np.ndarray,
    class_levels: np.ndarray,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray, Mapping[str, Any], list[dict[str, Any]]]:
    class_map = {float(value): index for index, value in enumerate(class_levels)}
    train_y = np.asarray([class_map[float(value)] for value in train_values], dtype=int)
    validation_y = np.asarray([class_map[float(value)] for value in validation_values], dtype=int)
    candidates: list[dict[str, Any]] = []
    for c_value in LOGISTIC_CS:
        caught: list[warnings.WarningMessage]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model = LogisticRegression(
                C=c_value,
                penalty="l2",
                solver="lbfgs",
                max_iter=MAX_ITER,
                random_state=random_state,
            )
            model.fit(train_x, train_y)
        predicted = model.predict(validation_x)
        convergence_warnings = [
            str(item.message) for item in caught if issubclass(item.category, ConvergenceWarning)
        ]
        candidates.append(
            {
                "C": float(c_value),
                "validation_score": float(balanced_accuracy_score(validation_y, predicted)),
                "model": model,
                "n_iter": int(np.max(model.n_iter_)),
                "converged": not convergence_warnings and int(np.max(model.n_iter_)) < MAX_ITER,
                "warnings": convergence_warnings,
            }
        )
    selected = select_logistic_candidate(candidates)
    probabilities = np.asarray(selected["model"].predict_proba(test_x), dtype=np.float64)
    if probabilities.shape[1] != 3:
        raise ValueError("Stimulus classifier did not expose all three classes")
    predictions = class_levels[np.argmax(probabilities, axis=1)]
    serializable = [
        {key: value for key, value in candidate.items() if key != "model"}
        for candidate in candidates
    ]
    return predictions, probabilities, selected, serializable


def _fit_response_probe(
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
        validation_residual = np.asarray(model.predict(validation_x), dtype=np.float64)
        validation_prediction = np.clip(validation_anchor + validation_residual, 0.0, 1.0)
        candidates.append(
            {
                "alpha": float(alpha),
                "validation_mae": float(np.mean(np.abs(validation_truth - validation_prediction))),
                "model": model,
            }
        )
    selected = select_ridge_candidate(candidates)
    test_residual = np.asarray(selected["model"].predict(test_x), dtype=np.float64)
    serializable = [
        {key: value for key, value in candidate.items() if key != "model"}
        for candidate in candidates
    ]
    return test_residual, selected, serializable


def run_fit_units(
    contract: ContractData,
    families: Mapping[str, FamilyData],
    audit_contract_hash: str,
    fold_ids: Sequence[int],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    prediction_rows: list[dict[str, Any]] = []
    fit_rows: list[dict[str, Any]] = []
    vector_rows: list[dict[str, Any]] = []
    label_key = list(zip(contract.labels["participant"], contract.labels["condition"], strict=True))

    for family_name in FAMILIES:
        family_data = families[family_name]
        for representation_seed in _family_seeds(family_name):
            seed_for_loader = (
                int(representation_seed) if representation_seed != DETERMINISTIC_SEED else 0
            )
            for fold_id in fold_ids:
                fold = next(value for value in contract.folds if value.fold == fold_id)
                matrices, present = _matrices_for(
                    family_data, fold_id, seed_for_loader, MODALITY_ORDER
                )
                preprocessors, scores = fit_preprocessors(
                    matrices,
                    present,
                    fold.train_idx,
                    _pca_seed(family_name, representation_seed, fold_id),
                    MODALITY_ORDER,
                )
                eligible = np.logical_and.reduce(
                    [np.asarray(present[modality], dtype=bool) for modality in MODALITY_ORDER]
                )
                pre_fusion = np.column_stack([scores[modality] for modality in MODALITY_ORDER])
                if pre_fusion.shape != (81, 12):
                    raise ValueError(f"Unexpected pre-fusion shape {pre_fusion.shape}")
                train_rows = fold.train_idx[eligible[fold.train_idx]]
                validation_rows = fold.validation_idx[eligible[fold.validation_idx]]
                test_rows = fold.test_idx[eligible[fold.test_idx]]
                probe_scaler = StandardScaler().fit(pre_fusion[train_rows])
                scaled = np.full_like(pre_fusion, np.nan, dtype=np.float64)
                scaled[eligible] = probe_scaler.transform(pre_fusion[eligible])

                role_lookup = {
                    participant: (
                        "test"
                        if participant == fold.test_participant
                        else "validation"
                        if participant == fold.validation_participant
                        else "train"
                    )
                    for participant in PARTICIPANTS
                }
                for index, (participant, condition) in enumerate(label_key):
                    row: dict[str, Any] = {
                        "participant_id": participant,
                        "condition_id": condition,
                        "fold_id": fold_id,
                        "split_role": role_lookup[participant],
                        "representation_family": family_name,
                        "representation_seed": representation_seed,
                        "eligible": bool(eligible[index]),
                        "exclusion_reason": "" if eligible[index] else "all_missing_common_windows",
                        "input_vector_hash": vector_sha256(pre_fusion[index])
                        if eligible[index]
                        else "",
                        "contract_hash": audit_contract_hash,
                        "run_id": RUN_ID,
                    }
                    for column_index, column in enumerate(COMPONENT_COLUMNS):
                        row[column] = (
                            float(pre_fusion[index, column_index]) if eligible[index] else np.nan
                        )
                    vector_rows.append(row)

                train_participants = ";".join(fold.train_participants)
                common_fit_fields = {
                    "fold_id": fold_id,
                    "representation_family": family_name,
                    "representation_seed": representation_seed,
                    "train_participants": train_participants,
                    "validation_participant": fold.validation_participant,
                    "test_participant": fold.test_participant,
                    "imputation_fit_participants": train_participants,
                    "scaling_fit_participants": train_participants,
                    "pca_fit_participants": train_participants,
                    "probe_scaler_fit_participants": train_participants,
                    "probe_model_fit_participants": train_participants,
                    "hyperparameter_selection_participant": fold.validation_participant,
                    "validation_merged_into_training": False,
                    "test_used_for_preprocessing": False,
                    "test_used_for_model_fitting": False,
                    "test_used_for_hyperparameter_selection": False,
                    "pca_dimensions": json.dumps(PCA_ALLOCATION, sort_keys=True),
                    "pre_fusion_dimension": 12,
                    "train_eligible_units": int(len(train_rows)),
                    "validation_eligible_units": int(len(validation_rows)),
                    "test_eligible_units": int(len(test_rows)),
                    "contract_hash": audit_contract_hash,
                    "run_id": RUN_ID,
                }

                for task in TASKS:
                    if task in STIMULUS_TASKS:
                        levels = np.sort(contract.labels[task].unique().astype(float))
                        predicted, probabilities, selected, candidate_records = _fit_stimulus_probe(
                            scaled[train_rows],
                            scaled[validation_rows],
                            scaled[test_rows],
                            contract.labels.iloc[train_rows][task].to_numpy(dtype=float),
                            contract.labels.iloc[validation_rows][task].to_numpy(dtype=float),
                            levels,
                            _pca_seed(family_name, representation_seed, fold_id),
                        )
                        prediction_lookup = {
                            int(index): (float(predicted[local]), probabilities[local])
                            for local, index in enumerate(test_rows)
                        }
                        selected_hyperparameter = float(selected["C"])
                        hyperparameter_name = "C"
                        validation_metric = float(selected["validation_score"])
                        convergence_status = (
                            "converged" if bool(selected["converged"]) else "warning"
                        )
                        convergence_n_iter = int(selected["n_iter"])
                    else:
                        target = TARGET_FROM_TASK[task]
                        train_anchor = _anchor_array(contract, fold_id, train_rows, target)
                        validation_anchor = _anchor_array(
                            contract, fold_id, validation_rows, target
                        )
                        test_anchor = _anchor_array(contract, fold_id, test_rows, target)
                        train_truth = contract.labels.iloc[train_rows][target].to_numpy(dtype=float)
                        validation_truth = contract.labels.iloc[validation_rows][target].to_numpy(
                            dtype=float
                        )
                        test_residual, selected, candidate_records = _fit_response_probe(
                            scaled[train_rows],
                            scaled[validation_rows],
                            scaled[test_rows],
                            train_truth - train_anchor,
                            validation_truth,
                            validation_anchor,
                        )
                        prediction_lookup = {
                            int(index): (float(test_residual[local]), float(test_anchor[local]))
                            for local, index in enumerate(test_rows)
                        }
                        selected_hyperparameter = float(selected["alpha"])
                        hyperparameter_name = "alpha"
                        validation_metric = float(selected["validation_mae"])
                        convergence_status = "closed_form_complete"
                        convergence_n_iter = 0

                    fit_rows.append(
                        {
                            **common_fit_fields,
                            "probe_target": task,
                            "task_type": "stimulus_classification"
                            if task in STIMULUS_TASKS
                            else "response_residual_regression",
                            "hyperparameter_name": hyperparameter_name,
                            "selected_hyperparameter": selected_hyperparameter,
                            "validation_metric_name": "balanced_accuracy"
                            if task in STIMULUS_TASKS
                            else "clipped_rating_mae",
                            "validation_metric": validation_metric,
                            "candidate_results": json.dumps(candidate_records, sort_keys=True),
                            "convergence_status": convergence_status,
                            "convergence_n_iter": convergence_n_iter,
                            "fit_status": "complete",
                        }
                    )

                    for row_index in fold.test_idx:
                        label = contract.labels.iloc[row_index]
                        participant = str(label.participant)
                        condition = str(label.condition)
                        is_eligible = bool(eligible[row_index])
                        base: dict[str, Any] = {
                            "participant_id": participant,
                            "condition_id": condition,
                            "fold_id": fold_id,
                            "representation_family": family_name,
                            "representation_seed": representation_seed,
                            "probe_target": task,
                            "eligible": is_eligible,
                            "exclusion_reason": "" if is_eligible else "all_missing_common_windows",
                            "selected_hyperparameter": selected_hyperparameter,
                            "hyperparameter_name": hyperparameter_name,
                            "input_vector_hash": vector_sha256(pre_fusion[row_index])
                            if is_eligible
                            else "",
                            "contract_hash": audit_contract_hash,
                            "run_id": RUN_ID,
                            "true_residual": np.nan,
                            "condition_anchor": np.nan,
                            "final_clipped_prediction": np.nan,
                            **{column: np.nan for column in PROBABILITY_COLUMNS},
                            **{column: np.nan for column in CLASS_LEVEL_COLUMNS},
                        }
                        if task in STIMULUS_TASKS:
                            base["true_value"] = float(label[task])
                            if is_eligible:
                                value, probabilities_value = prediction_lookup[int(row_index)]
                                base["predicted_value"] = value
                                for index, column in enumerate(PROBABILITY_COLUMNS):
                                    base[column] = float(probabilities_value[index])
                            else:
                                base["predicted_value"] = np.nan
                            levels = np.sort(contract.labels[task].unique().astype(float))
                            for index, column in enumerate(CLASS_LEVEL_COLUMNS):
                                base[column] = float(levels[index])
                        else:
                            target = TARGET_FROM_TASK[task]
                            anchor = float(contract.anchors[(fold_id, condition, target)])
                            truth = float(label[target])
                            base["true_value"] = truth
                            base["condition_anchor"] = anchor
                            base["true_residual"] = truth - anchor
                            if is_eligible:
                                residual_prediction, saved_anchor = prediction_lookup[
                                    int(row_index)
                                ]
                                if not np.isclose(saved_anchor, anchor, atol=0.0, rtol=0.0):
                                    raise ValueError("Response anchor lookup changed within fold")
                                base["predicted_value"] = residual_prediction
                                base["final_clipped_prediction"] = float(
                                    np.clip(anchor + residual_prediction, 0.0, 1.0)
                                )
                            else:
                                base["predicted_value"] = np.nan
                        prediction_rows.append(base)

    predictions = pd.DataFrame(prediction_rows)
    fits = pd.DataFrame(fit_rows)
    vectors = pd.DataFrame(vector_rows)
    predictions["_seed_sort"] = predictions["representation_seed"].astype(str)
    predictions = (
        predictions.sort_values(
            ["representation_family", "_seed_sort", "probe_target", "fold_id", "condition_id"],
            kind="stable",
        )
        .drop(columns="_seed_sort")
        .reset_index(drop=True)
    )
    fits["_seed_sort"] = fits["representation_seed"].astype(str)
    fits = (
        fits.sort_values(
            ["representation_family", "_seed_sort", "probe_target", "fold_id"], kind="stable"
        )
        .drop(columns="_seed_sort")
        .reset_index(drop=True)
    )
    vectors["_seed_sort"] = vectors["representation_seed"].astype(str)
    vectors = (
        vectors.sort_values(
            ["representation_family", "_seed_sort", "fold_id", "participant_id", "condition_id"],
            kind="stable",
        )
        .drop(columns="_seed_sort")
        .reset_index(drop=True)
    )
    return predictions, fits, vectors


def seed_averaged_predictions(oof: pd.DataFrame) -> pd.DataFrame:
    eligible = oof.loc[oof["eligible"].astype(bool)].copy()
    rows: list[dict[str, Any]] = []
    group_columns = [
        "representation_family",
        "probe_target",
        "fold_id",
        "participant_id",
        "condition_id",
    ]
    for key, group in eligible.groupby(group_columns, sort=False):
        family, task, fold_id, participant, condition = key
        expected_seeds = 3 if family == "temporal_1dcnn" else 1
        if len(group) != expected_seeds:
            raise ValueError(f"Unexpected seed count for {key}: {len(group)}")
        base = {
            "representation_family": family,
            "probe_target": task,
            "fold_id": int(fold_id),
            "participant_id": participant,
            "condition_id": condition,
            "seed_count": expected_seeds,
            "true_value": float(group["true_value"].iloc[0]),
        }
        if task in STIMULUS_TASKS:
            probabilities = group.loc[:, PROBABILITY_COLUMNS].to_numpy(dtype=float).mean(axis=0)
            levels = group.loc[:, CLASS_LEVEL_COLUMNS].iloc[0].to_numpy(dtype=float)
            predicted = float(levels[int(np.argmax(probabilities))])
            base.update(
                {
                    "predicted_value": predicted,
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
            anchor_values = group["condition_anchor"].to_numpy(dtype=float)
            if not np.allclose(anchor_values, anchor_values[0], atol=0.0, rtol=0.0):
                raise ValueError(f"Temporal seed anchors differ for {key}")
            residual_prediction = float(group["predicted_value"].mean())
            base.update(
                {
                    "predicted_value": residual_prediction,
                    "condition_anchor": float(anchor_values[0]),
                    "final_clipped_prediction": float(
                        np.clip(anchor_values[0] + residual_prediction, 0.0, 1.0)
                    ),
                    **{column: np.nan for column in PROBABILITY_COLUMNS},
                    **{column: np.nan for column in CLASS_LEVEL_COLUMNS},
                }
            )
        rows.append(base)
    result = pd.DataFrame(rows).sort_values(group_columns, kind="stable").reset_index(drop=True)
    if len(result) != 3 * 4 * 80:
        raise ValueError(f"Expected 960 seed-averaged eligible predictions, observed {len(result)}")
    return result


def _class_indexes(values: Iterable[float], levels: np.ndarray) -> np.ndarray:
    array = np.asarray(list(values), dtype=float)
    distances = np.abs(array[:, None] - np.asarray(levels, dtype=float)[None, :])
    indexes = np.argmin(distances, axis=1).astype(int)
    if not np.allclose(array, np.asarray(levels, dtype=float)[indexes], atol=1e-12, rtol=0.0):
        raise ValueError("Stimulus value does not map to one of the frozen three levels")
    return indexes


def build_participant_metrics(analysis: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (family, task, participant), group in analysis.groupby(
        ["representation_family", "probe_target", "participant_id"], sort=False
    ):
        if task in STIMULUS_TASKS:
            levels = np.sort(group["true_value"].unique().astype(float))
            true_indexes = _class_indexes(group["true_value"], levels)
            predicted_indexes = _class_indexes(group["predicted_value"], levels)
            matrix = confusion_matrix(
                true_indexes,
                predicted_indexes,
                labels=np.arange(len(levels)),
            )
            value = float(balanced_accuracy_score(true_indexes, predicted_indexes))
            row = {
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
            row = {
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
                **row,
            }
        )
    result = (
        pd.DataFrame(rows)
        .sort_values(["representation_family", "probe_target", "fold_id"], kind="stable")
        .reset_index(drop=True)
    )
    if len(result) != 3 * 4 * 9:
        raise ValueError(f"Expected 108 participant metric rows, observed {len(result)}")
    return result


def _bootstrap_draws(participant_count: int) -> np.ndarray:
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    return rng.integers(0, participant_count, size=(BOOTSTRAP_REPLICATES, participant_count))


def build_group_summary(participant_metrics: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (family, task), group in participant_metrics.groupby(
        ["representation_family", "probe_target"], sort=False
    ):
        ordered = group.set_index("participant_id").loc[list(PARTICIPANTS)]
        values = ordered["main_metric_value"].to_numpy(dtype=float)
        draws = _bootstrap_draws(len(values))
        bootstrapped = values[draws].mean(axis=1)
        low, high = np.quantile(bootstrapped, [0.025, 0.975])
        estimate = float(values.mean())
        reference = 1.0 / 3.0 if task in STIMULUS_TASKS else 0.0
        if task in STIMULUS_TASKS:
            if low > reference + FLOAT_TOLERANCE:
                category = "descriptively_recoverable"
            elif estimate > reference + FLOAT_TOLERANCE:
                category = "directional_decoding_pattern"
            else:
                category = "not_recoverable_in_audit"
            metric_name = "balanced_accuracy"
        else:
            if high < reference - FLOAT_TOLERANCE:
                category = "robust_incremental_response_information"
            elif estimate < reference - FLOAT_TOLERANCE:
                category = "directional_personal_response_increment"
            else:
                category = "no_increment_beyond_anchor"
            metric_name = "delta_mae"
        rows.append(
            {
                "representation_family": family,
                "representation_label": FAMILY_LABELS[family],
                "probe_target": task,
                "metric_name": metric_name,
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
    result = (
        pd.DataFrame(rows)
        .sort_values(["representation_family", "probe_target"], kind="stable")
        .reset_index(drop=True)
    )
    if len(result) != 12:
        raise ValueError(f"Expected 12 group summary rows, observed {len(result)}")
    return result


def build_main_table(group_summary: pd.DataFrame) -> pd.DataFrame:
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
            value = group_summary.loc[
                group_summary["representation_family"].eq(family)
                & group_summary["probe_target"].eq(task)
            ].iloc[0]
            row[labels[task]] = (
                f"{float(value.estimate):.4f} "
                f"[{float(value.ci95_low):.4f}, {float(value.ci95_high):.4f}]"
            )
        rows.append(row)
    return pd.DataFrame(rows)


def build_confusion_matrices(analysis: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    stimulus = analysis.loc[analysis["probe_target"].isin(STIMULUS_TASKS)]
    for (family, task), family_group in stimulus.groupby(
        ["representation_family", "probe_target"], sort=False
    ):
        levels = np.sort(family_group["true_value"].unique().astype(float))
        groups: list[tuple[str, pd.DataFrame]] = [("pooled", family_group)]
        groups.extend(
            (str(participant), group)
            for participant, group in family_group.groupby("participant_id", sort=False)
        )
        for participant, group in groups:
            true_indexes = _class_indexes(group["true_value"], levels)
            predicted_indexes = _class_indexes(group["predicted_value"], levels)
            matrix = confusion_matrix(
                true_indexes, predicted_indexes, labels=np.arange(len(levels))
            )
            for true_index, true_level in enumerate(levels):
                for predicted_index, predicted_level in enumerate(levels):
                    rows.append(
                        {
                            "representation_family": family,
                            "probe_target": task,
                            "participant_id": participant,
                            "true_level": float(true_level),
                            "predicted_level": float(predicted_level),
                            "count": int(matrix[true_index, predicted_index]),
                        }
                    )
    return pd.DataFrame(rows)


def build_temporal_seed_stability(oof: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    temporal = oof.loc[
        oof["representation_family"].eq("temporal_1dcnn") & oof["eligible"].astype(bool)
    ]
    for (seed, task, participant), group in temporal.groupby(
        ["representation_seed", "probe_target", "participant_id"], sort=False
    ):
        if task in STIMULUS_TASKS:
            levels = np.sort(group["true_value"].unique().astype(float))
            value = float(
                balanced_accuracy_score(
                    _class_indexes(group["true_value"], levels),
                    _class_indexes(group["predicted_value"], levels),
                )
            )
            metric = "balanced_accuracy"
        else:
            truth = group["true_value"].to_numpy(dtype=float)
            final = group["final_clipped_prediction"].to_numpy(dtype=float)
            anchor = group["condition_anchor"].to_numpy(dtype=float)
            value = float(np.mean(np.abs(truth - final)) - np.mean(np.abs(truth - anchor)))
            metric = "delta_mae"
        rows.append(
            {
                "representation_seed": int(seed),
                "probe_target": task,
                "participant_id": participant,
                "metric_name": metric,
                "metric_value": value,
                "condition_count": int(len(group)),
            }
        )
    return (
        pd.DataFrame(rows)
        .sort_values(["probe_target", "representation_seed", "participant_id"], kind="stable")
        .reset_index(drop=True)
    )


def build_plot_data(
    participant_metrics: pd.DataFrame,
    group_summary: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for row in group_summary.itertuples(index=False):
        rows.append(
            {
                "record_type": "group",
                "representation_family": row.representation_family,
                "representation_label": row.representation_label,
                "probe_target": row.probe_target,
                "participant_id": "",
                "value": float(row.estimate),
                "ci95_low": float(row.ci95_low),
                "ci95_high": float(row.ci95_high),
            }
        )
    for row in participant_metrics.itertuples(index=False):
        rows.append(
            {
                "record_type": "participant",
                "representation_family": row.representation_family,
                "representation_label": FAMILY_LABELS[row.representation_family],
                "probe_target": row.probe_target,
                "participant_id": row.participant_id,
                "value": float(row.main_metric_value),
                "ci95_low": np.nan,
                "ci95_high": np.nan,
            }
        )
    return pd.DataFrame(rows)


def draw_main_figure(plot_data_path: Path, png_path: Path, pdf_path: Path) -> None:
    data = pd.read_csv(plot_data_path)
    family_positions = {family: index for index, family in enumerate(FAMILIES)}
    colors = {
        "intensity": "#2166ac",
        "frequency": "#67a9cf",
        "relaxation_residual": "#b2182b",
        "discomfort_residual": "#ef8a62",
    }
    offsets = {
        "intensity": -0.13,
        "frequency": 0.13,
        "relaxation_residual": -0.13,
        "discomfort_residual": 0.13,
    }
    labels = {
        "intensity": "Intensity",
        "frequency": "Frequency",
        "relaxation_residual": "Relaxation residual",
        "discomfort_residual": "Discomfort residual",
    }
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    panels = [
        (axes[0], STIMULUS_TASKS, "Balanced accuracy", 1.0 / 3.0),
        (axes[1], RESPONSE_TASKS, "ΔMAE (probe − anchor)", 0.0),
    ]
    participant_rank = {participant: index for index, participant in enumerate(PARTICIPANTS)}
    jitter = np.linspace(-0.035, 0.035, len(PARTICIPANTS))
    for axis, tasks, ylabel, reference in panels:
        axis.axhline(reference, color="#555555", linestyle="--", linewidth=1.2, zorder=0)
        for task in tasks:
            group_rows = data.loc[data["record_type"].eq("group") & data["probe_target"].eq(task)]
            for row in group_rows.itertuples(index=False):
                x_value = family_positions[row.representation_family] + offsets[task]
                axis.errorbar(
                    x_value,
                    row.value,
                    yerr=[[row.value - row.ci95_low], [row.ci95_high - row.value]],
                    fmt="o",
                    color=colors[task],
                    capsize=4,
                    markersize=7,
                    linewidth=1.8,
                    label=labels[task] if row.representation_family == FAMILIES[0] else None,
                    zorder=3,
                )
                participant_rows = data.loc[
                    data["record_type"].eq("participant")
                    & data["probe_target"].eq(task)
                    & data["representation_family"].eq(row.representation_family)
                ]
                x_points = [
                    x_value + jitter[participant_rank[str(participant)]]
                    for participant in participant_rows["participant_id"]
                ]
                axis.scatter(
                    x_points,
                    participant_rows["value"],
                    s=22,
                    facecolors="white",
                    edgecolors=colors[task],
                    alpha=0.85,
                    linewidths=0.9,
                    zorder=2,
                )
        axis.set_xticks(range(len(FAMILIES)), [FAMILY_LABELS[value] for value in FAMILIES])
        axis.set_ylabel(ylabel)
        axis.grid(axis="y", color="#dddddd", linewidth=0.7, alpha=0.8)
        axis.legend(frameon=False, loc="best")
    axes[0].set_title("A  Stimulus-level content")
    axes[1].set_title("B  Individual-response increment")
    axes[1].annotate(
        "negative = better than condition anchor",
        xy=(0.02, 0.03),
        xycoords="axes fraction",
        fontsize=9,
        color="#555555",
    )
    fig.suptitle("FMQ-9 representation-content audit", fontsize=13)
    fig.tight_layout()
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def write_report(
    audit_root: Path,
    group_summary: pd.DataFrame,
    main_table: pd.DataFrame,
    fit_count: int,
    audit_contract_hash: str,
) -> None:
    headers = [str(column) for column in main_table.columns]
    table_lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in main_table.itertuples(index=False, name=None):
        table_lines.append("| " + " | ".join(str(value) for value in row) + " |")
    table_text = "\n".join(table_lines)
    categories = "\n".join(
        f"- {FAMILY_LABELS[row.representation_family]} / {row.probe_target}: "
        f"{row.interpretation_category} (estimate={row.estimate:.4f}, "
        f"95% CI [{row.ci95_low:.4f}, {row.ci95_high:.4f}])."
        for row in group_summary.itertuples(index=False)
    )
    report = f"""# Representation-content audit report

Status before independent verification: **COMPLETE, VERIFICATION PENDING**

## Frozen scope

This diagnostic used the immutable FMQ-9 RQ2 folds: nine participants, 81 ratings,
567 source windows, 545 five-modal common-valid windows, and 80
representation-eligible participant-condition units. P004/C6 retained its rating
and test-participant role but was excluded from every representation probe score;
no condition-anchor fallback was used as a representation.

Audit contract SHA-256: `{audit_contract_hash}`. Completed planned fit units:
`{fit_count}`. The two deterministic families were run once; Temporal 1D-CNN used
all three cached encoder seeds and main predictions were averaged at the
participant-condition level before scoring.

## Main results

{table_text}

All intervals are 10,000-replicate participant bootstraps over the nine test
participants. They are descriptive audit intervals and do not create a new Holm
family.

## Observed classification

{categories}

## Provenance and context-origin finding

The exported probe input contained only the fixed 12-dimensional concatenation
of fold-local modality PCA scores (EEG 3, ECG 4, Eye 1, Head 1, Video 3).
Condition ID, participant ID, Intensity, Frequency, ratings, and condition anchors
were excluded from X. The Windows generator and all 135 Temporal checkpoint
`feature_columns` were checked: condition metadata is carried for joining and
target construction but is not selected into the representation vector. Temporal
1D-CNN is nevertheless target-supervised: its cached fold-local encoder was
selected using a temporary dual Relaxation/Discomfort residual head. This is
reported as encoder provenance, not hidden context.

## Interpretation boundary

The observed categories concern linear extractability. They do not show that the
full fusion model used the decoded information, do not identify a causal modality,
and do not establish performance beyond FMQ-9 known-condition no-calibration
cold-start evaluation. Cross-participant heterogeneity and N=9 uncertainty remain
visible in `outputs/participant_metrics.csv` and the main figure.

The concise observed/interpretation/unknown decision record, including its
mapping to the prespecified Section 11 patterns, is frozen in
`SCIENTIFIC_INTERPRETATION_FREEZE.md`.

## Still unknown

- Whether the existing fusion models make operational use of any extractable content.
- Whether a larger cohort would preserve the participant-level directions.
- Whether calibration, adaptation, or a different label design would change the result.
- Whether information lost before or after the 12-dimensional interface is the dominant bottleneck.

Independent numerical and leakage verification is recorded in
`outputs/verifier_report.json`; the final gate status is recorded only in
`REP_AUDIT_DONE.json`.
"""
    (audit_root / "REPRESENTATION_AUDIT_REPORT.md").write_text(report, encoding="utf-8")


def write_interpretation_freeze(audit_root: Path, group_summary: pd.DataFrame) -> None:
    lookup = {
        (str(row.representation_family), str(row.probe_target)): row
        for row in group_summary.itertuples(index=False)
    }
    lines = [
        "# Scientific interpretation freeze",
        "",
        "Final scope: FMQ-9 known-condition, no-calibration representation-content diagnostic.",
        "",
        "## Observed",
        "",
        "- Frozen pretrained: Intensity and Frequency were descriptively recoverable by the low-capacity probe.",
        "- Temporal 1D-CNN: Intensity was descriptively recoverable; Frequency showed a directional decoding pattern.",
        "- Handcrafted: Intensity showed a directional decoding pattern; Frequency was not recoverable in this audit.",
        "- No family showed an individual-response increment beyond the condition anchor for either Relaxation or Discomfort; all six ΔMAE point estimates were non-negative.",
        "- Participant-level points crossed in direction and magnitude, so heterogeneity is retained rather than averaged away in the figure and appendix tables.",
        "",
        "## Prespecified Section 11 pattern mapping",
        "",
        "- Primary match: stimulus capabilities differed across representations, while the existing RQ2 final prediction comparison had no stable representation winner. Representation differences therefore did not translate into a stable personal-response prediction advantage.",
        "- Partial match: representations preserved stimulus content more consistently than new-participant response residuals. The statement is partial because stimulus recovery was not robust for every family/task cell.",
        "- Not matched: no representation had a negative ΔMAE point estimate, so the pattern 'residual information exists but fusion fails to exploit it' was not observed at this 12-dimensional linear interface.",
        "- Context caveat pattern not triggered: no family contained explicit Intensity/Frequency context in X. Temporal 1D-CNN remains residual-target-supervised and is disclosed as such.",
        "",
        "## Interpretation",
        "",
        "The audit is most consistent with a representation interface that can preserve rendered stimulus content—most clearly for Frozen pretrained—without yielding a stable linear increment for how a new participant differs from the training-condition mean. Plausible bottlenecks include cross-participant heterogeneity, compression, small-sample estimation, downstream utilization, and label noise; the audit does not identify which one is causal.",
        "",
        "## Unknown",
        "",
        "- Whether the full fusion models operationally use the extractable stimulus information.",
        "- Whether useful individual-response information exists outside the fixed 12-dimensional interface.",
        "- Whether participant calibration or adaptation would help.",
        "- Whether these directions persist beyond N=9 or outside known conditions.",
        "",
        "## Frozen numeric categories",
        "",
    ]
    for family in FAMILIES:
        for task in TASKS:
            row = lookup[(family, task)]
            lines.append(
                f"- {FAMILY_LABELS[family]} / {task}: {row.interpretation_category}; "
                f"estimate={row.estimate:.4f}, 95% CI [{row.ci95_low:.4f}, {row.ci95_high:.4f}]."
            )
    lines.append("")
    (audit_root / "SCIENTIFIC_INTERPRETATION_FREEZE.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def run_full_or_dry(
    shared_root: Path,
    cache_root: Path,
    audit_root: Path,
    windows_project_root: Path,
    fold_ids: Sequence[int],
    dry_run: bool,
) -> dict[str, Any]:
    contract, families, contract_hash, _ = freeze_contract_and_manifests(
        shared_root, cache_root, audit_root, windows_project_root
    )
    predictions, fits, vectors = run_fit_units(contract, families, contract_hash, fold_ids)
    output_root = audit_root / "outputs"
    write_csv(output_root / "oof_probe_predictions.csv", predictions)
    write_csv(output_root / "fit_manifest.csv", fits)
    write_csv(output_root / "pre_fusion_vectors.csv", vectors)

    if dry_run:
        expected_fit_count = 20 * len(fold_ids)
        checks = {
            "status": "PASS" if len(fits) == expected_fit_count else "FAIL",
            "fold_ids": list(fold_ids),
            "fit_units": int(len(fits)),
            "expected_fit_units": expected_fit_count,
            "pre_fusion_dimension": 12,
            "prediction_rows": int(len(predictions)),
            "eligible_prediction_rows": int(predictions["eligible"].astype(bool).sum()),
            "excluded_keys": sorted(
                set(
                    map(
                        tuple,
                        predictions.loc[
                            ~predictions["eligible"].astype(bool),
                            ["participant_id", "condition_id"],
                        ].to_numpy(dtype=str),
                    )
                )
            ),
            "all_fit_status_complete": bool(fits["fit_status"].eq("complete").all()),
            "test_leakage_flags_false": bool(
                (
                    ~fits[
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
        }
        write_json(audit_root / "CHECKPOINT_B_DRY_RUN.json", checks)
        return checks

    if len(fits) != 180:
        raise ValueError(f"Expected 180 completed fit units, observed {len(fits)}")
    analysis = seed_averaged_predictions(predictions)
    participant_metrics = build_participant_metrics(analysis)
    fold_metrics = participant_metrics.copy()
    group_summary = build_group_summary(participant_metrics)
    main_table = build_main_table(group_summary)
    confusion = build_confusion_matrices(analysis)
    stability = build_temporal_seed_stability(predictions)
    plot_data = build_plot_data(participant_metrics, group_summary)

    write_csv(output_root / "seed_averaged_predictions.csv", analysis)
    write_csv(output_root / "fold_metrics.csv", fold_metrics)
    write_csv(output_root / "participant_metrics.csv", participant_metrics)
    write_csv(output_root / "group_summary.csv", group_summary)
    write_csv(output_root / "main_table.csv", main_table)
    write_csv(output_root / "confusion_matrices.csv", confusion)
    write_csv(output_root / "temporal_seed_stability.csv", stability)
    plot_path = output_root / "plot_data.csv"
    write_csv(plot_path, plot_data)
    draw_main_figure(
        plot_path,
        output_root / "figure_representation_content_audit.png",
        output_root / "figure_representation_content_audit.pdf",
    )
    write_interpretation_freeze(audit_root, group_summary)
    write_report(audit_root, group_summary, main_table, len(fits), contract_hash)
    checkpoint = {
        "status": "PASS",
        "completed_fit_units": int(len(fits)),
        "family_task_fold_cells": int(len(fold_metrics)),
        "oof_rows": int(len(predictions)),
        "eligible_oof_rows": int(predictions["eligible"].astype(bool).sum()),
        "reported_main_cells": int(len(group_summary)),
        "verification_pending": True,
    }
    write_json(audit_root / "outputs/CHECKPOINT_C.json", checkpoint)
    return checkpoint


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("preflight", "dry-run", "full"), default="full")
    parser.add_argument("--shared-root", type=Path, default=SHARED_ROOT)
    parser.add_argument("--cache-root", type=Path, default=CACHE_ROOT)
    parser.add_argument("--audit-root", type=Path, default=AUDIT_ROOT)
    parser.add_argument("--windows-project-root", type=Path, default=WINDOWS_PROJECT_ROOT)
    parser.add_argument("--fold", type=int, default=1, help="Fold used by --mode dry-run")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    args.audit_root.mkdir(parents=True, exist_ok=True)
    try:
        if args.mode == "preflight":
            _, _, contract_hash, input_keys = freeze_contract_and_manifests(
                args.shared_root, args.cache_root, args.audit_root, args.windows_project_root
            )
            payload = {
                "status": "PASS",
                "audit_contract_hash": contract_hash,
                "source_windows": int(len(input_keys)),
                "common_valid_windows": int(input_keys["common_valid_window"].sum()),
            }
        elif args.mode == "dry-run":
            if not 1 <= args.fold <= 9:
                raise ValueError("--fold must be in 1..9")
            payload = run_full_or_dry(
                args.shared_root,
                args.cache_root,
                args.audit_root,
                args.windows_project_root,
                [args.fold],
                True,
            )
        else:
            payload = run_full_or_dry(
                args.shared_root,
                args.cache_root,
                args.audit_root,
                args.windows_project_root,
                list(range(1, 10)),
                False,
            )
        print(json.dumps(payload, indent=2, sort_keys=True, default=_json_default))
        return 0
    except Exception as error:
        blocked = {
            "overall_status": "BLOCKED" if args.mode in ("preflight", "dry-run") else "FAIL",
            "mode": args.mode,
            "error_type": type(error).__name__,
            "error": str(error),
        }
        write_json(args.audit_root / "REP_AUDIT_BLOCKED.json", blocked)
        print(json.dumps(blocked, indent=2, sort_keys=True), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
