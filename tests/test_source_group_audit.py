from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import sys
import os

import numpy as np
import pandas as pd
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.thesis.run_source_group_audit import (  # noqa: E402
    GROUP_COLUMNS,
    select_logistic,
    select_ridge,
    vector_sha256,
)


A1_ROOT = Path(os.environ.get("MAC_AUDIT_ROOT", PROJECT_ROOT / "artifacts/thesis/rq3"))
AUDIT_ROOT = A1_ROOT / "source_group_audit"


def test_logistic_tie_break_uses_smaller_c() -> None:
    selected = select_logistic(
        [
            {"C": 10.0, "validation_score": 0.75},
            {"C": 0.1, "validation_score": 0.75},
            {"C": 0.01, "validation_score": 0.50},
        ]
    )
    assert selected["C"] == 0.1


def test_ridge_tie_break_uses_larger_alpha() -> None:
    selected = select_ridge(
        [
            {"alpha": 10.0, "validation_mae": 0.12},
            {"alpha": 1000.0, "validation_mae": 0.12},
            {"alpha": 100.0, "validation_mae": 0.15},
        ]
    )
    assert selected["alpha"] == 1000.0


def test_vector_hash_is_canonical_little_endian_float64() -> None:
    values = np.asarray([1.0, -2.5, 3.25], dtype=np.float32)
    expected = sha256(np.asarray(values, dtype="<f8").tobytes()).hexdigest()
    assert vector_sha256(values) == expected


@pytest.mark.external
def test_checkpoint_f_freezes_exact_source_groups_and_inventory() -> None:
    checkpoint = json.loads((AUDIT_ROOT / "contract/CHECKPOINT_F.json").read_text(encoding="utf-8"))
    assert checkpoint["status"] == "PASS"
    assert checkpoint["a1_files_modified"] is False
    assert checkpoint["expected_new_fit_units"] == 720
    assert checkpoint["group_dimensions"] == {
        "physiology": 7,
        "behaviour": 2,
        "video": 3,
        "non_video": 9,
        "full_five": 12,
    }
    expected = pd.read_csv(AUDIT_ROOT / "contract/expected_fit_units.csv")
    assert len(expected) == 720
    assert expected.groupby("input_group").size().to_dict() == {
        "physiology": 180,
        "behaviour": 180,
        "video": 180,
        "non_video": 180,
    }
    assert {name: len(columns) for name, columns in GROUP_COLUMNS.items()} == checkpoint[
        "group_dimensions"
    ]


@pytest.mark.external
def test_checkpoint_g_dry_run_preserves_dimensions_seeds_and_roles() -> None:
    checkpoint = json.loads((AUDIT_ROOT / "CHECKPOINT_G_DRY_RUN.json").read_text(encoding="utf-8"))
    assert checkpoint["status"] == "PASS"
    assert checkpoint["new_fit_units"] == 80
    assert checkpoint["prediction_rows"] == 720
    assert checkpoint["eligible_prediction_rows"] == 640
    assert checkpoint["all_converged"] is True
    assert checkpoint["test_leakage_flags_false"] is True
    assert checkpoint["pca_refit_false"] is True


@pytest.mark.external
def test_checkpoint_h_has_complete_matrix_without_duplicate_oof_keys() -> None:
    checkpoint = json.loads((AUDIT_ROOT / "outputs/CHECKPOINT_H.json").read_text(encoding="utf-8"))
    assert checkpoint["status"] == "PASS"
    assert checkpoint["new_fit_units"] == 720
    assert checkpoint["reused_a1_fit_units"] == 180
    assert checkpoint["matrix_fit_units"] == 900
    assert checkpoint["result_cells"] == 60
    assert checkpoint["matched_contrasts"] == 24
    oof = pd.read_csv(AUDIT_ROOT / "outputs/source_group_oof_predictions.csv")
    keys = [
        "representation_family",
        "representation_seed",
        "input_group",
        "probe_target",
        "fold_id",
        "participant_id",
        "condition_id",
    ]
    assert len(oof) == 8100
    assert int(oof["eligible"].astype(bool).sum()) == 8000
    assert not oof.duplicated(keys).any()


@pytest.mark.external
def test_full_five_rows_retain_a1_input_hashes() -> None:
    a2 = pd.read_csv(AUDIT_ROOT / "outputs/source_group_oof_predictions.csv")
    a1 = pd.read_csv(A1_ROOT / "outputs/oof_probe_predictions.csv")
    a2 = a2.loc[a2["input_group"].eq("full_five")]
    keys = [
        "representation_family",
        "representation_seed",
        "probe_target",
        "fold_id",
        "participant_id",
        "condition_id",
    ]
    left = a2.sort_values(keys, kind="stable").reset_index(drop=True)
    right = a1.sort_values(keys, kind="stable").reset_index(drop=True)
    assert len(left) == len(right) == 1620
    assert (
        left["input_vector_hash"]
        .fillna("<NA>")
        .astype(str)
        .equals(right["input_vector_hash"].fillna("<NA>").astype(str))
    )


@pytest.mark.external
def test_independent_verifier_and_done_record_pass_all_gates() -> None:
    report_path = AUDIT_ROOT / "outputs/verifier_report.json"
    done_path = AUDIT_ROOT / "SOURCE_GROUP_AUDIT_DONE.json"
    if not report_path.is_file() or not done_path.is_file():
        pytest.skip("Independent verification has not completed")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    done = json.loads(done_path.read_text(encoding="utf-8"))
    assert report["overall_status"] == "PASS"
    assert report["failure_count"] == 0
    assert all(check["passed"] for check in report["checks"].values())
    assert done["overall_status"] == "PASS"
    assert set(done["gate_status"].values()) == {"PASS"}
    assert done["completed_fit_count"] == 900
    assert done["new_a2_fit_count"] == 720
    assert done["final_result_cell_count"] == 60
