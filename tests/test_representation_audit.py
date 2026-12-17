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

from analysis.thesis.run_representation_audit import (  # noqa: E402
    select_logistic_candidate,
    select_ridge_candidate,
    vector_sha256,
)


AUDIT_ROOT = Path(os.environ.get("MAC_AUDIT_ROOT", PROJECT_ROOT / "artifacts/thesis/rq3"))


def test_logistic_tie_break_selects_stronger_regularization() -> None:
    selected = select_logistic_candidate(
        [
            {"C": 10.0, "validation_score": 0.75},
            {"C": 0.1, "validation_score": 0.75},
            {"C": 0.01, "validation_score": 0.50},
        ]
    )
    assert selected["C"] == 0.1


def test_ridge_tie_break_selects_larger_alpha() -> None:
    selected = select_ridge_candidate(
        [
            {"alpha": 10.0, "validation_mae": 0.12},
            {"alpha": 1000.0, "validation_mae": 0.12},
            {"alpha": 100.0, "validation_mae": 0.15},
        ]
    )
    assert selected["alpha"] == 1000.0


def test_vector_hash_is_canonical_float64_little_endian() -> None:
    values = np.asarray([1.0, -2.5, 3.25], dtype=np.float32)
    expected = sha256(np.asarray(values, dtype="<f8").tobytes()).hexdigest()
    assert vector_sha256(values) == expected


@pytest.mark.external
def test_checkpoint_a_freezes_expected_key_inventory() -> None:
    payload = json.loads((AUDIT_ROOT / "contract/CHECKPOINT_A.json").read_text(encoding="utf-8"))
    assert payload["status"] == "PASS"
    assert payload["rating_units"] == 81
    assert payload["source_windows"] == 567
    assert payload["common_valid_windows"] == 545
    assert payload["representation_eligible_units"] == 80
    assert payload["excluded_keys"] == [{"condition_id": "C6", "participant_id": "P004"}]


@pytest.mark.external
def test_context_origin_is_explicit_and_temporal_supervision_is_disclosed() -> None:
    frame = pd.read_csv(AUDIT_ROOT / "manifests/representation_provenance.csv")
    assert len(frame) == 145
    assert frame["provenance_complete"].astype(bool).all()
    assert not frame["explicit_condition_context"].astype(bool).any()
    assert frame["audit_mode"].eq("sensor_derived").all()
    supervised = frame["encoder_target_supervised"].astype(bool)
    temporal = frame["representation_family"].eq("temporal_1dcnn")
    assert supervised.equals(temporal)


@pytest.mark.external
def test_dry_run_preserves_role_boundaries_and_exclusion() -> None:
    payload = json.loads(
        (AUDIT_ROOT / "dry_run/CHECKPOINT_B_DRY_RUN.json").read_text(encoding="utf-8")
    )
    assert payload["status"] == "PASS"
    assert payload["fit_units"] == 20
    assert payload["pre_fusion_dimension"] == 12
    assert payload["test_leakage_flags_false"] is True
    assert payload["excluded_keys"] == [["P004", "C6"]]


@pytest.mark.external
def test_completed_full_audit_has_all_required_cells() -> None:
    done_path = AUDIT_ROOT / "REP_AUDIT_DONE.json"
    if not done_path.is_file():
        pytest.skip("Full audit verification has not been run yet")
    done = json.loads(done_path.read_text(encoding="utf-8"))
    assert done["overall_status"] in {"PASS", "CONDITIONAL_PASS"}
    assert done["completed_fit_count"] == 180
    assert done["family_task_fold_result_count"] == 108
    assert done["eligible_participant_condition_count"] == 80
    oof = pd.read_csv(AUDIT_ROOT / "outputs/oof_probe_predictions.csv")
    eligible = oof["eligible"].astype(bool)
    assert len(oof) == 1620
    assert int(eligible.sum()) == 1600
    assert not oof.duplicated(
        [
            "representation_family",
            "representation_seed",
            "probe_target",
            "fold_id",
            "participant_id",
            "condition_id",
        ]
    ).any()


@pytest.mark.external
def test_independent_verifier_checks_all_pass() -> None:
    report_path = AUDIT_ROOT / "outputs/verifier_report.json"
    if not report_path.is_file():
        pytest.skip("Independent verifier has not been run yet")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["overall_status"] in {"PASS", "CONDITIONAL_PASS"}
    assert report["failure_count"] == 0
    failed = {name: value for name, value in report["checks"].items() if not value["passed"]}
    assert failed == {}
