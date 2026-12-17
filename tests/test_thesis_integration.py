"""Small synthetic regression checks, independent of protected recordings."""

import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from mac.analysis.participant_exploration.residuals import analyze_residuals, matched_groups
from mac.analysis.participant_exploration.specification import CONDITIONS, FEATURES, PARTICIPANTS
from mac.adaptive.control.settings import load_adaptive_control_settings
from mac.config import load_config
from mac.models.realtime_multimodal import check_eeg_schema
from mac.training.policy_train import make_policy_table, train_policy


def grid():
    frame = pd.DataFrame(
        [
            dict(
                participant_id=p,
                condition=c,
                relaxation_raw=1 + (i + j) % 7,
                discomfort_raw=1,
                head_mean_angular_speed_raw=i,
                video_mean_optical_flow_raw=j,
                ecg_mean_hr_raw=70,
                ecg_rmssd_raw=30,
                **{f + "_analysis": j for f in FEATURES},
            )
            for i, p in enumerate(PARTICIPANTS)
            for j, c in enumerate(CONDITIONS)
        ]
    )
    folds = []
    for i, p in enumerate(PARTICIPANTS):
        other = PARTICIPANTS[i + 1 :] + PARTICIPANTS[:i]
        folds.append(
            dict(
                participant=p,
                role="test",
                test_participant=p,
                validation_participant=other[0],
                train_participants=";".join(other[1:]),
            )
        )
    return frame, pd.DataFrame(folds)


def test_residuals_require_distinct_train_validation_and_test():
    frame, folds = grid()
    folds.loc[0, "validation_participant"] = PARTICIPANTS[0]
    with pytest.raises(ValueError, match="leakage"):
        list(matched_groups(frame, folds))


def test_feature_missingness_and_constant_targets_are_not_zero_correlations(tmp_path):
    frame, folds = grid()
    frame.loc[:3, "ecg_rmssd_analysis"] = np.nan
    analyze_residuals(frame, folds, tmp_path)
    stats = pd.read_csv(tmp_path / "summary.csv")
    assert len(stats) == 66
    assert stats.query("target == 'discomfort'").estimable.eq(0).all()
    hr = stats.query(
        "feature == 'ecg_rmssd' and target == 'relaxation' and adjustment == 'original'"
    )
    assert hr.estimable.item() == 8 and hr.exposures.item() == 77
    assert pd.read_csv(tmp_path / "decomposition.csv").share_pct.sum() == pytest.approx(100)


def test_cli_shim_invokes_main_and_propagates_exit():
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"))
    for args, code in [(["--help"], 0), (["no-such-command"], 2)]:
        result = subprocess.run(
            [sys.executable, "-m", "real_time_ml.cli", *args],
            text=True,
            capture_output=True,
            env=env,
        )
        assert result.returncode == code
        assert "adaptive-model" in result.stdout + result.stderr


def test_adaptive_settings_and_legacy_electrodes(monkeypatch, tmp_path):
    profile = tmp_path / "unity.json"
    monkeypatch.setenv("MAC_UNITY_PROFILE", str(profile))
    assert load_adaptive_control_settings().profile_path == profile
    config = load_config()
    check_eeg_schema(["eeg_tp9_alpha_relative", "eeg_tp10_beta_power"], config)
    with pytest.raises(ValueError, match="Incompatible EEG"):
        check_eeg_schema(["eeg_t7_alpha_relative", "eeg_tp8_beta_power"], config)


def test_policy_trains_without_future_labels_in_initial_state(tmp_path):
    config = load_config()
    config.data["paths"].update({k: str(tmp_path) for k in ("features", "models", "reports")})
    data = pd.DataFrame(
        [
            dict(
                participant_id=str(p),
                intensity=i,
                frequency=i,
                intensity_index=i,
                frequency_index=i,
                presentation_position=i + 1,
                relaxation=(i + p) / 12,
                discomfort=i / 10,
            )
            for p in range(4)
            for i in range(6)
        ]
    )
    table = make_policy_table(data, ["relaxation", "discomfort"])
    assert table.loc[table.presentation_position == 1, "previous_relaxation"].eq(0.5).all()
    assert table.loc[1, "participant_baseline_relaxation"] == 0
    data.to_csv(tmp_path / "condition_features.csv", index=False)
    assert Path(train_policy(config)["model_path"]).exists()


def test_texture_archive_rejects_misalignment_or_perturbation(tmp_path):
    from analysis.thesis.inputs import compare_texture
    from mac.windows_rq2_representations import DYNAMIC_TEXTURE_COLUMNS

    table = pd.DataFrame(
        {
            "participant": "p",
            "condition": "c",
            "condition_window_index": range(545),
            "video_dynamic_validity": 1,
            **{c: 0.1 for c in DYNAMIC_TEXTURE_COLUMNS},
        }
    )
    original, candidate = tmp_path / "a.csv", tmp_path / "b.csv"
    table.to_csv(original, index=False)
    table.loc[0, DYNAMIC_TEXTURE_COLUMNS[0]] += 1e-15
    table.to_csv(candidate, index=False)
    assert 0 < compare_texture(original, candidate) < 1e-12
    table.iloc[::-1].to_csv(candidate, index=False)
    with pytest.raises(ValueError, match="keys"):
        compare_texture(original, candidate)
    table.loc[0, DYNAMIC_TEXTURE_COLUMNS[0]] += 1e-5
    table.to_csv(candidate, index=False)
    with pytest.raises(ValueError, match="precision"):
        compare_texture(original, candidate)


def test_verification_rejects_missing_control_profile(tmp_path, monkeypatch, capsys):
    from mac.cli import main
    import json

    monkeypatch.setenv("MAC_UNITY_PROFILE", str(tmp_path / "missing.json"))
    assert main(["adaptive-model", "verify", "--bundle", "realtime_multimodal_window_v1"]) == 2
    assert json.loads(capsys.readouterr().out)["compatible"] is False
