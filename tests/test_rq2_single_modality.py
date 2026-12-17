from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from scripts import run_rq2_single_modality as runner
from scripts.rq2_pipeline import _solve_simplex, fit_preprocessors


@pytest.fixture(scope="module")
def example():
    participants = ("P003", "P004", "P007", "P008", "P009", "P011", "P012", "P013", "P015")
    labels, windows, anchors, folds = [], [], {}, []
    counts = {}
    available_position = 0
    for fold, participant in enumerate(participants, 1):
        folds.append(SimpleNamespace(fold=fold, test_participant=participant))
        for condition_index in range(1, 10):
            condition = f"C{condition_index}"
            key = (participant, condition)
            truth = 0.4 + 0.05 * (condition_index % 3)
            labels.append(
                {
                    "participant": participant,
                    "condition": condition,
                    "relaxation": truth,
                    "discomfort": truth,
                }
            )
            if key == runner.EXPECTED_FALLBACK:
                counts[key] = 0
            else:
                counts[key] = 6 if available_position < 15 else 7
                available_position += 1
            for window in range(counts[key]):
                windows.append(
                    {"participant": participant, "condition": condition, "window_id": str(window)}
                )
            for target in runner.TARGETS:
                anchors[(fold, condition, target)] = truth - 0.1
    contract = SimpleNamespace(
        labels=pd.DataFrame(labels),
        windows=pd.DataFrame(windows),
        anchors=anchors,
        folds=folds,
        contract_hash="test_contract",
    )
    predictions, parameters = [], []
    for model, modalities in runner.MODEL_MODALITIES.items():
        for seed_index, seed in enumerate(runner.EXPECTED_SEEDS):
            for fold, participant in enumerate(participants, 1):
                for target in runner.TARGETS:
                    parameters.append(
                        {
                            "model_id": model,
                            "seed": seed,
                            "fold": fold,
                            "target": target,
                            "active_modalities": "+".join(modalities),
                            "selected_pca_dimensions": json.dumps(
                                {m: runner.PCA_ALLOCATION[m] for m in modalities}
                            ),
                            "input_dimensions": json.dumps(
                                {m: runner.EXPECTED_DIMENSIONS[m.lower()] for m in modalities}
                            ),
                            "simplex_weights": json.dumps(
                                {m: 1 / len(modalities) for m in modalities}
                            ),
                            "ridge_setting": 10.0,
                            "correction_scale": 0.25,
                            "training_status": "complete",
                        }
                    )
                    for label in labels[(fold - 1) * 9 : fold * 9]:
                        condition = label["condition"]
                        truth = label[target]
                        anchor = anchors[(fold, condition, target)]
                        if model == runner.FULL_MODEL:
                            prediction = truth - 0.05
                        elif model == "frozen_simplex_eeg_only":
                            # Averaging predictions cancels opposing seed errors;
                            # averaging MAEs cannot. This catches the aggregation-order error.
                            prediction = truth + (-0.09, 0.09, 0.0)[seed_index]
                        elif model in runner.SINGLE_MODELS:
                            prediction = truth - 0.04
                        else:
                            prediction = truth - 0.06
                        fallback = (participant, condition) == runner.EXPECTED_FALLBACK
                        if fallback:
                            prediction = anchor
                        predictions.append(
                            {
                                "contract_hash": "test_contract",
                                "model_id": model,
                                "seed": seed,
                                "target": target,
                                "participant": participant,
                                "condition": condition,
                                "fold": fold,
                                "test_participant": participant,
                                "modality_set": "+".join(modalities),
                                "representation_family": "pretrained",
                                "fusion_family": "simplex",
                                "run_id": f"{model}_s{seed}",
                                "intensity": 0.1,
                                "frequency": 0.2,
                                "true_rating": truth,
                                "condition_anchor": anchor,
                                "true_residual": truth - anchor,
                                "predicted_residual": prediction - anchor,
                                "prediction_before_clipping": prediction,
                                "final_prediction": prediction,
                                "condition_only_prediction": anchor,
                                "valid_window_count": counts[(participant, condition)],
                                "fallback_used": fallback,
                            }
                        )
    return contract, pd.DataFrame(predictions), pd.DataFrame(parameters)


def test_complete_matrix_preserves_protocol_and_fallback(example):
    contract, oof, details = example
    runner.validate_predictions(oof, contract, runner.MODEL_MODALITIES)
    runner.validate_parameters(details, runner.MODEL_MODALITIES)
    assert len(oof[oof.model_id.isin(runner.SINGLE_MODELS)]) == 2430
    changed = oof.copy()
    changed.loc[changed.fallback_used, "predicted_residual"] = 0.01
    with pytest.raises(
        runner.AblationAlignmentError, match=r"condition anchor \+ predicted residual"
    ):
        runner.validate_predictions(changed, contract, runner.MODEL_MODALITIES)


@pytest.mark.parametrize("modality", runner.MODALITY_ORDER)
def test_singleton_metadata_pca_and_simplex(example, modality):
    _, all_oof, all_details = example
    model = f"frozen_simplex_{modality.lower()}_only"
    oof = all_oof[all_oof.model_id.eq(model)].copy()
    details = all_details[all_details.model_id.eq(model)].copy()
    oof["modality_set"] = "+".join(runner.MODALITY_ORDER)  # Legacy recorder default.
    normalized, normalized_details, _ = runner.normalize_outputs(
        oof, details, pd.DataFrame(), model, (modality,)
    )
    assert set(normalized.modality_set) == {modality}
    pd.testing.assert_frame_equal(
        normalized[runner.PREDICTION_COLUMNS], oof[runner.PREDICTION_COLUMNS]
    )
    runner.validate_parameters(normalized_details, {model: (modality,)})
    weights = _solve_simplex(np.array([[0.1], [0.2], [-0.1]]), np.array([0.0, 0.1, -0.2]))
    np.testing.assert_array_equal(weights, [1.0])
    assert json.loads(normalized_details.iloc[0].pca_allocation_locked) == {
        modality: runner.PCA_ALLOCATION[modality]
    }
    wrong = normalized_details.copy()
    wrong["selected_pca_dimensions"] = json.dumps({modality: runner.PCA_ALLOCATION[modality] + 1})
    with pytest.raises(runner.AblationAlignmentError, match="PCA allocation"):
        runner.validate_parameters(wrong, {model: (modality,)})


def test_aggregation_orders_units_and_signed_paired_differences(example):
    _, oof, _ = example
    metrics = runner.participant_metrics(oof)
    paired, summary = runner.build_comparisons(metrics, runner.PRIMARY_AGGREGATION)
    alternative, _ = runner.build_comparisons(metrics, runner.ALTERNATIVE_AGGREGATION)
    assert len(paired) == 90 and len(summary) == 10
    assert set(summary.participant_count) == {9}
    assert set(metrics.measurement_scale) == {runner.SCALE}
    eeg = paired[paired.modality.eq("EEG") & paired.participant.eq("P003")].iloc[0]
    other = alternative[alternative.modality.eq("EEG") & alternative.participant.eq("P003")].iloc[0]
    assert eeg.modality_only_mae == pytest.approx(0.0, abs=1e-12)
    assert other.modality_only_mae == pytest.approx(0.36)
    assert eeg.condition_only_mae == pytest.approx(0.6)
    assert eeg.full_five_mae == pytest.approx(0.3)
    assert eeg.full_five_minus_modality_mae == pytest.approx(0.36)
    assert eeg.modality_only_gain == pytest.approx(-0.6)
    assert eeg.deletion_cost == pytest.approx(0.06)
    _, repeated = runner.build_comparisons(metrics, runner.PRIMARY_AGGREGATION)
    pd.testing.assert_frame_equal(summary, repeated, check_exact=True)
    for row in summary.itertuples(index=False):
        group = paired[paired.modality.eq(row.modality) & paired.target.eq(row.target)]
        assert row.modality_only_mae == pytest.approx(group.modality_only_mae.mean())


def test_incomplete_seeds_and_participant_pairing_fail_closed(example):
    _, oof, _ = example
    with pytest.raises(runner.AblationAlignmentError, match="Missing seed"):
        runner.participant_metrics(oof.iloc[1:])
    metrics = runner.participant_metrics(oof)
    broken = metrics[
        ~(metrics.model_id.eq("frozen_simplex_eye_only") & metrics.participant.eq("P003"))
    ]
    with pytest.raises(runner.AblationAlignmentError, match="Participant pairing incomplete"):
        runner.build_comparisons(broken, runner.PRIMARY_AGGREGATION)


def test_reproduction_checks_predictions_even_when_group_mae_matches(example):
    _, all_oof, _ = example
    full = all_oof[all_oof.model_id.eq(runner.FULL_MODEL)].copy()
    assert runner.reproduction_check(full, full).passed.all()
    changed = full.copy()
    first, second = changed.index[:2]
    for name in ("predicted_residual", "prediction_before_clipping", "final_prediction"):
        changed.loc[first, name] += 1e-4
        changed.loc[second, name] -= 1e-4
    report = runner.reproduction_check(changed, full)
    assert not report.passed.all()
    assert np.abs(report.model_mae_difference).max() < 1e-12
    assert report.maximum_normalized_prediction_difference.max() == pytest.approx(1e-4)


def test_failed_reproduction_prevents_any_single_modality_run(monkeypatch, tmp_path):
    models = []

    def fake_run(*args):
        models.append(args[2])
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    monkeypatch.setattr(runner, "run_model", fake_run)
    monkeypatch.setattr(
        runner, "reproduction_check", lambda *args: pd.DataFrame({"passed": [False]})
    )
    with pytest.raises(runner.AblationAlignmentError, match="no single-modality runs were started"):
        runner.run_experiments(None, None, pd.DataFrame(), tmp_path, "code", "simplex", [])
    assert models == [runner.FULL_MODEL]
    assert (tmp_path / "full_five_reproduction.csv").is_file()


def test_existing_output_is_rejected_without_any_writes(tmp_path):
    output = tmp_path / "existing"
    output.mkdir()
    original = output / "SINGLE_MODALITY_ERROR.json"
    original.write_bytes(b"preserve archived content\n")
    with pytest.raises(FileExistsError):
        runner.run_analysis(tmp_path, tmp_path, output, "unused")
    assert list(output.iterdir()) == [original]
    assert original.read_bytes() == b"preserve archived content\n"


def test_single_modality_preprocessing_does_not_fit_heldout_features():
    values = np.random.default_rng(7).normal(size=(12, 7))
    present = {"EEG": np.ones(12, dtype=bool)}
    train = np.arange(8)
    first, scores = fit_preprocessors({"EEG": values}, present, train, 17, ("EEG",))
    changed = values.copy()
    changed[8:] += 1000
    second, changed_scores = fit_preprocessors({"EEG": changed}, present, train, 17, ("EEG",))
    np.testing.assert_array_equal(first["EEG"].scaler.mean_, second["EEG"].scaler.mean_)
    np.testing.assert_array_equal(first["EEG"].pca.components_, second["EEG"].pca.components_)
    np.testing.assert_array_equal(scores["EEG"][train], changed_scores["EEG"][train])


def test_cli_defaults_follow_shared_root(tmp_path):
    args = runner.parse_args(["--shared-root", str(tmp_path)])
    assert args.ablation_dir == tmp_path / "combined/modality_ablation"
    assert args.output_dir.parent == tmp_path / "combined"
    assert args.output_dir.name.startswith("single_modality_")


def test_manifest_records_tuple_keyed_contract_checks_as_json(tmp_path):
    """The contract audit counts representation groups with tuple keys."""
    checks = {
        "windows_representation_index_group_rows": {
            "passed": True,
            "detail": {
                ("handcrafted", "global", "deterministic"): 545,
                ("temporal_1dcnn", "01", "20260705"): 61,
            },
        },
        "contract_hash": {"passed": True, "detail": {"windows": np.int64(545)}},
        "folds": {"passed": True, "detail": {frozenset({"P004", "P003"}), ("P007",)}},
    }
    manifest = tmp_path / "input_manifest.json"
    runner._write_json(manifest, {"contract_checks": runner.json_safe(checks)})
    restored = json.loads(manifest.read_text(encoding="utf-8"))["contract_checks"]
    detail = restored["windows_representation_index_group_rows"]["detail"]
    assert detail == {"handcrafted|global|deterministic": 545, "temporal_1dcnn|01|20260705": 61}
    assert restored["contract_hash"]["detail"] == {"windows": 545}
    assert len(restored["folds"]["detail"]) == 2
