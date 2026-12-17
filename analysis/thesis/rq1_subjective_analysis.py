"""Reproduce the frozen FC-15 subjective-response analysis used in RQ1.

The model is a Gaussian random-intercept model fitted by REML:

    z(outcome) ~ z(intensity) * z(frequency) + (1 | participant)

The thesis-revision analysis rule was fixed after data collection. The eight
main effects form the primary BH family, the four interactions form a separate
secondary BH family, and the combined 12-test BH result is appendix-only
sensitivity evidence. Monotony is a separate appendix-only secondary family.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.stats import norm


PRIMARY_OUTCOMES = {
    "relaxation": "relaxation",
    "calmness": "calmness",
    "pleasantness": "pleasantness",
    "discomfort": "discomfort",
}
MAIN_EFFECT_TERMS = ["intensity", "frequency"]
INTERACTION_TERMS = ["intensity:frequency"]
ALL_TERMS = [*MAIN_EFFECT_TERMS, *INTERACTION_TERMS]
SCRIPT_VERSION = "rq1-thesis-reanalysis-v2"
REFERENCE_TOLERANCE = 5e-5

# Archived v1 values validate that the model specification and raw inference
# have not changed while the multiplicity families are reorganised.
ARCHIVED_V1_REFERENCE = {
    ("relaxation", "intensity"): (-0.1330724366, 0.0750419076),
    ("relaxation", "frequency"): (-0.1690541899, 0.0750419076),
    ("relaxation", "intensity:frequency"): (0.1559579676, 0.0750419076),
    ("calmness", "intensity"): (-0.3117150779, 0.0794241906),
    ("calmness", "frequency"): (-0.1946833979, 0.0794241906),
    ("calmness", "intensity:frequency"): (0.0383176354, 0.0794241906),
    ("pleasantness", "intensity"): (-0.0151675735, 0.0717105529),
    ("pleasantness", "frequency"): (-0.1278613095, 0.0717105529),
    ("pleasantness", "intensity:frequency"): (0.1590156368, 0.0717105529),
    ("discomfort", "intensity"): (0.1522247539, 0.0639228795),
    ("discomfort", "frequency"): (0.1311605368, 0.0639228795),
    ("discomfort", "intensity:frequency"): (0.0391160168, 0.0639228795),
}


def zscore(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    return (values - values.mean()) / values.std(ddof=0)


def bh_adjust(p_values: np.ndarray) -> np.ndarray:
    p_values = np.asarray(p_values, dtype=float)
    order = np.argsort(p_values)
    ranked = p_values[order]
    adjusted_ranked = ranked * len(ranked) / np.arange(1, len(ranked) + 1)
    adjusted_ranked = np.minimum.accumulate(adjusted_ranked[::-1])[::-1]
    adjusted = np.empty_like(adjusted_ranked)
    adjusted[order] = np.minimum(adjusted_ranked, 1.0)
    return adjusted


def fit_random_intercept_reml(
    y: np.ndarray, X: np.ndarray, group_codes: np.ndarray
) -> dict[str, np.ndarray | float | bool]:
    """Fit a balanced/unbalanced Gaussian random-intercept model by REML."""

    n, p = X.shape
    group_indices = [
        np.flatnonzero(group_codes == group) for group in range(int(group_codes.max()) + 1)
    ]

    def apply_v_inverse(values: np.ndarray, residual_var: float, random_var: float) -> np.ndarray:
        values_2d = values[:, None] if values.ndim == 1 else values
        result = np.empty_like(values_2d, dtype=float)
        for indices in group_indices:
            block = values_2d[indices]
            denominator = residual_var + random_var * len(indices)
            correction = random_var / (residual_var * denominator)
            result[indices] = block / residual_var - correction * np.ones(
                (len(indices), 1)
            ) @ block.sum(axis=0, keepdims=True)
        return result[:, 0] if values.ndim == 1 else result

    def evaluate(log_variances: np.ndarray):
        residual_var, random_var = np.exp(log_variances)
        v_inv_x = apply_v_inverse(X, residual_var, random_var)
        v_inv_y = apply_v_inverse(y, residual_var, random_var)
        xt_v_inv_x = X.T @ v_inv_x
        chol_x = cho_factor(xt_v_inv_x, lower=True, check_finite=False)
        beta = cho_solve(chol_x, X.T @ v_inv_y, check_finite=False)
        residual = y - X @ beta
        quad = residual @ apply_v_inverse(residual, residual_var, random_var)
        logdet_v = sum(
            (len(indices) - 1) * np.log(residual_var)
            + np.log(residual_var + len(indices) * random_var)
            for indices in group_indices
        )
        logdet_x = 2.0 * np.log(np.diag(chol_x[0])).sum()
        objective = 0.5 * ((n - p) * np.log(2.0 * np.pi) + logdet_v + logdet_x + quad)
        return objective, beta, xt_v_inv_x, residual_var, random_var

    initial = np.log([0.5, 0.5])
    result = minimize(
        lambda params: evaluate(params)[0],
        initial,
        method="Powell",
        bounds=[(-20.0, 10.0), (-20.0, 10.0)],
        options={"xtol": 1e-11, "ftol": 1e-11, "maxiter": 20000},
    )
    objective, beta, xt_v_inv_x, residual_var, random_var = evaluate(result.x)
    covariance = np.linalg.inv(xt_v_inv_x)
    se = np.sqrt(np.diag(covariance))
    z = beta / se
    p_values = 2.0 * norm.sf(np.abs(z))
    return {
        "converged": bool(result.success),
        "objective": float(objective),
        "beta": beta,
        "se": se,
        "p": p_values,
        "residual_var": float(residual_var),
        "random_intercept_var": float(random_var),
    }


def prepare_data(source_csv: Path) -> pd.DataFrame:
    data = pd.read_csv(source_csv)
    required_columns = {
        "participant_id",
        "condition_id",
        "presentation_order",
        "intensity_level",
        "frequency_level",
        "intensity_value",
        "frequency_value",
        "relaxation_raw",
        "activation_raw",
        "pleasantness_raw",
        "discomfort_raw",
        "monotony_raw",
    }
    missing_columns = required_columns - set(data.columns)
    if missing_columns:
        raise ValueError(f"Missing required RQ1 columns: {sorted(missing_columns)}")
    if data[list(required_columns)].isna().any().any():
        raise ValueError("RQ1 input contains missing values in required columns.")

    rating_columns = [
        "relaxation_raw",
        "activation_raw",
        "pleasantness_raw",
        "discomfort_raw",
        "monotony_raw",
    ]
    if not data[rating_columns].apply(lambda column: column.between(1, 7)).all().all():
        raise ValueError("All raw questionnaire ratings must be in the 1--7 range.")

    data["relaxation"] = (data["relaxation_raw"] - 1.0) / 6.0
    data["calmness"] = (7.0 - data["activation_raw"]) / 6.0
    data["pleasantness"] = (data["pleasantness_raw"] - 1.0) / 6.0
    data["discomfort"] = (data["discomfort_raw"] - 1.0) / 6.0
    data["monotony"] = (data["monotony_raw"] - 1.0) / 6.0
    data["intensity_z"] = zscore(data["intensity_value"].to_numpy())
    data["frequency_z"] = zscore(data["frequency_value"].to_numpy())
    data["interaction_z"] = data["intensity_z"] * data["frequency_z"]

    if len(data) != 135 or data["participant_id"].nunique() != 15:
        raise ValueError("RQ1 requires 135 rows from 15 participants.")
    participant_groups = data.groupby("participant_id")
    participant_condition_counts = participant_groups["condition_id"].nunique()
    participant_row_counts = participant_groups.size()
    participant_order_counts = participant_groups["presentation_order"].nunique()
    if not (
        (participant_condition_counts == 9).all()
        and (participant_row_counts == 9).all()
        and (participant_order_counts == 9).all()
    ):
        raise ValueError("Every participant must contribute all nine conditions.")
    if any(
        set(group["presentation_order"]) != set(range(1, 10)) for _, group in participant_groups
    ):
        raise ValueError("Every participant must have presentation orders 1--9 exactly once.")
    expected_conditions = {f"C{number}" for number in range(1, 10)}
    if set(data["condition_id"]) != expected_conditions:
        raise ValueError("RQ1 input must contain conditions C1--C9 and no others.")
    expected_mapping = {
        f"C{condition}": (
            (condition - 1) // 3 + 1,
            (condition - 1) % 3 + 1,
            [0.08, 0.16, 0.25][(condition - 1) // 3],
            [0.12, 0.26, 0.41][(condition - 1) % 3],
        )
        for condition in range(1, 10)
    }
    observed_mapping = (
        data[
            [
                "condition_id",
                "intensity_level",
                "frequency_level",
                "intensity_value",
                "frequency_value",
            ]
        ]
        .drop_duplicates()
        .set_index("condition_id")
    )
    if len(observed_mapping) != 9:
        raise ValueError("Each condition must map to one intensity/frequency combination.")
    for condition_id, expected in expected_mapping.items():
        observed = tuple(observed_mapping.loc[condition_id].to_numpy())
        if not np.allclose(np.asarray(observed, dtype=float), np.asarray(expected, dtype=float)):
            raise ValueError(f"Unexpected parameter mapping for {condition_id}: {observed}")
    return data


def fit_outcomes(data: pd.DataFrame, outcomes: dict[str, str]) -> pd.DataFrame:
    group_codes = pd.Categorical(data["participant_id"]).codes
    X = np.column_stack(
        [
            np.ones(len(data)),
            data["intensity_z"].to_numpy(),
            data["frequency_z"].to_numpy(),
            data["interaction_z"].to_numpy(),
        ]
    )
    rows: list[dict[str, object]] = []
    for outcome_label, column in outcomes.items():
        y = zscore(data[column].to_numpy())
        model = fit_random_intercept_reml(y, X, group_codes)
        for index, term in enumerate(ALL_TERMS, start=1):
            coefficient = float(model["beta"][index])
            standard_error = float(model["se"][index])
            rows.append(
                {
                    "cohort": "FC-15",
                    "outcome": outcome_label,
                    "term": term,
                    "coefficient_z": coefficient,
                    "standard_error": standard_error,
                    "ci95_low": coefficient - 1.959963984540054 * standard_error,
                    "ci95_high": coefficient + 1.959963984540054 * standard_error,
                    "p_value": float(model["p"][index]),
                    "n_participants": data["participant_id"].nunique(),
                    "n_participant_condition_rows": len(data),
                    "method": "random-intercept Gaussian mixed model (REML)",
                    "model_converged": bool(model["converged"]),
                    "random_intercept_variance": float(model["random_intercept_var"]),
                    "residual_variance": float(model["residual_var"]),
                }
            )
    result = pd.DataFrame(rows)
    return result


def annotate_primary_families(result: pd.DataFrame) -> pd.DataFrame:
    result = result.copy()
    main_mask = result["term"].isin(MAIN_EFFECT_TERMS)
    interaction_mask = result["term"].isin(INTERACTION_TERMS)

    result["analysis_role"] = np.where(main_mask, "primary_main_effect", "secondary_interaction")
    result["test_family"] = np.where(main_mask, "rq1_main_8", "rq1_interaction_4")
    result["family_size"] = np.where(main_mask, 8, 4)
    result["q_bh_family"] = np.nan
    result.loc[main_mask, "q_bh_family"] = bh_adjust(result.loc[main_mask, "p_value"].to_numpy())
    result.loc[interaction_mask, "q_bh_family"] = bh_adjust(
        result.loc[interaction_mask, "p_value"].to_numpy()
    )
    result["q_bh_all12_sensitivity"] = bh_adjust(result["p_value"].to_numpy())
    return result


def annotate_monotony_family(result: pd.DataFrame) -> pd.DataFrame:
    result = result.copy()
    result["analysis_role"] = "appendix_secondary"
    result["test_family"] = "appendix_monotony_3"
    result["family_size"] = 3
    result["q_bh_family"] = bh_adjust(result["p_value"].to_numpy())
    result["q_bh_all12_sensitivity"] = np.nan
    return result


def order_effect_columns(result: pd.DataFrame) -> pd.DataFrame:
    preferred = [
        "cohort",
        "outcome",
        "term",
        "analysis_role",
        "test_family",
        "family_size",
        "coefficient_z",
        "standard_error",
        "ci95_low",
        "ci95_high",
        "p_value",
        "q_bh_family",
        "q_bh_all12_sensitivity",
        "n_participants",
        "n_participant_condition_rows",
        "method",
        "model_converged",
        "random_intercept_variance",
        "residual_variance",
    ]
    return result[preferred]


def condition_means(data: pd.DataFrame) -> pd.DataFrame:
    value_columns = [*PRIMARY_OUTCOMES.keys(), "monotony"]
    means = (
        data.groupby(
            [
                "condition_id",
                "intensity_level",
                "frequency_level",
                "intensity_value",
                "frequency_value",
            ],
        )[value_columns]
        .agg(["mean", "std"])
        .reset_index()
    )
    means.columns = [
        "_".join(str(part) for part in column if str(part)) if isinstance(column, tuple) else column
        for column in means.columns
    ]
    means.insert(0, "cohort", "FC-15")
    means.insert(6, "n_participants", int(data["participant_id"].nunique()))
    return means


def validate_results(
    data: pd.DataFrame, primary: pd.DataFrame, monotony: pd.DataFrame
) -> dict[str, object]:
    main = primary[primary["test_family"] == "rq1_main_8"]
    interactions = primary[primary["test_family"] == "rq1_interaction_4"]
    if len(main) != 8 or len(interactions) != 4 or len(primary) != 12:
        raise ValueError("RQ1 families must contain exactly 8, 4, and 12 rows.")
    if len(monotony) != 3 or set(monotony["test_family"]) != {"appendix_monotony_3"}:
        raise ValueError("Monotony must form one appendix-only three-test family.")

    expected_pairs = {(outcome, term) for outcome in PRIMARY_OUTCOMES for term in ALL_TERMS}
    actual_pairs = set(zip(primary["outcome"], primary["term"]))
    if actual_pairs != expected_pairs:
        raise ValueError("Every core outcome must have intensity, frequency, and interaction rows.")
    if not primary["model_converged"].all() or not monotony["model_converged"].all():
        raise ValueError("Every RQ1 and monotony model must converge.")

    inference_columns = [
        "coefficient_z",
        "standard_error",
        "ci95_low",
        "ci95_high",
        "p_value",
        "q_bh_family",
    ]
    if primary[inference_columns + ["q_bh_all12_sensitivity"]].isna().any().any():
        raise ValueError("Core RQ1 inference output contains missing values.")
    if monotony[inference_columns].isna().any().any():
        raise ValueError("Monotony inference output contains missing values.")
    for frame, columns in [
        (primary, ["q_bh_family", "q_bh_all12_sensitivity"]),
        (monotony, ["q_bh_family"]),
    ]:
        if not frame[columns].apply(lambda column: column.between(0, 1)).all().all():
            raise ValueError("All reported q-values must lie in [0, 1].")

    archived_validation = []
    for (outcome, term), (expected_coefficient, expected_se) in ARCHIVED_V1_REFERENCE.items():
        row = primary[(primary["outcome"] == outcome) & (primary["term"] == term)].iloc[0]
        coefficient_difference = float(row["coefficient_z"] - expected_coefficient)
        se_difference = float(row["standard_error"] - expected_se)
        if (
            abs(coefficient_difference) > REFERENCE_TOLERANCE
            or abs(se_difference) > REFERENCE_TOLERANCE
        ):
            raise ValueError(f"Model output changed from v1 for {outcome}/{term}.")
        archived_validation.append(
            {
                "outcome": outcome,
                "term": term,
                "coefficient_difference_from_archived_v1": coefficient_difference,
                "se_difference_from_archived_v1": se_difference,
            }
        )

    return {
        "status": "passed",
        "n_participants": int(data["participant_id"].nunique()),
        "n_participant_condition_rows": int(len(data)),
        "conditions_per_participant": 9,
        "presentation_orders_per_participant": "1--9 exactly once",
        "condition_parameter_mapping": "C1--C9 checked",
        "main_family_rows": int(len(main)),
        "interaction_family_rows": int(len(interactions)),
        "all12_sensitivity_rows": int(len(primary)),
        "monotony_family_rows": int(len(monotony)),
        "all_models_converged": True,
        "archived_v1_validation": archived_validation,
    }


def plot_heatmaps(data: pd.DataFrame, png_path: Path, pdf_path: Path) -> None:
    panels = [
        ("relaxation", "Relaxation"),
        ("calmness", "Calmness"),
        ("pleasantness", "Pleasantness"),
        ("discomfort", "Discomfort"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 8.6), constrained_layout=True)
    cmap = plt.get_cmap("viridis")
    image = None
    for panel_label, (axis, (column, title)) in enumerate(zip(axes.flat, panels), start=1):
        pivot = (
            data.groupby(["intensity_level", "frequency_level"])[column]
            .mean()
            .unstack("frequency_level")
            .reindex(index=[3, 2, 1], columns=[1, 2, 3])
        )
        image = axis.imshow(pivot.to_numpy(), vmin=0.0, vmax=1.0, cmap=cmap, aspect="equal")
        axis.set_title(title, fontsize=13, fontweight="semibold", pad=9)
        axis.set_xticks([0, 1, 2], ["Low", "Medium", "High"])
        axis.set_yticks([0, 1, 2], ["High", "Medium", "Low"])
        axis.set_xlabel("Motion frequency")
        axis.set_ylabel("Motion intensity")
        axis.text(
            -0.14,
            1.07,
            chr(96 + panel_label),
            transform=axis.transAxes,
            fontsize=13,
            fontweight="semibold",
            va="top",
        )
        for row_index, intensity_level in enumerate([3, 2, 1]):
            for column_index, frequency_level in enumerate([1, 2, 3]):
                condition_number = (intensity_level - 1) * 3 + frequency_level
                value = float(pivot.loc[intensity_level, frequency_level])
                text_color = "white" if value < 0.28 or value > 0.78 else "black"
                axis.text(
                    column_index,
                    row_index,
                    f"C{condition_number}\n{value:.2f}\nn=15",
                    ha="center",
                    va="center",
                    color=text_color,
                    fontsize=10,
                    linespacing=1.15,
                )
        axis.set_xticks(np.arange(-0.5, 3, 1), minor=True)
        axis.set_yticks(np.arange(-0.5, 3, 1), minor=True)
        axis.grid(which="minor", color="white", linestyle="-", linewidth=2)
        axis.tick_params(which="minor", bottom=False, left=False)
        for spine in axis.spines.values():
            spine.set_linewidth(0.8)
            spine.set_color("#555555")

    colorbar = fig.colorbar(image, ax=axes, location="right", shrink=0.86, pad=0.02)
    colorbar.set_label("Normalized rating (0--1)")
    fig.suptitle(
        "Dynamic-texture subjective response profile [FC-15]",
        fontsize=16,
        fontweight="semibold",
    )
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        png_path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
        metadata={"Software": SCRIPT_VERSION},
    )
    fig.savefig(
        pdf_path,
        bbox_inches="tight",
        facecolor="white",
        metadata={
            "Creator": SCRIPT_VERSION,
            "CreationDate": None,
            "ModDate": None,
        },
    )
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source_csv", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("figure_png", type=Path)
    parser.add_argument("figure_pdf", type=Path)
    args = parser.parse_args()

    data = prepare_data(args.source_csv)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    primary = order_effect_columns(annotate_primary_families(fit_outcomes(data, PRIMARY_OUTCOMES)))
    monotony = order_effect_columns(
        annotate_monotony_family(fit_outcomes(data, {"monotony": "monotony"}))
    )
    means = condition_means(data)
    validation = validate_results(data, primary, monotony)

    primary.to_csv(args.output_dir / "rq1_subjective_effects_fc15.csv", index=False)
    monotony.to_csv(args.output_dir / "rq1_monotony_effects_fc15.csv", index=False)
    means.to_csv(args.output_dir / "rq1_condition_means_fc15.csv", index=False)
    plot_heatmaps(data, args.figure_png, args.figure_pdf)

    summary = {
        "script_version": SCRIPT_VERSION,
        "cohort": "FC-15",
        "n_participants": int(data["participant_id"].nunique()),
        "n_participant_condition_rows": int(len(data)),
        "source_csv_sha256": hashlib.sha256(args.source_csv.read_bytes()).hexdigest(),
        "label_transformations": {
            "relaxation": "(relaxation_raw - 1) / 6",
            "calmness": "(7 - activation_raw) / 6",
            "pleasantness": "(pleasantness_raw - 1) / 6",
            "discomfort": "(discomfort_raw - 1) / 6",
        },
        "test_families": {
            "rq1_main_8": {
                "role": "primary_main_effect",
                "family_size": 8,
                "method": "Benjamini-Hochberg within the eight main effects",
            },
            "rq1_interaction_4": {
                "role": "secondary_interaction",
                "family_size": 4,
                "method": "Benjamini-Hochberg within the four interactions",
            },
            "rq1_all12_sensitivity": {
                "role": "appendix_only_sensitivity",
                "family_size": 12,
                "method": "Benjamini-Hochberg across all 12 core effects",
                "use": "Sensitivity comparison only; not the primary thesis decision rule.",
            },
            "appendix_monotony_3": {
                "role": "appendix_secondary",
                "family_size": 3,
                "method": "Benjamini-Hochberg within the three monotony terms",
            },
        },
        "analysis_rule_timing": (
            "Frozen during thesis revision after data collection; not preregistered "
            "or specified before data collection."
        ),
        "validation": validation,
    }
    (args.output_dir / "rq1_analysis_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    print(primary.to_string(index=False))


if __name__ == "__main__":
    main()
