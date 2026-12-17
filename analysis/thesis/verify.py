"""Independent, key-aligned regression checks and comparisons with the printed PDF."""

from pathlib import Path
import json
import re
import subprocess

import numpy as np
import pandas as pd

from mac.analysis.participant_exploration.specification import FEATURES, OUTCOMES
from .median_baselines import MODEL_LABELS


def check_oof(current, archived):
    keys = ["model_id", "participant", "condition", "seed", "target"]

    def indexed(frame):
        frame = frame[frame.model_id.isin(MODEL_LABELS)]
        if len(frame) != 2430 or not frame.groupby(keys[:-2] + ["target"]).size().eq(3).all():
            raise ValueError("Expected five models × 81 observations × two outcomes × three seeds")
        return frame.set_index(keys, verify_integrity=True).sort_index()

    actual, reference = indexed(current), indexed(archived)
    if not actual.index.equals(reference.index):
        raise ValueError("Frozen and regenerated OOF keys differ")
    for field in ("true_rating", "condition_anchor"):
        np.testing.assert_allclose(
            actual[field], reference[field], rtol=0, atol=1e-7, equal_nan=False
        )
    error = 6 * (actual.final_prediction - reference.final_prediction).abs()
    if not np.isfinite(error).all():
        raise ValueError("Non-finite predictions")
    return error.groupby(level="model_id").max().to_dict()


def compare_paper(root: Path, paper: Path):
    text = (
        subprocess.check_output(["pdftotext", "-layout", str(paper), "-"])
        .decode()
        .replace("−", "-")
    )
    checks = {}

    def table(name):
        return text.split(f"Table {name}:", 1)[1].split("Note.", 1)[0]

    def compare(name, values, expected, tolerance=0.000501):
        x, y = np.asarray(values, float), np.asarray(expected, float)
        if x.shape != y.shape or not x.size:
            raise ValueError(
                f"Unrecognized PDF layout or missing rows in {name}: {x.shape} vs {y.shape}"
            )
        good = np.isfinite(x) & (np.abs(x - y) <= tolerance)
        checks[name] = dict(
            matched=int(good.sum()),
            total=int(good.size),
            mismatched_indices=np.argwhere(~good).tolist(),
            recomputed=[float(v) if np.isfinite(v) else None for v in x[~good]],
            printed=y[~good].tolist(),
        )

    for number, name in (("5.2", "subjective"), ("C.1", "monotony")):
        frame = pd.read_csv(root / f"rq1/rq1_{name}_effects_fc15.csv")
        ordered = pd.concat(
            [frame[frame.term != "intensity:frequency"], frame[frame.term == "intensity:frequency"]]
        )
        values = re.findall(r"(-?\d\.\d{3})\s+\[(-?\d\.\d{3}),\s*(-?\d\.\d{3})\]", table(number))
        compare(number, ordered[["coefficient_z", "ci95_low", "ci95_high"]], values)

    baseline = pd.read_csv(root / "baselines/median_baseline_summary.csv").query(
        "reference_set == 'train7'"
    )
    means = baseline.set_index(["row", "target"]).mae_points
    models = pd.read_csv(root / "combined/group_summary.csv").query(
        "metric == 'model_mae' and aggregation_level == 'seed_averaged'"
    )
    estimates = models.set_index(["model_id", "target"]).participant_macro_mean * 6
    order = ["condition_mean", *MODEL_LABELS, "condition_median", "global_median"]
    compare(
        "5.4 MAE",
        [(estimates if m in MODEL_LABELS else means)[m, t] for m in order for t in OUTCOMES],
        re.findall(r"(?:Relaxation|Discomfort)\s+(\d\.\d{3})", table("5.4")),
    )

    contrasts = pd.read_csv(root / "combined/statistical_comparisons.csv")
    contrasts = contrasts.sort_values(
        ["comparison_family", "target"], ascending=False, kind="stable"
    )
    expected = re.findall(r"([+-]\d\.\d{3})\s+\[([+-]\d\.\d{3}),\s*([+-]\d\.\d{3})\]", table("5.5"))
    compare(
        "5.5", 6 * contrasts[["mean_difference_left_minus_right", "ci_lower", "ci_upper"]], expected
    )

    diag = pd.read_csv(root / "combined/single_modality/aggregate_comparisons.csv").set_index(
        ["target", "modality"]
    )
    rows = re.findall(r"(ECG|EEG|Video|Eye|Head)\s+(\d\.\d{3}).*?\d/9\s+(\d\.\d{3})", table("5.6"))
    compare(
        "5.6 MAE",
        [
            diag.loc[(OUTCOMES[i // 5], m), ["modality_only_mae", "full_five_minus_modality_mae"]]
            for i, (m, _, _) in enumerate(rows)
        ],
        [r[1:] for r in rows],
    )
    if len(rows) != 10:
        raise ValueError("Missing Table 5.6 rows")

    # Printed signed bounds such as -<0.001 specify a range, not a point.
    def compare_bounds(name, fields, printed):
        for i, row in enumerate(printed):
            for j, value in enumerate(row):
                if "<" in value:
                    x = fields[i][j]
                    if not (0 < abs(x) < 0.001 and (x < 0) == value.startswith("-")):
                        raise ValueError(f"{name} signed bound mismatch at {i}, {j}")
                    row[j] = str(x)
        compare(name, fields, printed)

    anchor = json.loads((root / "diagnostics/anchor_contrasts.json").read_text())
    rows = []
    for model in MODEL_LABELS:
        for t in OUTCOMES:
            r = next(x for x in anchor if x["model"] == model and x["target"] == t)
            rows.append(
                [
                    6 * r["mean_difference_model_minus_condition_only"],
                    *[6 * x for x in r["bootstrap_ci"]],
                    r["wins_model"],
                    r["ties"],
                    r["losses_model"],
                ]
            )
    for m in ("condition_median", "global_median"):
        for t in OUTCOMES:
            r = baseline[(baseline.row == m) & (baseline.target == t)].iloc[0]
            rows.append(
                [
                    r.difference_points,
                    r.difference_ci_low,
                    r.difference_ci_high,
                    r.row_better,
                    r.ties,
                    r.comparator_better,
                ]
            )
    signed = r"([+-]<?\d\.\d{3})"
    ci = signed + r"\s+\[" + signed + r",\s*" + signed + r"\]"
    compare_bounds(
        "5.4 contrasts",
        rows,
        [list(x) for x in re.findall(ci + r"\s+(\d)/(\d)/(\d)", table("5.4"))],
    )
    fields = [
        "modality_only_gain",
        "modality_only_gain_ci_lower",
        "modality_only_gain_ci_upper",
        "standalone_participant_wins",
        "deletion_cost",
        "deletion_cost_ci_lower",
        "deletion_cost_ci_upper",
        "deletion_cost_positive_participants",
    ]
    rows = [
        list(diag.loc[(t, m), fields])
        for t in OUTCOMES
        for m in ("ECG", "Video", "Eye", "Head", "EEG")
    ]
    compare_bounds(
        "5.6 contrasts",
        rows,
        [
            list(x)
            for x in re.findall(ci + r"\s+(\d)/9\s+\d\.\d{3}\s+" + ci + r"\s+(\d)/9", table("5.6"))
        ],
    )

    post = pd.read_csv(root / "posthoc/summary.csv").set_index(["feature", "target", "adjustment"])
    coverage, correlations, sensitivity = [], [], []
    for f in FEATURES:
        coverage.append(
            [
                post.at[(f, "relaxation", "original"), "exposures"],
                *[
                    post.at[(f, t, k), "estimable"]
                    for t in OUTCOMES
                    for k in ("original", "residual")
                ],
            ]
        )
        for t in OUTCOMES:
            r = post.loc[f, t, "both_adjusted"]
            sensitivity.append([r.positive, r.negative, r.zero, r["median"]])
    for t in OUTCOMES:
        for f in FEATURES:
            for k in ("original", "residual"):
                r = post.loc[f, t, k]
                correlations.append([r.positive, r.negative, r.zero, r["median"], r.q25, r.q75])
    compare(
        "5.8", coverage, re.findall(r"(\d{2})\s+(\d)\s+(\d)\s+(\d)\s+(\d)\s*$", table("5.8"), re.M)
    )
    signs = r"(\d)/(\d)/(\d)\s+(-?\d\.\d{3})"
    compare(
        "5.9",
        correlations,
        re.findall(signs + r"\s+\[(-?\d\.\d{3}),\s*(-?\d\.\d{3})\]", table("5.9")),
    )
    compare("C.11", sensitivity, re.findall(signs, table("C.11").split("\f")[0]))

    groups = pd.read_csv(root / "rq3/source_group_audit/outputs/source_group_summary.csv")
    probes = groups.set_index(
        ["representation_label", "input_group_label", "probe_target"], verify_integrity=True
    )
    values = []
    for family in ("Handcrafted", "Temporal 1D-CNN", "Frozen pretrained"):
        for group in ("Physiology-only", "Behaviour-only", "Video-only", "Non-video", "Full-five"):
            for target in ("intensity", "frequency", "relaxation_residual", "discomfort_residual"):
                row = probes.loc[family, group, target]
                values.append(
                    row[["estimate", "ci95_low", "ci95_high"]].astype(float)
                    * (100 if row.metric_name == "balanced_accuracy" else 6)
                )
    expected = re.findall(r"(-?[\d.]+)%?\s+\[(-?[\d.]+),\s*(-?[\d.]+)\]", table("C.6"))
    compare("C.6", values, expected, np.tile([0.05001, 0.05001, 0.000501, 0.000501], 15)[:, None])
    # The PDF is an optional local reference, never a training input.
    grid = pd.read_csv(root / "rq1/rq1_condition_means_fc15.csv").set_index("condition_id")
    panels = []
    for left, right in (("relaxation", "calmness"), ("pleasantness", "discomfort")):
        for i in (7, 4, 1):
            panels.append(
                [
                    1 + 6 * grid.at[f"C{c}", name + "_mean"]
                    for name in (left, right)
                    for c in range(i, i + 3)
                ]
            )
    page = text.split("Figure 5.1:", 1)[0].split("\f")[-1]
    matches = [re.findall(r"\b\d\.\d{2}\b", line) for line in page.splitlines()]
    compare("Figure 5.1", panels, [row for row in matches if len(row) == 6], 0.00501)

    # Count distinct contributors in the coded appendix. No inference from free text.
    coded = table("C.2").split("\n\n")[0].splitlines()
    heading = next(line for line in coded if "Contributing participants" in line)
    start, stop = heading.index("Contributing"), heading.index("Counterexamples")
    themes = []
    for line in coded[coded.index(heading) + 1 :]:
        field = line[start:stop]
        if re.search(r"\bP\d{3}", field) and line[:start].strip().startswith(
            ("Motion", "Artwork", "Attention", "Individual", "XR")
        ):
            themes.append(set())
        for lo, hi in re.findall(r"P(\d{3})(?:–P(\d{3}))?", field):
            themes[-1].update(range(int(lo), int(hi or lo) + 1))
    compare(
        "5.3 vs C.2 counts",
        list(map(len, themes)),
        re.findall(r"\s+(\d{1,2}) *$", table("5.3"), re.M),
    )

    full = np.asarray(values).reshape(3, 5, 4, 3)[:, -1].reshape(12, 3)
    interval = r"(-?[\d.]+)%?\s+\[(-?[\d.]+),\s*(-?[\d.]+)\]"
    compare(
        "5.7",
        full,
        re.findall(interval, table("5.7")),
        np.tile([0.05001] * 2 + [0.000501] * 2, 3)[:, None],
    )
    matched = pd.read_csv(
        root / "rq3/source_group_audit/outputs/source_group_matched_contrasts.csv"
    )
    mult = np.where(matched.probe_target.isin(["intensity", "frequency"]), 100, 6)[:, None]
    compare(
        "C.7",
        matched[["estimate", "ci95_low", "ci95_high"]] * mult,
        re.findall(interval, table("C.7")),
        np.where(mult == 100, 0.05001, 0.000501),
    )

    appendix = json.loads((root / "diagnostics/full_five_vs_single_modality.json").read_text())[
        "rows"
    ]
    compare(
        "C.3",
        [
            [
                r[k]
                for k in (
                    "full_five_mae",
                    "modality_only_mae",
                    "mean_difference",
                    "ci_lower",
                    "ci_upper",
                )
            ]
            for r in appendix
        ],
        re.findall(r"(\d\.\d{3})\s+(\d\.\d{3})\s+" + interval, table("C.3")),
    )
    weights = pd.read_csv(root / "diagnostics/weight_stability.csv").set_index(
        ["target", "modality"]
    )
    compare(
        "C.4",
        [weights.loc[t, m] for t in OUTCOMES for m in ("ECG", "Video", "Eye", "Head", "EEG")],
        re.findall(r"(\d\.\d{3})\s+(\d\.\d{3})\s+(\d\.\d{3})–(\d\.\d{3})\s+(\d+)/27", table("C.4")),
    )
    omitted = pd.read_csv(root / "diagnostics/omission_sensitivity.csv").sort_values(
        ["comparison_family", "target"], ascending=False, kind="stable"
    )
    expected = re.findall(
        r"([+-]\d\.\d{3})\s+\[([+-]<?\d\.\d{3}),\s*([+-]<?\d\.\d{3})\]", table("C.5")
    )
    compare(
        "C.5",
        omitted[["mean", "minimum", "maximum"]],
        [[float(x) if "<" not in x else float(x[0] + "0.0005") for x in line] for line in expected],
    )

    profile = pd.read_csv(root / "posthoc/condition_profile.csv")
    compare(
        "C.8",
        profile[["relaxation", "discomfort", "deviation", "above_mean"]],
        re.findall(r"C\d\s+(\d\.\d{2})\s+(\d\.\d{2})\s+(-?\d\.\d{3})\s+(\d)/", table("C.8")),
        np.array([0.00501, 0.00501, 0.000501, 0]),
    )
    person = pd.read_csv(root / "posthoc/correlations.csv")
    for number, target in zip(("C.9", "C.10"), OUTCOMES):
        observed = person[person.target == target].pivot(
            index=["adjustment", "feature"], columns="participant", values="spearman_rho"
        )
        expected = [re.findall(r"-?\d\.\d{3}|–", line) for line in table(number).splitlines()]
        expected = [
            [np.nan if x == "–" else float(x) for x in line] for line in expected if len(line) == 9
        ]
        values = np.array([observed.loc[k, f] for k in ("original", "residual") for f in FEATURES])
        compare(number, np.nan_to_num(values, nan=99), np.nan_to_num(expected, nan=99))
    head = pd.read_csv(root / "posthoc/head_associations.csv").set_index(["participant", "feature"])
    observed = []
    for participant in sorted(person.participant.unique()):
        gaze = head.loc[participant, "gaze_mean_angular_velocity"]
        observed.append(
            [
                gaze.pearson,
                gaze.spearman,
                *[head.loc[(participant, f), "spearman"] for f in list(FEATURES)[:3]],
            ]
        )
    compare(
        "C.12",
        observed,
        re.findall(r"P\d+\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)", table("C.12")),
        np.array([0.000051] + [0.000501] * 4),
    )
    cases = pd.read_csv(root / "posthoc/illustrative_cases.csv").sort_values(
        ["condition", "participant_id"]
    )
    compare(
        "C.13",
        cases[["relaxation_raw", "discomfort_raw", "head_mean_angular_speed_raw"]],
        re.findall(r"\s(\d)\s+(\d)\s+(\d+\.\d{2})", table("C.13")),
        0.00501,
    )
    compare(
        "C.14",
        pd.read_csv(root / "posthoc/decomposition.csv")[["ss", "share_pct"]],
        re.findall(r"(\d+\.\d{3})\s+(\d+\.\d)\b", table("C.14")),
        np.array([0.000501, 0.05001]),
    )
    personal = pd.read_csv(root / "posthoc/personal_references.csv").set_index("method")
    compare(
        "C.15",
        personal.loc[
            ["condition_mean", "training_median", "personal_mean", "anchor_plus_offset"], "mae"
        ],
        re.findall(r"\s+(\d\.\d{3}) *$", table("C.15"), re.M),
    )

    stats = pd.read_csv(root / "posthoc/physiology.csv", index_col=0)
    compare(
        "p40 ECG medians",
        stats.loc["median"],
        re.search(
            r"median heart rate was ([\d.]+) bpm and median\s+continuous 60 s RMSSD was ([\d.]+) ms",
            text,
        ).groups(),
        0.05,
    )
    return checks


def verify(root: Path, shared: Path, paper: Path | None = None):
    for path in ("rq3/REP_AUDIT_DONE.json", "rq3/source_group_audit/SOURCE_GROUP_AUDIT_DONE.json"):
        if json.loads((root / path).read_text())["overall_status"] != "PASS":
            raise ValueError(f"Audit failed: {path}")
    delta = check_oof(
        *(pd.read_csv(x / "combined/combined_oof_predictions.csv") for x in (root, shared))
    )
    checks = compare_paper(root, paper) if paper else {}
    summary = dict(
        paper_values_matched=sum(row["matched"] for row in checks.values()),
        paper_values_checked=sum(row["total"] for row in checks.values()),
        max_oof_error_points=delta,
        paper_checks=checks,
        paper_checked=bool(paper),
        oof_within_1e_5=max(delta.values()) <= 1e-5,
    )
    result = json.dumps(summary, indent=2)
    (root / "verification.json").write_text(result + "\n")
    print(result)
    if not summary["oof_within_1e_5"] or any(c["matched"] != c["total"] for c in checks.values()):
        raise SystemExit("Differences found. See verification.json")


def verify_encoders(root: Path, shared: Path, cache: Path, reference_cache: Path):
    """Compare keys, masks and vectors, ignoring paths and serialization metadata."""
    import torch

    if shared.samefile(root) or reference_cache.samefile(cache):
        raise ValueError("Provide separate reference and regenerated directories")
    result = {}
    folder = Path("windows_results/representations")
    paths = sorted(p.relative_to(root) for p in (root / folder).rglob("*.npz"))
    if len(paths) != 140 or paths != sorted(
        p.relative_to(shared) for p in (shared / folder).rglob("*.npz")
    ):
        raise ValueError("Require the same 5 handcrafted and 135 temporal artifacts")
    for path in paths:
        with np.load(root / path) as current, np.load(shared / path) as reference:
            if set(current.files) != set(reference.files):
                raise ValueError(f"Different artifact schema: {path}")
            for field in set(reference.files) - {"vectors"}:
                np.testing.assert_array_equal(current[field], reference[field])
            result[str(path)] = bool(np.array_equal(current["vectors"], reference["vectors"]))
    caches = [
        torch.load(x / "condition_embeddings.pt", map_location="cpu", weights_only=False)
        for x in (cache, reference_cache)
    ]
    for key in ("participant_ids", "conditions", "presentation_positions", "targets"):
        np.testing.assert_array_equal(caches[0][key], caches[1][key])
    for name in ("eeg", "ecg", "eye", "head", "video"):
        for field in ("embeddings", "masks"):
            result[f"{field}/{name}"] = torch.equal(*(item[field][name] for item in caches))
        windows = [
            torch.load(
                x / "window_embeddings" / f"{name}.pt", map_location="cpu", weights_only=False
            )
            for x in (cache, reference_cache)
        ]
        for field in ("valid", "values"):
            result[f"window/{field}/{name}"] = bool(
                np.array_equal(*(item[field] for item in windows))
            )
    (root / "encoder_verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"Identical arrays: {sum(result.values())}/{len(result)}")
    if not all(result.values()):
        raise SystemExit("Array differences found. See encoder_verification.json")
