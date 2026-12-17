"""Fold-matched descriptive analyses for Tables 5.8–5.9 and C.8–C.15."""

from pathlib import Path

import pandas as pd

from .specification import CONDITIONS, FEATURES, OUTCOMES, PARTICIPANTS
from .statistics import association


def matched_groups(frame, folds):
    keys = pd.MultiIndex.from_product([PARTICIPANTS, CONDITIONS])
    data = frame.set_index(["participant_id", "condition"], verify_integrity=True)
    if len(data) != len(keys) or len(keys.difference(data.index)):
        raise ValueError("Expected the complete FMQ-9 grid")
    data = data.reindex(keys)
    data.index.names = ["participant_id", "condition"]
    tests = folds.query("role == 'test'").set_index("test_participant", verify_integrity=True)
    if set(tests.index) != set(PARTICIPANTS):
        raise ValueError("Every participant must be held out once")
    for participant, fold in tests.iterrows():
        ids = fold.train_participants.split(";")
        if (
            len(ids) != 7
            or fold.participant != participant
            or set(ids + [participant, fold.validation_participant]) != set(PARTICIPANTS)
        ):
            raise ValueError("Invalid 7/1/1 split or test leakage")
        yield participant, data.loc[participant], data.loc[ids]


def analyze_residuals(frame: pd.DataFrame, folds: pd.DataFrame, output: Path):
    output.mkdir(parents=True, exist_ok=True)

    def save(name, table):
        table.to_csv(output / (name + ".csv"), index=False)

    for target in OUTCOMES:
        y = frame[target + "_raw"]
        if not y.isin(range(1, 8)).all():
            raise ValueError("Ratings must be integers on the original scale")
    correlations, references, head = [], [], []
    for person, test, train in matched_groups(frame, folds):
        by_condition = train.groupby(level="condition")
        for feature in FEATURES:
            column = feature + "_analysis"
            x = test[column]
            adjusted = x - by_condition[column].mean()
            for target in OUTCOMES:
                raw = target + "_raw"
                y = test[raw]
                # Integer numerators preserve exact ties in ranks.
                residual = 7 * y - by_condition[raw].sum()
                for kind, a, b in (
                    ("original", x, y),
                    ("residual", x, residual),
                    ("both_adjusted", adjusted, residual),
                ):
                    stats = association(a.to_numpy(), b.to_numpy(), test.index.to_numpy())
                    correlations.append(
                        dict(
                            participant=person,
                            feature=feature,
                            target=target,
                            adjustment=kind,
                            **stats,
                        )
                    )
            speed = test["head_mean_angular_speed_analysis"]
            if feature in (
                "gaze_mean_angular_velocity",
                "eeg_alpha_power",
                "eeg_beta_power",
                "eeg_theta_power",
            ):
                head.append(
                    dict(
                        participant=person,
                        feature=feature,
                        pearson=x.corr(speed),
                        spearman=x.corr(speed, method="spearman"),
                    )
                )
        y = test.relaxation_raw
        anchor = by_condition.relaxation_raw.mean()
        errors = y - anchor
        # Both personal references are retrospective, excluding the current condition.
        for method, estimate in {
            "condition_mean": anchor,
            "training_median": train.relaxation_raw.median(),
            "personal_mean": (y.sum() - y) / 8,
            "anchor_plus_offset": (anchor + (errors.sum() - errors) / 8).clip(1, 7),
        }.items():
            references.append(dict(person=person, method=method, mae=(y - estimate).abs().mean()))
    individual = pd.DataFrame(correlations)
    save("correlations", individual)
    stats = []
    for (feature, target, kind), group in individual.groupby(
        ["feature", "target", "adjustment"], sort=False
    ):
        r = group.spearman_rho.dropna()
        stats.append(
            dict(
                feature=feature,
                target=target,
                adjustment=kind,
                exposures=int(group.n_valid_pairs.sum()),
                estimable=len(r),
                positive=(r > 0).sum(),
                negative=(r < 0).sum(),
                zero=(r == 0).sum(),
                median=r.median(),
                q25=r.quantile(0.25),
                q75=r.quantile(0.75),
            )
        )
    save("summary", pd.DataFrame(stats))
    save("head_associations", pd.DataFrame(head))
    save("personal_references", pd.DataFrame(references).groupby("method").mae.mean().reset_index())
    grid = frame.pivot(
        index="participant_id", columns="condition", values="relaxation_raw"
    ).to_numpy()
    centered = grid - grid.mean()
    rows, cols = centered.mean(axis=1, keepdims=True), centered.mean(axis=0, keepdims=True)
    sums = pd.Series(
        {
            "participant": 9 * (rows**2).sum(),
            "condition": 9 * (cols**2).sum(),
            "remaining": ((centered - rows - cols) ** 2).sum(),
        },
        name="ss",
    )
    save(
        "decomposition",
        sums.rename_axis("component")
        .reset_index()
        .assign(share_pct=100 * sums.values / sums.sum()),
    )
    flow = frame.video_mean_optical_flow_raw
    dev = flow - flow.groupby(frame.participant_id).transform("mean")
    save(
        "condition_profile",
        frame.assign(flow_deviation=dev, above_mean=dev > 0)
        .groupby("condition")
        .agg(
            relaxation=("relaxation_raw", "mean"),
            discomfort=("discomfort_raw", "mean"),
            deviation=("flow_deviation", "mean"),
            above_mean=("above_mean", "sum"),
        )
        .reset_index(),
    )
    save(
        "illustrative_cases",
        frame.loc[
            frame.participant_id.isin(["P007", "P009", "P015"]),
            [
                "participant_id",
                "condition",
                "relaxation_raw",
                "discomfort_raw",
                "head_mean_angular_speed_raw",
            ],
        ],
    )
    save(
        "physiology",
        frame[["ecg_mean_hr_raw", "ecg_rmssd_raw"]].agg(["count", "median"]).reset_index(),
    )
