#!/usr/bin/env python3
"""Exploratory paired comparison: Full-five Frozen Simplex vs each single-modality
configuration, on FMQ-9, using the package's primary aggregation.

Step 1 validates the pipeline by reproducing the package's published
modality-only gains and deletion costs from oof_predictions.csv.
Step 2 computes the new paired contrast Full-five - modality-only.
"""

import csv
import json
import math
import random
import zlib
from pathlib import Path
from collections import defaultdict


SCALE = 6.0  # normalized error -> 1-7 rating points
B = 10000
SEED = 20260913


def run(PKG: Path, destination: Path):
    # ---------------------------------------------------------------- load OOF
    rows = []
    with open(f"{PKG}/oof_predictions.csv", newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            rows.append(r)
    print(f"oof rows: {len(rows)}")
    models = sorted({r["model_id"] for r in rows})
    print("models:", models)

    # average the three seeds' final predictions within model/target/participant/condition
    pred = defaultdict(list)  # (model,target,pid,cond) -> [final_prediction]
    truth = {}  # (target,pid,cond) -> true_rating
    anchor = {}  # (target,pid,cond) -> condition_only_prediction
    for r in rows:
        k = (r["model_id"], r["target"], r["participant"], r["condition"])
        pred[k].append(float(r["final_prediction"]))
        t = (r["target"], r["participant"], r["condition"])
        truth[t] = float(r["true_rating"])
        anchor[t] = float(r["condition_only_prediction"])

    seedcounts = {len(v) for v in pred.values()}
    if seedcounts != {3} or len(
        {(r["model_id"], r["target"], r["participant"], r["condition"], r["seed"]) for r in rows}
    ) != len(rows):
        raise ValueError("Incomplete or duplicated seed predictions")

    def participant_mae(model, target):
        """mean |avg_pred - truth| over that participant's conditions, in rating points."""
        per = defaultdict(list)
        for (m, tg, pid, cond), vals in pred.items():
            if m == model and tg == target:
                per[pid].append(abs(sum(vals) / len(vals) - truth[(tg, pid, cond)]))
        return {pid: SCALE * sum(e) / len(e) for pid, e in per.items()}

    def anchor_mae(target):
        per = defaultdict(list)
        for (tg, pid, cond), a in anchor.items():
            if tg == target:
                per[pid].append(abs(a - truth[(tg, pid, cond)]))
        return {pid: SCALE * sum(e) / len(e) for pid, e in per.items()}

    PARTS = sorted({p for (_, _, p, _) in pred})
    TARGETS = ["relaxation", "discomfort"]
    MODS = [("EEG", "eeg"), ("ECG", "ecg"), ("Eye", "eye"), ("Head", "head"), ("Video", "video")]
    print(f"participants: {len(PARTS)} {PARTS}")

    def boot(diffs, seed):
        """percentile 95% bootstrap over participants"""
        rng = random.Random(seed)
        n = len(diffs)
        means = []
        for _ in range(B):
            means.append(sum(diffs[rng.randrange(n)] for _ in range(n)) / n)
        means.sort()
        lo = means[int(math.floor(0.025 * (B - 1)))]
        hi = means[int(math.ceil(0.975 * (B - 1)))]
        return lo, hi

    # ---------------------------------------------------------------- step 1: validate
    published = {}
    with open(f"{PKG}/aggregate_comparisons.csv", newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            published[(r["modality"], r["target"])] = r
    print("\naggregate_comparisons columns:", list(next(iter(published.values())).keys()))

    print("\n--- validation: recomputed vs published (rating points) ---")
    maxdev = 0.0
    for target in TARGETS:
        amae = anchor_mae(target)
        full = participant_mae("frozen_simplex_full5", target)
        for name, slug in MODS:
            only = participant_mae(f"frozen_simplex_{slug}_only", target)
            wo = participant_mae(f"frozen_simplex_no_{slug}", target)
            gain = sum(only[p] - amae[p] for p in PARTS) / len(PARTS)
            dele = sum(wo[p] - full[p] for p in PARTS) / len(PARTS)
            pr = published[(name, target)]
            pg, pd = float(pr["modality_only_gain"]), float(pr["deletion_cost"])
            maxdev = max(maxdev, abs(gain - pg), abs(dele - pd))
            print(
                f"{target:11s} {name:5s} gain {gain:+.6f} (pub {pg:+.6f})  "
                f"deletion {dele:+.6f} (pub {pd:+.6f})"
            )
    print(f"max |recomputed - published| = {maxdev:.2e}")
    if maxdev >= 1e-9:
        raise ValueError("Aggregate diagnostics disagree with individual predictions")

    # ---------------------------------------------------------------- step 2: new contrast
    print("\n--- Full-five minus modality-only, paired over participants ---")
    out = []
    for target in TARGETS:
        full = participant_mae("frozen_simplex_full5", target)
        for name, slug in MODS:
            only = participant_mae(f"frozen_simplex_{slug}_only", target)
            d = [full[p] - only[p] for p in PARTS]
            mean = sum(d) / len(d)
            tag = zlib.crc32((target + "|" + name).encode("utf-8"))
            lo, hi = boot(d, SEED + tag)
            worse = sum(1 for x in d if x > 0)  # Full-five worse than the single stream
            better = sum(1 for x in d if x < 0)
            out.append(
                dict(
                    target=target,
                    modality=name,
                    full_five_mae=sum(full[p] for p in PARTS) / len(PARTS),
                    modality_only_mae=sum(only[p] for p in PARTS) / len(PARTS),
                    mean_difference=mean,
                    ci_lower=lo,
                    ci_upper=hi,
                    full_five_worse=worse,
                    tie=len(d) - worse - better,
                    full_five_better=better,
                    participant_differences={p: v for p, v in zip(PARTS, d)},
                )
            )
            star = "  <-- interval excludes zero" if (lo > 0 or hi < 0) else ""
            print(
                f"{target:11s} {name:5s} full5 {out[-1]['full_five_mae']:.6f} "
                f"only {out[-1]['modality_only_mae']:.6f} "
                f"diff {mean:+.6f} [{lo:+.6f}, {hi:+.6f}] "
                f"worse/tie/better {worse}/{len(d) - worse - better}/{better}{star}"
            )

    # seed sensitivity for every contrast: does the interval's sign verdict hold?
    print("\n--- bootstrap seed sensitivity (20 seeds per contrast) ---")
    for row in out:
        target, name = row["target"], row["modality"]
        d = list(row["participant_differences"].values())
        verdicts = []
        for s in range(20):
            lo, hi = boot(d, 777000 + 37 * s)
            verdicts.append("excl" if (lo > 0 or hi < 0) else "incl")
        n_excl = verdicts.count("excl")
        print(f"{target:11s} {name:5s} intervals excluding zero: {n_excl}/20")
        row["seed_sensitivity_excluding_zero_of_20"] = n_excl

    with open(destination / "full_five_vs_single_modality.json", "w", encoding="utf-8") as fh:
        json.dump(
            dict(
                aggregation="mean_predictions_then_participant_mae",
                measurement_scale="original_1_to_7_rating_points",
                definition="full_five_MAE - modality_only_MAE; positive = Full-five worse",
                bootstrap_replicates=B,
                bootstrap_seed_base=SEED,
                status="post-hoc exploratory; outside the pre-specified Holm families",
                rows=out,
            ),
            fh,
            indent=2,
        )
    print("\nwrote full_five_vs_single_modality.json")
