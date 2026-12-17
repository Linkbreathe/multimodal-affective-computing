"""Orchestrate the thesis experiments using local inputs and an isolated output tree."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "artifacts/thesis"


def invoke(module, *args, python=sys.executable):
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(map(str, (ROOT / "src", ROOT, env.get("PYTHONPATH", ""))))
    env.update(
        MPLBACKEND="Agg",
        HF_HUB_OFFLINE="1",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    subprocess.run([python, "-m", module, *map(str, args)], check=True, cwd=ROOT, env=env)


def probes(root, cache, source):
    audit = root / "rq3"
    for dest, mode in [(audit / "dry_run", "dry-run"), (audit, "full"), (root / "recheck", "full")]:
        invoke(
            "analysis.thesis.run_representation_audit",
            "--shared-root",
            root,
            "--cache-root",
            cache,
            "--windows-project-root",
            source,
            "--audit-root",
            dest,
            "--mode",
            mode,
            "--fold",
            2,
        )
    invoke(
        "analysis.thesis.verify_representation_audit",
        "--audit-root",
        audit,
        "--reproduction-root",
        root / "recheck",
    )
    args = ("--a1-root", audit, "--audit-root", audit / "source_group_audit")
    for mode in ("dry-run", "full"):
        invoke("analysis.thesis.run_source_group_audit", "--mode", mode, *args)
    invoke("analysis.thesis.verify_source_group_audit", *args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = (
        "inputs",
        "rq1",
        "encoders",
        "rq2",
        "ablation",
        "single",
        "diagnostics",
        "rq3",
        "posthoc",
        "verify",
    )
    parser.add_argument(
        "--stage", choices=("all", "prepare", "fit", "verify-encoders", *stages), default="all"
    )
    parser.add_argument("--run", required=True, help="New run name under artifacts/thesis/")
    for name in (
        "shared-root",
        "source-root",
        "cache-root",
        "labels-root",
        "thesis-root",
        "feature-file",
        "reference-texture",
        "reference-cache",
        "paper",
        "ecg-weights",
        "eye-weights",
    ):
        parser.add_argument("--" + name, type=lambda s: Path(s).resolve())
    parser.add_argument(
        "--raw-root", type=lambda s: Path(s).resolve(), default=ROOT / "data/waterlilies"
    )
    parser.add_argument(
        "--extract-embeddings", action="store_true", help="Run the frozen encoders locally"
    )
    parser.add_argument(
        "--retrain", action="store_true", help="Recompute dynamic texture and train all 135 CNNs"
    )
    parser.add_argument(
        "--features-python", default=sys.executable, help="Interpreter with NeuroKit2 and pyxdf"
    )
    args = parser.parse_args()
    if args.reference_texture and args.stage != "fit":
        parser.error("--reference-texture applies to --stage fit only")
    if args.stage == "all" and not args.extract_embeddings and not args.cache_root:
        parser.error("Provide --cache-root or --extract-embeddings")
    root = (RUNS / args.run).resolve()
    if root.parent != RUNS.resolve() or root.name != args.run:
        parser.error("--run must be a single directory name")
    if args.stage not in ("all", "inputs", "prepare") and not root.is_dir():
        parser.error("Initialize this run with --stage inputs first")
    combined = root / "combined"
    shared, source = args.shared_root, args.source_root
    if args.extract_embeddings or args.stage == "encoders":
        if args.cache_root:
            parser.error("Use a new local encoder output or --cache-root, not both")
        args.cache_root = root / "encoders"
    cache = args.cache_root

    def need(*names):
        for name in names:
            value = getattr(args, name)
            if value is None or not value.exists():
                parser.error(f"Missing local input --{name.replace('_', '-')}")

    for stage in stages if args.stage == "all" else (args.stage,):
        print(f"Starting {stage} in {root}", flush=True)
        if stage == "verify-encoders":
            from .verify import verify_encoders

            need("shared_root", "cache_root", "reference_cache")
            verify_encoders(root, shared, cache, args.reference_cache)
        elif stage == "fit":
            from .inputs import fit_native

            fit_native(root, args.reference_texture)
        elif stage in ("inputs", "prepare"):
            from .inputs import retrain, verify_rebuild

            need("shared_root", "source_root", "labels_root", "raw_root")
            root.mkdir(parents=True, exist_ok=False)
            if stage == "prepare":
                from .inputs import prepare_native

                prepare_native(shared, source, args.raw_root, args.labels_root, root)
            elif args.retrain:
                retrain(shared, source, args.raw_root, args.labels_root, root)
            else:
                verify_rebuild(shared, source, args.raw_root, args.labels_root, root / "rebuilt")
                for name in ("contract", "windows_results"):
                    shutil.copytree(shared / name, root / name)
        elif stage == "rq1":
            from .inputs import questionnaire

            need("labels_root")
            out = root / "rq1"
            ratings = questionnaire(args.labels_root, out)
            invoke(
                "analysis.thesis.rq1_subjective_analysis",
                ratings,
                out,
                out / "means.png",
                out / "means.pdf",
            )
        elif stage == "encoders":
            if args.stage == "all" and not args.extract_embeddings:
                continue
            need("source_root", "raw_root", "eye_weights", "ecg_weights")
            align = source / "artifacts/cross_project_alignment_2026-07-16/alignment_contract"
            cache.mkdir(exist_ok=False)
            invoke(
                "scripts.build_relax_alignment_cache",
                "--raw-root",
                args.raw_root,
                "--labels",
                align / "condition_labels.csv",
                "--windows",
                align / "windows.csv",
                "--mask-manifest",
                align / "shared_modality_masks.csv",
                "--project-a-window-features",
                align / "project_a_window_features_masked.csv",
                "--eye-weights",
                args.eye_weights,
                "--ecg-weights",
                args.ecg_weights,
                "--require-cuda",
                "--output",
                cache / "condition_embeddings.pt",
            )
        elif stage == "rq2":
            need("cache_root")
            if (root / "wsl_results").exists() or combined.exists():
                raise FileExistsError("Use a new run to avoid mixing predictions")
            invoke(
                "scripts.run_rq2_wsl",
                "--shared-root",
                root,
                "--cache-root",
                cache,
                "--output-root",
                root / "wsl_results",
            )
        elif stage in ("ablation", "single"):
            name = "modality_ablation" if stage == "ablation" else "single_modality"
            invoke(
                "scripts.run_rq2_" + name, "--shared-root", root, "--output-dir", combined / name
            )
        elif stage == "diagnostics":
            from . import diagnostics, full_five_vs_single_modality, median_baselines

            median_baselines.run(root)
            diagnostics.run(combined, root / "diagnostics")
            full_five_vs_single_modality.run(combined / "single_modality", root / "diagnostics")
        elif stage == "rq3":
            need("source_root", "cache_root")
            probes(root, cache, source)
        elif stage == "posthoc":
            import pandas as pd
            from mac.analysis.participant_exploration.residuals import analyze_residuals

            features = args.feature_file or root / "features/participant_condition_features.csv"
            if not args.feature_file:
                need("thesis_root", "labels_root", "raw_root")
                invoke(
                    "mac.analysis.participant_exploration",
                    "run",
                    "--raw-root",
                    args.raw_root,
                    "--thesis-root",
                    args.thesis_root,
                    "--labels-root",
                    args.labels_root,
                    "--output-dir",
                    root / "features",
                    python=args.features_python,
                )
            frame = pd.read_csv(features)
            manifest = pd.read_csv(root / "contract/condition_manifest.csv")
            aligned = frame.merge(
                manifest,
                left_on=["participant_id", "condition"],
                right_on=["participant", "condition"],
                validate="one_to_one",
            )
            for target in ("relaxation", "discomfort"):
                if (
                    len(aligned) != 81
                    or not (aligned[target + "_raw"] - 1 - 6 * aligned["normalized_" + target])
                    .abs()
                    .lt(1e-6)
                    .all()
                ):
                    raise ValueError(f"{target} ratings differ from frozen contract")
            analyze_residuals(frame, pd.read_csv(root / "contract/folds.csv"), root / "posthoc")
        elif stage == "verify":
            from .verify import verify

            need("shared_root")
            verify(root, shared, args.paper)


if __name__ == "__main__":
    main()
