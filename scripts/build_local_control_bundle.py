"""Fit an opt-in 10 s control model in a new local directory. Does not start Unity."""

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import pandas as pd
import yaml

from mac.config import load_config
from mac.adaptive.control.settings import DEFAULT_ADAPTIVE_CONTROL_CONFIG
from mac.models.realtime_multimodal import fit_realtime_multimodal_window_model


def build(features: Path, output: Path, profile: Path):
    profile = profile.resolve(strict=True)
    config = load_config()
    frame = pd.read_csv(features)
    targets = ["relaxation", "discomfort"]
    if not frame[targets].apply(lambda x: x.between(0, 1)).all().all():
        raise ValueError("Both ratings must be present and normalized to [0,1]")
    bundle = fit_realtime_multimodal_window_model(
        frame,
        targets,
        seed=int(config.get("modeling.random_seed")),
        config=config,
    )
    settings = yaml.safe_load(DEFAULT_ADAPTIVE_CONTROL_CONFIG.read_text(encoding="utf-8"))
    template = (
        DEFAULT_ADAPTIVE_CONTROL_CONFIG.parent
        / "adaptive_models/realtime_multimodal_window_v1/manifest.json"
    )
    manifest = json.loads(template.read_text())
    if set(manifest["required_modalities"]) - set(bundle["modalities"]):
        raise ValueError("Missing a required control modality")
    output.mkdir(parents=True, exist_ok=False)
    directory = output / "models" / manifest["bundle_id"]
    directory.mkdir(parents=True)
    model = directory / "model.joblib"
    joblib.dump(bundle, model)
    manifest.pop("created_at", None)
    manifest["model_files"]["full"] = {
        "path": model.name,
        "sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
    }
    manifest["training_features_sha256"] = hashlib.sha256(features.read_bytes()).hexdigest()
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    settings["models"]["registry_path"] = "models"
    settings["profile_path"] = str(profile)
    path = output / "adaptive-control.local.yaml"
    path.write_text(yaml.safe_dump(settings), encoding="utf-8")
    print(
        f"{len(frame)} training windows, {len(bundle['feature_columns'])} features, config {path}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.features, args.output, args.profile)
