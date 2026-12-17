"""Reconstruct the questionnaire and verify the FMQ-9 hand-off without editing it."""

from pathlib import Path
import json

import pandas as pd

from mac.config import load_config
from mac.data.labels import parse_condition_labels, find_painting_workbook
from mac.windows_rq2_representations import (
    CONTRACT_FILENAMES,
    file_sha256,
    load_contract_hash,
    prepare_contract,
)
from scripts.run_rq2_wsl import EXPECTED_CONTRACT_HASH


def questionnaire(labels: Path, output: Path) -> Path:
    config = load_config()
    rows = parse_condition_labels(
        labels,
        config.participants,
        config.get("conditions.intensities"),
        config.get("conditions.frequencies"),
    )
    frame = pd.DataFrame(rows).rename(
        columns={
            "condition": "condition_id",
            "presentation_position": "presentation_order",
            "intensity": "intensity_value",
            "frequency": "frequency_value",
            "arousal_raw": "activation_raw",
        }
    )
    for name in ("frequency", "intensity"):
        frame[name + "_level"] = frame[name + "_index"] + 1
    output.mkdir(parents=True, exist_ok=True)
    source = output / "ratings.csv"
    frame.to_csv(source, index=False)
    (output / "workbook.sha256").write_text(file_sha256(find_painting_workbook(labels)) + "\n")
    return source


def verify_rebuild(shared: Path, source: Path, raw: Path, labels: Path, destination: Path):
    reference = shared / "contract"
    if load_contract_hash(reference) != EXPECTED_CONTRACT_HASH:
        raise ValueError("Reference hand-off differs from the frozen FMQ-9 contract")
    config = load_config()
    config.data["paths"].update(raw_root=str(raw.resolve()), labels_root=str(labels.resolve()))
    bundle = prepare_contract(config, destination, source_root=source)
    rebuilt = bundle.contract_dir
    for name in CONTRACT_FILENAMES:
        if (
            name.endswith(".csv")
            and (reference / name).read_bytes() != (rebuilt / name).read_bytes()
        ):
            raise ValueError(f"Rebuilt {name} differs from the archived contract")
    provenance = {}
    payloads = []
    for kind, directory in (("archived", reference), ("rebuilt", rebuilt)):
        payload = json.loads((directory / "rq2_contract.json").read_text())
        module = payload["source_audit"]["source_sha256"].pop("dynamic_texture_module")
        if module not in KNOWN_TEXTURE_HASHES:
            raise ValueError(f"Unknown dynamic texture implementation in {kind} contract")
        provenance[kind] = dict(
            contract_hash=load_contract_hash(directory),
            dynamic_texture_module=module,
            project=payload["environment_boundary"].pop("windows_project_root"),
        )
        payloads.append(payload)
    if payloads[0] != payloads[1]:
        raise ValueError("Contract changed beyond the two audited provenance fields")
    (destination / "equivalence.json").write_text(json.dumps(provenance, indent=2) + "\n")
    return bundle


# Audited import-path migration. Any new implementation requires a fresh review.
KNOWN_TEXTURE_HASHES = {
    "18a8cf9babba3c9307f0e0cc51596afd0f5c55ac2e5badd965722cd20ad70648",
    "c59a2d09806b8d56cf546974bc026e2b57c8f45da160209e018fd1348580fd2b",
}


def retrain(shared: Path, source: Path, raw: Path, labels: Path, output: Path):
    """Use archived experimental identity only after exact input equivalence.

    The new module digest and source inventory stay in the freshly trained artifacts.
    The rebuilt contract, with its own separate hash, is kept under rebuilt/.
    """
    from dataclasses import replace
    import shutil
    from mac.windows_rq2_representations import export_windows_representations

    bundle = verify_rebuild(shared, source, raw, labels, output / "rebuilt")
    reference = shutil.copytree(shared / "contract", output / "contract")
    if load_contract_hash(reference) != EXPECTED_CONTRACT_HASH:
        raise ValueError("Reference changed during export")
    results = output / "windows_results"
    results.mkdir()
    fitted = replace(
        bundle,
        shared_root=output,
        results_dir=results,
        contract_dir=reference,
        contract_hash=EXPECTED_CONTRACT_HASH,
        contract=json.loads((reference / "rq2_contract.json").read_text()),
    )
    export_windows_representations(fitted, "mac_fmq9_retrained")


# These intermediate frames retain the precision of the original in-memory inputs.
# A CSV hand-off avoids pickled Python objects and OS-specific paths.
FRAMES = (
    "labels",
    "source_windows",
    "common_windows",
    "base_features",
    "window_manifest",
    "condition_manifest",
    "folds",
    "anchors",
)


def prepare_native(shared: Path, source: Path, raw: Path, labels: Path, output: Path):
    """Precompute the I/O-heavy part on the machine that stores the frames."""
    import shutil
    from mac.windows_rq2_representations import build_dynamic_texture_table

    bundle = verify_rebuild(shared, source, raw, labels, output / "rebuilt")
    shutil.copytree(shared / "contract", output / "contract")
    build_dynamic_texture_table(bundle)
    handoff = output / "prepared"
    handoff.mkdir()
    files = {}
    for name in FRAMES:
        path = handoff / f"{name}.csv"
        getattr(bundle, name).to_csv(path, index=False)
        files[path.name] = file_sha256(path)
    texture = bundle.results_dir / "cache/dynamic_texture_v1_window.csv"
    files[texture.name] = file_sha256(texture)
    shutil.copyfile(texture, handoff / texture.name)
    (handoff / "manifest.json").write_text(
        json.dumps(
            {
                "files": files,
                "source_hashes": bundle.source_hashes,
                "inventory": bundle.inventory,
                "rebuilt_hash": bundle.contract_hash,
            },
            indent=2,
        )
        + "\n"
    )


def load_prepared(output: Path):
    """Check all staged inputs before native fitting, including the original contract."""
    from mac.windows_rq2_representations import ContractBundle, repo_root

    prepared, locked = output / "prepared", output / "contract"
    meta = json.loads((prepared / "manifest.json").read_text())
    texture = "dynamic_texture_v1_window.csv"
    if (
        load_contract_hash(locked) != EXPECTED_CONTRACT_HASH
        or load_contract_hash(output / "rebuilt/contract") != meta["rebuilt_hash"]
    ):
        raise ValueError("Staged contract changed")
    for filename in [*(f"{key}.csv" for key in FRAMES), texture]:
        if file_sha256(prepared / filename) != meta["files"][filename]:
            raise ValueError(f"Staged input changed: {filename}")
    frames = {
        name: pd.read_csv(prepared / f"{name}.csv", float_precision="round_trip") for name in FRAMES
    }
    return ContractBundle(
        **frames,
        repo_root=repo_root(),
        raw_root=output / "prepared",
        shared_root=output,
        results_dir=output / "windows_results",
        contract_dir=locked,
        contract_hash=EXPECTED_CONTRACT_HASH,
        source_hashes=meta["source_hashes"],
        inventory=meta["inventory"],
        contract=json.loads((locked / "rq2_contract.json").read_text()),
    )


def compare_texture(recomputed: Path, reference: Path) -> float:
    """Check all descriptor values before using a platform-specific decimal archive."""
    import numpy as np
    from mac.windows_rq2_representations import DYNAMIC_TEXTURE_COLUMNS

    keys = ["participant", "condition", "condition_window_index"]
    frames = [
        pd.read_csv(p, float_precision="round_trip").set_index(keys, verify_integrity=True)
        for p in (recomputed, reference)
    ]
    a, b = frames
    if len(a) != 545 or not a.index.equals(b.index) or not a.columns.equals(b.columns):
        raise ValueError("Dynamic texture keys or columns differ")
    if not (a.video_dynamic_validity.eq(1).all() and b.video_dynamic_validity.eq(1).all()):
        raise ValueError("Invalid dynamic texture window")
    error = np.abs(
        a[list(DYNAMIC_TEXTURE_COLUMNS)].to_numpy() - b[list(DYNAMIC_TEXTURE_COLUMNS)].to_numpy()
    )
    if not np.isfinite(error).all() or error.max() > 1e-12:
        raise ValueError("Dynamic texture values differ beyond numerical precision")
    return float(error.max())


def fit_native(output: Path, reference: Path | None = None):
    import shutil
    from mac.windows_rq2_representations import export_windows_representations

    bundle = load_prepared(output)
    name = "dynamic_texture_v1_window.csv"
    computed = output / "prepared" / name
    selected = reference or computed
    audit = dict(
        archived=reference is not None,
        computed_sha256=file_sha256(computed),
        selected_sha256=file_sha256(selected),
        max_abs_error=compare_texture(computed, selected),
    )
    bundle.results_dir.mkdir(exist_ok=False)
    cache = bundle.results_dir / "cache"
    cache.mkdir()
    shutil.copyfile(selected, cache / name)
    if file_sha256(cache / name) != audit["selected_sha256"]:
        raise ValueError("Texture source changed while staging")
    (cache / "texture_check.json").write_text(json.dumps(audit, indent=2) + "\n")
    export_windows_representations(bundle, "mac_fmq9_native")
