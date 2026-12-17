"""Run the locked Windows-side RQ2 representation track."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from mac.config import load_config  # noqa: E402
from mac.windows_rq2_representations import prepare_contract, run_windows_rq2  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--shared-root",
        default=PROJECT_ROOT / "artifacts/rq2_shared",
        help="Shared Windows/WSL hand-off root",
    )
    parser.add_argument(
        "--config",
        default=str(PROJECT_ROOT / "configs" / "project.yaml"),
        help="Windows project configuration",
    )
    parser.add_argument(
        "--run-id",
        default="windows_rq2_fmq9_20260822",
        help="Stable Windows run identifier",
    )
    parser.add_argument("--source-root", type=Path, help="Local alignment project with artifacts/")
    parser.add_argument("--raw-root", type=Path)
    parser.add_argument("--labels-root", type=Path)
    parser.add_argument("--contract-only", action="store_true")
    arguments = parser.parse_args()
    config = load_config(arguments.config)
    for name in ("raw_root", "labels_root"):
        value = getattr(arguments, name)
        if value:
            config.data["paths"][name] = str(value.resolve())
    if arguments.contract_only:
        bundle = prepare_contract(config, arguments.shared_root, source_root=arguments.source_root)
        print(f"contract_hash: {bundle.contract_hash}")
        return 0
    result = run_windows_rq2(config, arguments.shared_root, arguments.run_id, source_root=arguments.source_root)
    print(f"WINDOWS_DONE: {result['bundle'].shared_root / 'windows_results' / 'WINDOWS_DONE.json'}")
    print(f"contract_hash: {result['bundle'].contract_hash}")
    print(f"representation_index_rows: {len(result['outputs']['index'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
