"""Hash local archived results without changing the historical migration manifest."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "artifacts" / "legacy"
OUTPUT = ARCHIVE / "inventory.local.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    records = []
    for path in sorted(ARCHIVE.rglob("*")):
        relative = path.relative_to(ARCHIVE)
        if relative.as_posix() in {"README.md", "manifest.json", OUTPUT.name}:
            continue
        if path.is_symlink() or not path.is_file():
            continue
        records.append(
            {
                "path": relative.as_posix(),
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
        )
    payload = {
        "schema_version": "1.0.0",
        "scope": "Paths relative to artifacts/legacy",
        "files": records,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(records)} legacy records to {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
