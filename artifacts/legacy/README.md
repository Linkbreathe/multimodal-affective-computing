# Archived results

The current thesis run lives in `artifacts/thesis/`. The folders here hold earlier
work and are optional for replay. Some files refer to their original locations.

| Folder | Contents |
| --- | --- |
| `reports/` and `figures/` | Earlier fusion reports and rating distributions |
| `supplementary/` and `docs/supplementary/` | Frozen participant analyses and case notes |
| `models/` and `model-cards/` | Historical real-time model and its training record |
| `docs/` | Previous reviews and validation notes |
| `validation/` | Superseded training attempts and logs |
| `exports/` | Earlier result bundles |

Keep participant data, models and exports local. The historical `manifest.json`
describes the original migration. Run `python scripts/export_legacy_manifest.py`
from the repository root to hash the current archive into `inventory.local.json`.
