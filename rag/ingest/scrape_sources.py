"""Build a local curated sustainability corpus from trusted source notes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List


def load_curated_sources() -> List[Dict[str, Any]]:
    """Load trusted source summaries stored locally for offline demos."""

    base_dir = Path(__file__).resolve().parent
    source_path = base_dir / "trusted_sources.json"
    return json.loads(source_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    print(json.dumps(load_curated_sources(), indent=2))
