"""On-disk generation cache.

This single artifact does triple duty:
  * budget protection — an already-recorded key is never re-billed;
  * crash safety — a mid-run failure doesn't re-charge completed samples;
  * reproducibility — the committed cache is the source the ReplayBackend serves,
    so the grader reproduces real generations with no API key.

Keyed by f"{property_id}:{strategy}". Committed to the repo (synthetic copy, no
secrets).
"""

from __future__ import annotations

import json
from pathlib import Path

DEFAULT_PATH = Path(__file__).resolve().parents[2] / "data" / "generations.json"


class GenerationCache:
    def __init__(self, path: Path = DEFAULT_PATH):
        self.path = Path(path)
        self._data: dict[str, str] = {}
        if self.path.exists():
            self._data = json.loads(self.path.read_text())

    def has(self, key: str) -> bool:
        return key in self._data

    def get(self, key: str) -> str:
        return self._data[key]

    def put(self, key: str, completion: str) -> None:
        self._data[key] = completion
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self._data, indent=2, ensure_ascii=False))

    def keys(self) -> list[str]:
        return sorted(self._data)
