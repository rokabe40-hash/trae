"""Lightweight JSONL run logger for pipeline observability."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class RunLogger:
    log_dir: Path
    run_id: str
    enabled: bool = True
    path: Path | None = None

    def __init__(self, log_dir: str = "logs", run_id: str | None = None, enabled: bool = True):
        self.log_dir = Path(log_dir)
        self.run_id = run_id or time.strftime("%Y%m%d_%H%M%S")
        self.enabled = enabled
        self.path = None

        if not self.enabled:
            return

        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.log_dir / f"run_{self.run_id}.jsonl"

    def event(self, name: str, data: dict[str, Any] | None = None) -> None:
        if not self.enabled or not self.path:
            return
        payload = {
            "ts": time.time(),
            "event": name,
        }
        if data:
            payload.update(data)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=True) + "\n")
