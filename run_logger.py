from __future__ import annotations

import json
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

_LOG_LOCK = threading.Lock()


def new_run_id() -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{ts}_{uuid.uuid4().hex[:8]}"


def _append_jsonl(path: Path, record: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False) + "\n"
    with _LOG_LOCK:
        with path.open("a", encoding="utf-8") as f:
            f.write(line)


def log_frame_run(
    result_dict: Dict[str, Any],
    log_dir: Path,
    run_id: Optional[str] = None,
    snapshot_path: Optional[str] = None,
) -> str:
    """Append a complete per-frame audit record (including direct_pass and 0-person frames) to logs/runs.jsonl."""
    rid = run_id or new_run_id()
    record: Dict[str, Any] = {
        "run_id": rid,
        "logged_at": datetime.now(timezone.utc).isoformat(),
        "snapshot_path": snapshot_path,
        **result_dict,
    }
    _append_jsonl(Path(log_dir) / "runs.jsonl", record)
    return rid


def log_vlm_raw_event(log_dir: Path, event: Dict[str, Any]) -> None:
    """Append raw VLM text and validation errors to logs/vlm_raw.jsonl for post-hoc debugging."""
    record = {
        "logged_at": datetime.now(timezone.utc).isoformat(),
        **event,
    }
    _append_jsonl(Path(log_dir) / "vlm_raw.jsonl", record)
