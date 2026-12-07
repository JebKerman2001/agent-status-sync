"""Reader for /tmp/agy_status/*.json hook state files."""

from __future__ import annotations

import json
import os
import tempfile


class AgentStatusReader:
    """Reads per-conversation status JSON files from tmpfs with stat caching."""

    def __init__(self, status_dir: str | None = None):
        self.status_dir = status_dir or os.path.join(tempfile.gettempdir(), "agy_status")
        self._cache: dict[str, tuple[int, int, dict]] = {}

    def read_records(self) -> list[dict]:
        records: list[dict] = []
        if not os.path.isdir(self.status_dir):
            self._cache.clear()
            return records

        seen_paths: set[str] = set()
        try:
            with os.scandir(self.status_dir) as entries:
                for entry in entries:
                    if not entry.name.endswith(".json") or not entry.is_file():
                        continue
                    path = entry.path
                    seen_paths.add(path)
                    try:
                        st = entry.stat()
                        sig = (st.st_mtime_ns, st.st_size)
                        cached = self._cache.get(path)
                        if cached is not None and cached[0] == sig[0] and cached[1] == sig[1]:
                            records.append(cached[2])
                            continue
                        with open(path, "r", encoding="utf-8") as f:
                            data = json.load(f)
                        if isinstance(data, dict) and "state" in data:
                            rec = {
                                "id": entry.name[:-5],
                                "state": data["state"],
                                "ts": float(data.get("ts", 0)),
                                "model": str(data.get("model") or ""),
                                "active_tools": (
                                    data.get("active_tools")
                                    if isinstance(data.get("active_tools"), dict)
                                    else {}
                                ),
                            }
                            self._cache[path] = (sig[0], sig[1], rec)
                            records.append(rec)
                    except Exception:
                        pass
        except OSError:
            pass

        for stale_path in [p for p in self._cache if p not in seen_paths]:
            self._cache.pop(stale_path, None)
        return records
