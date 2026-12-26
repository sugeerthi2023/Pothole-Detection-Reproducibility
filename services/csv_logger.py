"""Thread-safe daily CSV event logger; preserves the original CSVLogger API."""
import csv
import logging
import os
import threading
from datetime import datetime, timezone

logger = logging.getLogger("CitySense.CSVLogger")

class CSVLogger:
    HEADERS = ["timestamp", "event_type", "pole_id", "camera", "confidence",
               "lifecycle_state", "team", "remarks"]

    def __init__(self, log_dir="logs"):
        self.log_dir = os.path.abspath(log_dir)
        self.headers = list(self.HEADERS)
        self._lock = threading.Lock()
        os.makedirs(self.log_dir, exist_ok=True)

    def _get_daily_filename(self):
        date_str = datetime.now(timezone.utc).strftime("%Y_%m_%d")
        return os.path.join(self.log_dir, f"alerts_{date_str}.csv")

    def _ensure_file_exists(self, filepath):
        if not os.path.exists(filepath) or os.path.getsize(filepath) == 0:
            with open(filepath, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(self.headers)

    def log_event(self, event_type, lifecycle_state, pole_id="N/A", camera="N/A",
                  confidence=0.0, team="N/A", remarks=""):
        try:
            confidence = float(confidence)
        except (TypeError, ValueError):
            confidence = 0.0
        row = [
            datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
            str(event_type), str(pole_id), str(camera), f"{confidence:.4f}",
            str(lifecycle_state), str(team), str(remarks)
        ]
        filepath = self._get_daily_filename()
        try:
            with self._lock:
                self._ensure_file_exists(filepath)
                with open(filepath, "a", newline="", encoding="utf-8") as f:
                    csv.writer(f).writerow(row)
        except OSError:
            logger.exception("Failed to write CSV event: %s", filepath)
