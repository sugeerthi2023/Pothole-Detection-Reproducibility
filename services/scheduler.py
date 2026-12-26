"""Daytime scheduler for the pothole-only monitoring project."""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

import yaml

logger = logging.getLogger("Pothole.Scheduler")


class PotholeScheduler:
    """Trigger the pothole inference pipeline at configured local times.

    Expected schedule.yaml structure:
        day_pothole_tests:
          models:
            - pothole.pt
          times: ["07:00", "10:00", "13:00", "16:00"]

    Automatic scheduling is intentionally disabled when TEST_MODE is true.
    A manual run can still be requested through run_pothole_now().
    """

    def __init__(
        self,
        config_path: str = "schedule.yaml",
        app_config_path: str = "app_config.yaml",
        poll_interval_seconds: float = 5.0,
    ) -> None:
        self.project_root = Path(__file__).resolve().parent.parent
        self.schedule_config_path = self._resolve_path(config_path)
        self.app_config_path = self._resolve_path(app_config_path)
        self.poll_interval_seconds = max(1.0, float(poll_interval_seconds))

        self.schedule_config = self._load_yaml(self.schedule_config_path)
        self.app_config = self._load_yaml(self.app_config_path)

        runtime = self.app_config.get("runtime", {}) or {}
        self.test_mode = bool(runtime.get("TEST_MODE", True))

        pothole_schedule = self.schedule_config.get("day_pothole_tests", {}) or {}
        self.times = self._validate_times(pothole_schedule.get("times", []))
        self.models = pothole_schedule.get("models", ["pothole.pt"])

        self.trigger_callback: Optional[Callable[[str], None]] = None
        self.is_running = False
        self.last_triggered_minute: Optional[str] = None

    def _resolve_path(self, path: str | Path) -> Path:
        candidate = Path(path).expanduser()
        if not candidate.is_absolute():
            candidate = self.project_root / candidate
        return candidate.resolve()

    @staticmethod
    def _load_yaml(path: Path) -> dict:
        try:
            with path.open("r", encoding="utf-8") as file:
                content = yaml.safe_load(file) or {}
            if not isinstance(content, dict):
                raise ValueError("YAML root must be a mapping.")
            return content
        except FileNotFoundError:
            logger.warning("Configuration file not found: %s", path)
            return {}
        except (OSError, yaml.YAMLError, ValueError) as exc:
            logger.error("Could not read configuration %s: %s", path, exc)
            raise

    @staticmethod
    def _validate_times(values) -> list[str]:
        if not isinstance(values, list):
            raise ValueError("day_pothole_tests.times must be a YAML list.")

        validated = []
        for value in values:
            if not isinstance(value, str):
                raise ValueError(f"Invalid schedule time: {value!r}")
            try:
                datetime.strptime(value, "%H:%M")
            except ValueError as exc:
                raise ValueError(
                    f"Invalid time {value!r}; expected 24-hour HH:MM format."
                ) from exc
            if value not in validated:
                validated.append(value)

        return validated

    def set_callback(self, callback: Callable[[str], None]) -> None:
        """Register the main.py callback invoked when a scheduled run is due."""
        self.trigger_callback = callback

    def _execute_trigger(self) -> None:
        if self.trigger_callback is None:
            logger.error("No callback registered; pothole run was not started.")
            return

        try:
            self.trigger_callback("pothole")
        except Exception:
            logger.exception("Pothole scheduler callback failed.")

    async def start(self) -> None:
        """Poll configured local times and trigger at most once per minute."""
        if self.test_mode:
            logger.warning(
                "TEST_MODE is enabled; automatic daytime scheduling is disabled. "
                "Use the manual pothole test command."
            )
            return

        if not self.times:
            logger.warning(
                "No daytime pothole times configured in %s.",
                self.schedule_config_path,
            )
            return

        self.is_running = True
        logger.info("Pothole scheduler started. Configured times: %s", self.times)

        try:
            while self.is_running:
                now = datetime.now()
                current_time = now.strftime("%H:%M")
                minute_key = now.strftime("%Y-%m-%d %H:%M")

                if (
                    current_time in self.times
                    and minute_key != self.last_triggered_minute
                ):
                    logger.info("Scheduled pothole inference triggered at %s.", current_time)
                    self._execute_trigger()
                    self.last_triggered_minute = minute_key

                await asyncio.sleep(self.poll_interval_seconds)
        except asyncio.CancelledError:
            logger.info("Pothole scheduler task cancelled.")
            raise
        finally:
            self.is_running = False
            logger.info("Pothole scheduler stopped.")

    def stop(self) -> None:
        """Request the scheduling loop to stop."""
        self.is_running = False

    def run_pothole_now(self) -> None:
        """Manually trigger one pothole inference run."""
        logger.info("Manual pothole inference trigger requested.")
        self._execute_trigger()
