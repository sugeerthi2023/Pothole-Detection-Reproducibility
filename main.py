"""Pothole-only application orchestrator.

This file replaces the former multi-module CitySense orchestrator.
It coordinates the pothole inference pipeline, daytime scheduler, CSV event
logging, and optional Telegram notifications. It does not include dashboard,
streetlight, PPE, pole-assignment, or GPS functionality.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import threading
from pathlib import Path
from typing import Any

from services.scheduler import PotholeScheduler
from services.inference_pipeline import InferencePipeline
from services.csv_logger import CSVLogger
from services.telegram_service import TelegramService


PROJECT_ROOT = Path(__file__).resolve().parent
APP_CONFIG = PROJECT_ROOT / "app_config.yaml"
SCHEDULE_CONFIG = PROJECT_ROOT / "schedule.yaml"
LOG_DIR = PROJECT_ROOT / "logs"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler()],
)
logger = logging.getLogger("Pothole.Orchestrator")


def _event_value(event: Any, key: str, default: Any = None) -> Any:
    """Read an event field from either a dictionary or an object."""
    if isinstance(event, dict):
        return event.get(key, default)
    return getattr(event, key, default)


class PotholeOrchestrator:
    """Connect the pothole-only services and manage inference execution."""

    def __init__(self) -> None:
        self.loop: asyncio.AbstractEventLoop | None = None
        self.event_queue: asyncio.Queue | None = None

        # Project structure: scheduler and inference pipeline are in services.
        self.scheduler = PotholeScheduler(
            config_path=str(SCHEDULE_CONFIG),
            app_config_path=str(APP_CONFIG),
        )
        self.pipeline = InferencePipeline(config_path=str(APP_CONFIG))
        self.csv_logger = CSVLogger(log_dir=str(LOG_DIR))
        self.telegram = TelegramService(config_path=str(APP_CONFIG))

        self.inference_thread: threading.Thread | None = None
        self._pipeline_lock = threading.Lock()
        self._active_source: str | None = None
        self._seen_track_ids: set[str] = set()
        self._telegram_started = False

        self.scheduler.set_callback(self.switch_pipeline)
        self.telegram.register_callback("test_pothole", self.run_pothole_test)

    async def initialize(self) -> None:
        self.loop = asyncio.get_running_loop()
        self.event_queue = asyncio.Queue(maxsize=100)

        # Telegram is optional. The local inference/logging workflow must work
        # even when credentials or network access are unavailable.
        try:
            await self.telegram.start_polling()
            self._telegram_started = True
        except Exception:
            logger.exception(
                "Telegram polling could not be started; continuing in local mode."
            )

    def run_pothole_test(self) -> None:
        """Manual trigger used by the CLI and Telegram callback."""
        self.switch_pipeline("pothole")

    def switch_pipeline(self, pipeline_type: str) -> None:
        """Start only the pothole pipeline; reject unrelated pipeline names."""
        if pipeline_type != "pothole":
            logger.warning(
                "Ignoring unsupported pipeline '%s'. This project is pothole-only.",
                pipeline_type,
            )
            return

        with self._pipeline_lock:
            if self.inference_thread and self.inference_thread.is_alive():
                logger.warning(
                    "A pothole inference run is already active; duplicate start ignored."
                )
                return

            self._active_source = self._configured_source_name()
            self._seen_track_ids.clear()
            self.inference_thread = threading.Thread(
                target=self._inference_worker,
                args=("pothole",),
                name="PotholeInference",
                daemon=True,
            )
            self.inference_thread.start()
            logger.info("Pothole inference worker started.")

    def _configured_source_name(self) -> str:
        """Return the configured pothole video source label for event records."""
        sources = getattr(self.pipeline, "video_sources", {}) or {}
        source = sources.get("pothole_test", "configured_pothole_video")
        return Path(str(source)).name

    def _inference_worker(self, pipeline_type: str) -> None:
        """Run the blocking video pipeline in a background thread."""
        logger.info("Starting recorded-video inference for the pothole pipeline.")
        try:
            for success, annotated_frame, events in self.pipeline.start_pipeline(
                pipeline_type
            ):
                if not self.pipeline.is_running:
                    break

                if not success:
                    continue

                if events:
                    if self.loop is not None and self.event_queue is not None:
                        source_name = self._active_source or "configured_pothole_video"
                        try:
                            self.loop.call_soon_threadsafe(
                                self._enqueue_events, events, source_name
                            )
                        except RuntimeError:
                            logger.warning(
                                "Async event loop is closing; remaining events were not queued."
                            )
                            break

        except Exception:
            logger.exception("Pothole inference worker failed.")
        finally:
            logger.info("Pothole inference worker finished.")

    def _enqueue_events(self, events: list, source_name: str) -> None:
        """Runs on the asyncio thread and adds confirmed detections to the queue."""
        if self.event_queue is None:
            return
        try:
            self.event_queue.put_nowait((events, source_name))
        except asyncio.QueueFull:
            logger.warning("Event queue is full; this confirmed event batch was dropped.")

    async def consume_events(self) -> None:
        """Process confirmed pothole events without blocking inference."""
        if self.event_queue is None:
            raise RuntimeError("Orchestrator has not been initialized.")

        while True:
            events, source_name = await self.event_queue.get()
            try:
                await self.process_events(events, source_name)
            except Exception:
                logger.exception("Could not process a confirmed pothole event batch.")
            finally:
                self.event_queue.task_done()

    async def process_events(self, events: list, source_name: str) -> None:
        """Log and optionally notify for each newly confirmed pothole event."""
        for event in events:
            state = str(_event_value(event, "state", "CONFIRMED")).upper()
            if state != "CONFIRMED":
                continue

            event_type = str(
                _event_value(event, "event_type", "ROAD_HAZARD_POTHOLE")
            ).upper()
            if "POTHOLE" not in event_type:
                continue

            track_id = _event_value(event, "track_id")
            if track_id is not None:
                track_key = str(track_id)
                if track_key in self._seen_track_ids:
                    continue
                self._seen_track_ids.add(track_key)

            confidence = _event_value(
                event, "confidence", _event_value(event, "conf", 0.0)
            )
            try:
                confidence = float(confidence)
            except (TypeError, ValueError):
                confidence = 0.0

            bbox = _event_value(event, "bbox")
            frame_index = _event_value(
                event,
                "source_frame_index",
                _event_value(event, "frame_index"),
            )

            # No pole number, road name, GPS coordinate, or physical location
            # is inferred from image-space bounding boxes.
            remarks_parts = []
            if track_id is not None:
                remarks_parts.append(f"track_id={track_id}")
            if bbox is not None:
                remarks_parts.append(f"bbox={bbox}")
            if frame_index is not None:
                remarks_parts.append(f"frame_index={frame_index}")
            remarks = "; ".join(remarks_parts) or "Confirmed CCTV pothole detection"

            await asyncio.to_thread(
                self.csv_logger.log_event,
                event_type="ROAD_HAZARD_POTHOLE",
                lifecycle_state="CONFIRMED",
                pole_id="N/A",
                camera=source_name,
                confidence=confidence,
                team="N/A",
                remarks=remarks,
            )

            logger.info(
                "Confirmed pothole logged | source=%s | track_id=%s | confidence=%.3f",
                source_name,
                track_id if track_id is not None else "N/A",
                confidence,
            )

            # The alert identifies the CCTV source, not a geographic location.
            try:
                await asyncio.wait_for(
                    self.telegram.send_pothole_alert(
                        pole_ref=(
                            f"Track {track_id}" if track_id is not None
                            else "Image-space detection"
                        ),
                        location=f"CCTV source: {source_name} (geographic location not assigned)",
                        count=1,
                        conf=confidence,
                    ),
                    timeout=5.0,
                )
            except asyncio.TimeoutError:
                logger.warning("Telegram pothole alert timed out.")
            except Exception:
                logger.exception("Telegram pothole alert failed.")

    async def run(self, run_pothole_now: bool = False) -> None:
        await self.initialize()

        consumer_task = asyncio.create_task(
            self.consume_events(), name="PotholeEventConsumer"
        )
        scheduler_task = asyncio.create_task(
            self.scheduler.start(), name="PotholeScheduler"
        )

        if run_pothole_now:
            self.run_pothole_test()
        elif self.scheduler.test_mode:
            logger.warning(
                "TEST_MODE is enabled: scheduled runs are disabled. "
                "Start a recorded-video test with: python main.py --run-pothole-now"
            )

        logger.info(
            "Pothole-only orchestrator is running. Press Ctrl+C to stop."
        )

        try:
            await asyncio.gather(consumer_task, scheduler_task)
        finally:
            await self.shutdown(consumer_task, scheduler_task)

    async def shutdown(
        self,
        consumer_task: asyncio.Task | None = None,
        scheduler_task: asyncio.Task | None = None,
    ) -> None:
        logger.info("Shutting down pothole monitoring components.")
        self.pipeline.stop_pipeline()
        self.scheduler.stop()

        if self.inference_thread and self.inference_thread.is_alive():
            await asyncio.to_thread(self.inference_thread.join, 5.0)

        for task in (scheduler_task, consumer_task):
            if task is not None and not task.done():
                task.cancel()

        if self._telegram_started:
            try:
                await self.telegram.stop_polling()
            except Exception:
                logger.exception("Telegram shutdown encountered an error.")


async def async_main(run_pothole_now: bool) -> None:
    orchestrator = PotholeOrchestrator()
    await orchestrator.run(run_pothole_now=run_pothole_now)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pothole-only CCTV detection orchestrator"
    )
    parser.add_argument(
        "--run-pothole-now",
        action="store_true",
        help="Manually start one pothole inference run (useful when TEST_MODE=True).",
    )
    args = parser.parse_args()

    try:
        asyncio.run(async_main(run_pothole_now=args.run_pothole_now))
    except KeyboardInterrupt:
        logger.info("Application stopped by user.")


if __name__ == "__main__":
    main()
