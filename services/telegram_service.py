"""Telegram integration for Pothole_Project.

The public methods used by the existing orchestrator are retained.
Credentials are read only from environment variables; no token is embedded.
If credentials are absent, the application can still initialize in offline
mode, but Telegram polling and message delivery remain disabled.
"""
import asyncio
import csv
import logging
import os
from datetime import datetime, timezone
from html import escape

import yaml
from telegram import Update, Bot, InputFile
from telegram.ext import (
    ApplicationBuilder, CommandHandler, MessageHandler,
    filters, ContextTypes,
)

logger = logging.getLogger("CitySense.TelegramService")


class TelegramService:
    """Send alerts and receive remote test commands through Telegram."""

    def __init__(self, config_path="app_config.yaml"):
        self.config = self._load_config(config_path)
        self.bot_token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
        self.chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
        self.command_callbacks = {}
        self.app = None
        self.bot = None
        self._polling_started = False

        if self.bot_token and self.chat_id:
            self.app = ApplicationBuilder().token(self.bot_token).build()
            self.bot = self.app.bot
            self._register_handlers()
            logger.info("Telegram service initialized.")
        else:
            logger.warning(
                "Telegram credentials are not configured. "
                "Telegram sending and polling are disabled."
            )

    @staticmethod
    def _load_config(path):
        try:
            with open(path, "r", encoding="utf-8") as file:
                return yaml.safe_load(file) or {}
        except (OSError, yaml.YAMLError) as exc:
            logger.warning("Could not load Telegram config %s: %s", path, exc)
            return {}

    def register_callback(self, command, func):
        self.command_callbacks[command] = func

    def _register_handlers(self):
        self.app.add_handler(CommandHandler("start", self._cmd_start))
        self.app.add_handler(CommandHandler("test_infra", self._cmd_test_infra))
        self.app.add_handler(CommandHandler("test_pothole", self._cmd_test_pothole))
        self.app.add_handler(CommandHandler("test_ppe", self._cmd_test_ppe))
        self.app.add_handler(CommandHandler("simulate_city_cycle", self._cmd_simulate_cycle))
        self.app.add_handler(CommandHandler("force_morning", self._cmd_force_morning))
        self.app.add_handler(
            MessageHandler(filters.Regex(r"(?i)give csv file"), self.send_daily_logs)
        )

    async def _run_callback(self, name, *args):
        callback = self.command_callbacks.get(name)
        if callback is None:
            logger.warning("No callback registered for Telegram command: %s", name)
            return
        result = callback(*args)
        if asyncio.iscoroutine(result):
            await result

    async def _cmd_start(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        await update.message.reply_text("Pothole monitoring system is available.")

    async def _cmd_test_infra(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        await update.message.reply_text("Infrastructure test requested.")
        await self._run_callback("test_infra")

    async def _cmd_test_pothole(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        await update.message.reply_text("Pothole test requested.")
        await self._run_callback("test_pothole")

    async def _cmd_test_ppe(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        await update.message.reply_text("PPE test requested.")
        await self._run_callback("test_ppe")

    async def _cmd_simulate_cycle(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        await update.message.reply_text("Simulation cycle requested.")
        await self._run_callback("simulate_cycle", self)

    async def _cmd_force_morning(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        await update.message.reply_text("Morning report requested.")
        await self._run_callback("force_morning")

    async def _send_message(self, message):
        if self.bot is None or not self.chat_id:
            logger.warning("Telegram message skipped: credentials are not configured.")
            return False
        try:
            await self.bot.send_message(
                chat_id=self.chat_id, text=message, parse_mode="HTML"
            )
            return True
        except Exception:
            logger.exception("Telegram message delivery failed.")
            return False

    async def send_streetlight_alert(
        self, pole_id, camera, conf, total_off=1, total_on=1
    ):
        timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        if total_off > 0 and total_on == 0:
            header = "CRITICAL: POSSIBLE GRID POWER SHUTDOWN"
            status = f"All {total_off} visible lights are off"
            dispatch = "Major grid restoration crew"
            action = "Verify the power supply and inspect the affected area."
        elif total_off >= 3:
            header = "HIGH PRIORITY: STREETLIGHT CLUSTER FAILURE"
            status = f"{total_off} lights are off"
            dispatch = "Electrical maintenance crew for sector inspection"
            action = "Inspect the affected streetlight cluster."
        else:
            header = "STREETLIGHT FAILURE ALERT"
            status = "Streetlight reported off"
            dispatch = "Electrical maintenance crew"
            action = "Verify and inspect the reported streetlight."

        msg = (
            f"<b>{header}</b>\n━━━━━━━━━━━━━━━━━━━\n"
            f"<b>Status:</b> {escape(str(status))}\n"
            f"<b>Pole/Area:</b> {escape(str(pole_id))}\n"
            f"<b>Camera:</b> {escape(str(camera))}\n"
            f"<b>Time:</b> {timestamp}\n"
            f"<b>Detection confidence:</b> {float(conf):.1%}\n\n"
            f"<b>Suggested response:</b> {escape(dispatch)}\n"
            f"<b>Action:</b> {escape(action)}"
        )
        await self._send_message(msg)

    async def send_pothole_alert(self, pole_ref, location, count, conf):
        count = max(1, int(count))
        if count == 1:
            severity, crew = "Single pothole", "Road maintenance inspection/patching crew"
        elif count <= 3:
            severity, crew = "Multiple potholes", "Road maintenance repair crew"
        else:
            severity, crew = "Pothole cluster", "Road maintenance team for site assessment"

        timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        msg = (
            f"<b>ROAD HAZARD: POTHOLE DETECTION</b>\n━━━━━━━━━━━━━━━━━━━\n"
            f"<b>Detected:</b> {severity} (count: {count})\n"
            f"<b>Location:</b> {escape(str(location))}\n"
            f"<b>Reference:</b> {escape(str(pole_ref))}\n"
            f"<b>Confidence:</b> {float(conf):.1%}\n"
            f"<b>Time:</b> {timestamp}\n\n"
            f"<b>Suggested response:</b> {escape(crew)}\n"
            "Please verify the reported road condition before dispatch."
        )
        await self._send_message(msg)

    async def send_morning_dispatch_report(
        self, chart_path, offline_poles, grid_failure=False
    ):
        if chart_path and self.bot is not None and os.path.isfile(chart_path):
            try:
                with open(chart_path, "rb") as chart:
                    await self.bot.send_photo(chat_id=self.chat_id, photo=InputFile(chart))
            except Exception:
                logger.exception("Could not send morning performance chart.")

        date_str = datetime.now(timezone.utc).strftime("%A, %b %d, %Y")
        count = len(offline_poles or [])
        if grid_failure:
            heading = "POSSIBLE WIDESPREAD POWER FAILURE"
        elif count == 0:
            heading = "MORNING INFRASTRUCTURE SUMMARY"
        else:
            heading = "STREETLIGHT MAINTENANCE SUMMARY"

        lines = [f"<b>{heading}</b>", escape(date_str), "━━━━━━━━━━━━━━━━━━━"]
        if not count and not grid_failure:
            lines.append("No confirmed streetlight failures were present in the supplied log.")
        else:
            for pole in offline_poles or []:
                lines.append(
                    f"Pole {escape(str(pole.get('id', 'Unknown')))} | "
                    f"{escape(str(pole.get('location', 'Location unavailable')))} | "
                    f"{escape(str(pole.get('time', 'Time unavailable')))}"
                )
        await self._send_message("\n".join(lines))

    async def send_maintenance_update(self, team, status, recommendation):
        msg = (
            "<b>MAINTENANCE UPDATE</b>\n━━━━━━━━━━━━━━━━━━━\n"
            f"<b>Team:</b> {escape(str(team))}\n"
            f"<b>Status:</b> {escape(str(status))}\n"
            f"<b>Recommendation:</b> {escape(str(recommendation))}"
        )
        await self._send_message(msg)

    async def send_worker_analytics_report(self, team, duration_mins, compliance_score):
        score = float(compliance_score)
        if score >= 95:
            assessment = "High recorded PPE compliance"
        elif score >= 80:
            assessment = "PPE compliance requires review"
        else:
            assessment = "Low recorded PPE compliance; review required"
        msg = (
            "<b>MAINTENANCE SAFETY SUMMARY</b>\n━━━━━━━━━━━━━━━━━━━\n"
            f"<b>Team:</b> {escape(str(team))}\n"
            f"<b>Recorded duration:</b> {int(duration_mins)} minutes\n"
            f"<b>Recorded PPE compliance:</b> {score:.1f}%\n"
            f"<b>Assessment:</b> {assessment}"
        )
        await self._send_message(msg)

    async def send_daily_logs(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        await update.message.reply_text("Checking today's event log.")
        today = datetime.now(timezone.utc).strftime("%Y_%m_%d")
        csv_path = os.path.join("logs", f"alerts_{today}.csv")
        if not os.path.isfile(csv_path):
            await update.message.reply_text("No event log was found for today (UTC).")
            return
        try:
            with open(csv_path, "rb") as file:
                await update.message.reply_document(
                    document=file, filename=f"pothole_events_{today}.csv"
                )
        except Exception:
            logger.exception("Could not send daily CSV log.")
            await update.message.reply_text("Could not send the CSV log; check application logs.")

    async def start_polling(self):
        if self.app is None:
            logger.warning("Telegram polling not started: configure TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID.")
            return
        if self._polling_started:
            logger.warning("Telegram polling is already started.")
            return
        logger.info("Starting Telegram polling.")
        await self.app.initialize()
        await self.app.start()
        if self.app.updater is None:
            raise RuntimeError("Telegram application has no updater; polling cannot start.")
        await self.app.updater.start_polling()
        self._polling_started = True

    async def stop_polling(self):
        if self.app is None or not self._polling_started:
            return
        try:
            if self.app.updater is not None:
                await self.app.updater.stop()
            await self.app.stop()
            await self.app.shutdown()
        finally:
            self._polling_started = False
