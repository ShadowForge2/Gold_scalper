import asyncio
import json
import logging
import os
import threading
import time
from datetime import datetime, timedelta
from typing import Optional, Dict, List

import config as cfg
from app.bot import Bot
from app.capital_client import CapitalClient
from app.logger import BotLogger
from app.auth_failures import record_auth_failure
from app.subscription import can_start_live


STATE_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "bot_states")


def _fmt_id(raw: str) -> str:
    return raw.strip().lower()


def account_key(identifier: str, demo: bool = True) -> str:
    base = _fmt_id(identifier or "")
    if base.endswith("__live"):
        base = base[:-6]
    return base if demo else f"{base}__live"


def billing_identifier(identifier: str) -> str:
    key = _fmt_id(identifier or "")
    return key[:-6] if key.endswith("__live") else key


class BotPool:
    def __init__(self):
        self._bots: Dict[str, Bot] = {}
        self._threads: Dict[str, threading.Thread] = {}
        self._loops: Dict[str, asyncio.AbstractEventLoop] = {}
        self._device_logs: Dict[str, List[Dict]] = {}
        self._lock = threading.Lock()
        self._last_sub_warning: Dict[str, str] = {}
        self._state_cache: Dict[str, Dict] = {}
        self._state_cache_ts: Dict[str, float] = {}
        self._state_cache_mtime: Dict[str, float] = {}
        self._live_summary_cache: Dict[str, tuple] = {}
        self._last_equity_snap_ts: Dict[str, float] = {}
        self._last_disk_write_ts: Dict[str, float] = {}
        os.makedirs(STATE_DIR, exist_ok=True)

    def _note_mode_stop(self, ident: str, to_demo: bool):
        self._write_state(ident, {
            "state": "STOPPED",
            "bot": {
                "state": "STOPPED",
                "is_running": False,
                "running": False,
                "error": None,
                "message": "Bot stopped after account mode change",
                "user_stopped": False,
            },
            "account": {},
        })
        self.add_log(
            ident,
            f"Bot stopped after switching to {'Demo' if to_demo else 'Live'} account mode.",
            "INFO",
        )

    def start(self, identifier: str, api_key: str, password: str, demo: bool = True,
              skip_validation: bool = False) -> Dict:
        ident = account_key(identifier, demo)
        other = account_key(identifier, not demo)
        if other != ident:
            with self._lock:
                other_bot = self._bots.get(other)
            if other_bot is not None:
                self.stop(other, close_positions=False)
                self.clear_session(other)
                self._note_mode_stop(other, demo)
        with self._lock:
            old = self._bots.get(ident)
            running_demo = bool(getattr(old, "is_demo", demo)) if old else None
        if old is not None and running_demo is not None and running_demo != bool(demo):
            self.stop(ident, close_positions=False)
            self.clear_session(ident)
            self._note_mode_stop(ident, demo)

        with self._lock:
            if ident in self._bots:
                return {"success": False, "error": "Bot already running for this account"}

        if not skip_validation:
            temp = CapitalClient()
            ok = temp.initialize(api_key=api_key, identifier=identifier, password=password, demo=demo)
            err_msg = (temp.last_error()[1] or "") if not ok else ""
            temp.shutdown()
            if not ok:
                lowered = err_msg.lower()
                if any(m in lowered for m in ("invalid api key", "invalid.details", "invalid_api_key", "api key is disabled", "incorrect", "wrong password", "authentication failed", "error.invalid", "null.api.key")):
                    return {"success": False, "error": "Invalid credentials. Update your API key and password."}
                return {"success": False, "error": "Could not connect to Capital.com. Please try again."}

        with self._lock:
            if ident in self._bots:
                return {"success": False, "error": "Bot already running for this account"}

            loop = asyncio.new_event_loop()
            bot = Bot(logger=BotLogger(f"Bot-{ident[:8]}"))
            bot._account_id = billing_identifier(identifier)
            bot._is_demo = bool(demo)
            bot._history_ident = ident
            bot._state_file = os.path.join(STATE_DIR, f"{ident}.json")
            try:
                bot.position_manager.owner_identifier = ident
            except Exception:
                pass

            self._bots[ident] = bot
            self._loops[ident] = loop

            creds = {
                "api_key": api_key,
                "identifier": identifier,
                "password": password,
                "demo": demo,
                "_billing_ident": billing_identifier(identifier),
                "_account_key": ident,
            }
            t = threading.Thread(target=self._run_bot_thread, args=(ident, bot, loop, creds), daemon=True)
            self._threads[ident] = t
            t.start()

            return {"success": True, "message": "Bot started"}

    def stop(self, identifier: str, close_positions: bool = True) -> Dict:
        ident = _fmt_id(identifier)
        with self._lock:
            if ident not in self._bots:
                return {"success": False, "error": "No bot running for this account"}
            bot = self._bots.get(ident)
            loop = self._loops.get(ident)
            thread = self._threads.get(ident)

        # Kick off a graceful shutdown on the bot's loop (fire-and-forget); we
        # then block on the thread so "stopped" means the bot is actually dead
        # and the account is free to restart without any overlap.
        if loop is not None and loop.is_running() and bot is not None:
            try:
                asyncio.run_coroutine_threadsafe(
                    bot.shutdown(grace_period=5, close_positions=close_positions), loop
                )
            except RuntimeError:
                pass

        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=30.0)
            if thread.is_alive():
                self._remove_bot(ident, bot)
                return {"success": False, "error": "Bot stop timed out (thread still alive)"}

        self._remove_bot(ident, bot)
        return {"success": True, "message": "Bot stopped"}

    def is_running(self, identifier: str) -> bool:
        ident = _fmt_id(identifier)
        with self._lock:
            bot = self._bots.get(ident)
            if bot is None:
                return False
            if getattr(bot, "state", None) == "STOPPED":
                return False
            thread = self._threads.get(ident)
            if thread is not None and not thread.is_alive():
                return False
            return True

    def open_count(self, identifier: str) -> int:
        ident = _fmt_id(identifier)
        with self._lock:
            bot = self._bots.get(ident)
            if bot is None:
                return 0
            return getattr(bot.position_manager, "open_count", 0)

    def _schedule_db_coro(self, coro) -> None:
        async def _wrapped():
            try:
                await coro
            except Exception as exc:
                logging.warning("BotPool DB background op failed: %s", exc)

        main_loop = None
        try:
            from app import subscription as sub
            main_loop = getattr(sub, "_main_loop", None)
        except Exception:
            main_loop = None
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if main_loop is not None and getattr(main_loop, "is_running", lambda: False)():
            if running is not main_loop:
                asyncio.run_coroutine_threadsafe(_wrapped(), main_loop)
                return
        if running is not None:
            running.create_task(_wrapped())

    def _record_equity_snapshot(self, ident: str, acct: Dict) -> None:
        try:
            now = time.time()
            if now - self._last_equity_snap_ts.get(ident, 0.0) < 60.0:
                return
            bal = float(acct.get("balance") or 0)
            eq = float(acct.get("equity") or bal or 0)
            if bal <= 0:
                return
            self._last_equity_snap_ts[ident] = now
            payload = {
                "identifier": ident,
                "ts": datetime.utcnow().isoformat(),
                "balance": bal,
                "equity": eq,
                "pnl": round(eq - bal, 4),
            }

            async def _save_snap(p=payload):
                from app import database as dbm
                await dbm.execute(
                    """INSERT INTO equity_snapshots (identifier,ts,balance,equity,pnl)
                       VALUES (:identifier,:ts,:balance,:equity,:pnl)
                       ON CONFLICT (identifier, ts) DO NOTHING""",
                    p,
                )

            self._schedule_db_coro(_save_snap())
        except Exception:
            pass

    @staticmethod
    def _deep_merge(base: Dict, patch: Dict) -> Dict:
        out = dict(base or {})
        for k, v in (patch or {}).items():
            if isinstance(v, dict) and isinstance(out.get(k), dict):
                out[k] = BotPool._deep_merge(out[k], v)
            elif v is not None:
                out[k] = v
            elif k not in out:
                out[k] = v
        return out

    def get_state(self, identifier: str) -> Optional[Dict]:
        ident = _fmt_id(identifier)
        now = time.time()
        with self._lock:
            bot = self._bots.get(ident)
        if bot is not None:
            summary = bot.get_state_summary()
            acct = dict(summary.get("account") or {})
            if "quotes" not in acct or not acct.get("quotes"):
                with self._lock:
                    cached_live = self._live_summary_cache.get(ident)
                if cached_live and now - cached_live[0] < 3.0:
                    prev_q = (cached_live[1].get("account") or {}).get("quotes")
                    if prev_q:
                        acct["quotes"] = prev_q
            running = self.is_running(ident)
            bot_state_name = summary.get("state") or getattr(bot, "state", None)
            data = {
                "state": bot_state_name,
                "running": running,
                "is_demo": bool(summary.get("is_demo", getattr(bot, "is_demo", True))),
                "account": acct,
                "bot": summary,
                "logs": list(bot.logger.logs[-50:]),
                "timestamp": datetime.utcnow().isoformat() + "Z",
            }
            with self._lock:
                self._live_summary_cache[ident] = (now, data)
                self._state_cache[ident] = data
                self._state_cache_ts[ident] = now
            last_disk = self._last_disk_write_ts.get(ident, 0.0)
            if now - last_disk >= 2.0:
                self._last_disk_write_ts[ident] = now
                self._persist_payload(ident, data)
            self._record_equity_snapshot(ident, acct)
            return data

        state_file = os.path.join(STATE_DIR, f"{ident}.json")
        with self._lock:
            cached = self._state_cache.get(ident)
            cached_ts = self._state_cache_ts.get(ident, 0.0)
            cached_mtime = self._state_cache_mtime.get(ident, 0.0)
        if not os.path.exists(state_file):
            if cached is not None:
                out = dict(cached)
                out["running"] = False
                if not out.get("state"):
                    out["state"] = "STOPPED"
                return out
            return None
        try:
            mtime = os.path.getmtime(state_file)
            if cached is not None and mtime == cached_mtime and now - cached_ts < 1.0:
                return cached
            with open(state_file) as f:
                data = json.load(f) or {}
            running = self.is_running(ident)
            data["running"] = running
            if not data.get("state"):
                data["state"] = (data.get("bot") or {}).get("state") or "STOPPED"
            with self._lock:
                self._state_cache[ident] = data
                self._state_cache_ts[ident] = now
                self._state_cache_mtime[ident] = mtime
            acct = data.get("account") or {}
            if isinstance(acct, dict):
                self._record_equity_snapshot(ident, acct)
            return data
        except (json.JSONDecodeError, IOError, OSError):
            return None

    def add_log_once(self, identifier: str, message: str, level: str = "INFO") -> bool:
        ident = _fmt_id(identifier)
        with self._lock:
            key = f"{ident}|{level}|{message}"
            last = self._last_sub_warning.get(ident)
            if last == key:
                return False
            self._last_sub_warning[ident] = key
        self.add_log(identifier, message, level)
        return True

    def add_log(self, identifier: str, message: str, level: str = "INFO"):
        ident = _fmt_id(identifier)
        with self._lock:
            bot = self._bots.get(ident)
            if bot:
                getattr(bot.logger, level.lower(), bot.logger.info)(message)
            else:
                if ident not in self._device_logs:
                    self._device_logs[ident] = []
                self._device_logs[ident].append({
                    "time": datetime.utcnow().isoformat(timespec="seconds") + "Z",
                    "message": message,
                    "level": level,
                })
                if len(self._device_logs[ident]) > 200:
                    self._device_logs[ident][:100] = []

    def get_logs(self, identifier: str, count: int = 50) -> List[Dict]:
        ident = _fmt_id(identifier)
        cutoff = (datetime.utcnow() - timedelta(hours=24)).isoformat(timespec="seconds") + "Z"
        with self._lock:
            bot_logs = []
            bot = self._bots.get(ident)
            if bot:
                bot_logs = bot.logger.logs
            dev_logs = self._device_logs.get(ident, [])
            merged = sorted(dev_logs + bot_logs, key=lambda e: e.get("time", ""))
            recent = [e for e in merged if str(e.get("time", ""))[:19] >= cutoff[:19]]
            return recent[-count:]

    def clear_session(self, identifier: str):
        key = _fmt_id(identifier)
        with self._lock:
            bot = self._bots.get(key)
            if bot is not None:
                try:
                    bot.logger.logs[:] = []
                except Exception:
                    pass
                try:
                    if hasattr(bot.position_manager, "clear_history"):
                        bot.position_manager.clear_history()
                    else:
                        bot.position_manager.closed_history[:] = []
                        bot.position_manager._closed_tickets.clear()
                        bot.position_manager.daily_pnl = 0.0
                        bot.position_manager.event_pnl = 0.0
                except Exception:
                    pass
            self._device_logs.pop(key, None)
            self._state_cache.pop(key, None)
            self._state_cache_ts.pop(key, None)
            self._last_sub_warning.pop(key, None)
            if hasattr(self, "_last_equity_snap_ts"):
                self._last_equity_snap_ts.pop(key, None)
        state_file = os.path.join(STATE_DIR, f"{key}.json")
        try:
            if os.path.exists(state_file):
                os.remove(state_file)
        except OSError:
            pass

    def list(self) -> List[Dict]:
        with self._lock:
            idents = list(self._bots.keys())
        result = []
        for ident in idents:
            state = self.get_state(ident)
            result.append({
                "identifier": ident,
                "running": self.is_running(ident),
                "state": (state or {}).get("state", "UNKNOWN"),
            })
        return result

    async def emergency_close(self, identifier: str) -> int:
        ident = _fmt_id(identifier)
        with self._lock:
            bot = self._bots.get(ident)
            loop = self._loops.get(ident)
        if bot is None:
            return 0
        if loop is not None and loop.is_running() and loop is not asyncio.get_running_loop():
            fut = asyncio.run_coroutine_threadsafe(bot.emergency_close(), loop)
            return await asyncio.wait_for(asyncio.wrap_future(fut), timeout=35.0)
        return await bot.emergency_close()

    def update_settings(self, identifier: str, settings: Dict) -> Dict:
        ident = _fmt_id(identifier)
        with self._lock:
            bot = self._bots.get(ident)
            if bot is None:
                return {"success": False, "error": "Bot not running"}
            bot.update_settings(settings)
            return {"success": True, "message": "Settings updated"}

    def get_bot_config(self, identifier: str) -> Optional[Dict]:
        """Return the per-bot config (lot_multiplier etc.) or None if bot not running."""
        ident = _fmt_id(identifier)
        with self._lock:
            bot = self._bots.get(ident)
        if bot is None:
            return None
        return {
            "RISK_PCT": str(getattr(cfg, "RISK_PCT", 0.05)),
            "MAX_SPREAD_PIPS": str(cfg.MAX_SPREAD_PIPS),
            "MIN_BALANCE": str(cfg.MIN_BALANCE),
            "MAX_LOT": str(cfg.MAX_LOT),
            "LOT_SIZE": str(cfg.LOT_SIZE),
            "is_demo": bot.is_demo,
        }

    def _remove_bot(self, ident: str, bot: Optional[Bot] = None):
        """Remove a bot entry ONLY if it still owns this identifier.

        Passing the bot instance guards against a rapid stop->start race: a
        freshly started replacement bot for the same ident must not be deleted
        by a winding-down thread's cleanup.
        """
        with self._lock:
            if bot is not None and self._bots.get(ident) is not bot:
                return
            self._bots.pop(ident, None)
            self._loops.pop(ident, None)
            self._threads.pop(ident, None)
            self._live_summary_cache.pop(ident, None)
            self._state_cache.pop(ident, None)
            self._state_cache_ts.pop(ident, None)
            self._state_cache_mtime.pop(ident, None)

    def stop_all(self, close_positions: bool = True):
        with self._lock:
            ids = list(self._bots.keys())
        for ident in ids:
            self.stop(ident, close_positions=close_positions)

    def _run_bot_thread(self, ident: str, bot: Bot, loop: asyncio.AbstractEventLoop, creds: Dict):
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(self._run_bot(ident, bot, creds))
        except Exception as e:
            bot.logger.error(f"Bot thread error: {e}")
        finally:
            try:
                if bot.client:
                    bot.client.shutdown()
            except Exception:
                pass
            self._remove_bot(ident, bot)
            loop.close()

    async def _run_bot(self, ident: str, bot: Bot, creds: Dict):
        is_demo = creds.get("demo", True)
        logging.warning(
            f"[BotPool] Spawning bot for {ident[:8]} — "
            f"ACCOUNT TYPE: {'DEMO' if is_demo else 'LIVE'} — "
            f"Signals will be computed from {'DEMO' if is_demo else 'LIVE'} chart data"
        )
        ok = await bot.initialize_with_credentials(
            api_key=creds["api_key"],
            identifier=creds["identifier"],
            password=creds["password"],
            demo=creds["demo"],
        )
        if not ok:
            try:
                bot.logger.error(f"Failed to initialize bot: {bot.client.last_error_hint()}")
            except Exception:
                bot.logger.error("Failed to initialize bot with credentials")
            message = "Bot could not connect. Check your credentials and try again."
            self._write_state(ident, {
                "state": "STOPPED",
                "error": "init_failed",
                "bot": {
                    "state": "STOPPED",
                    "is_running": False,
                    "running": False,
                    "error": message,
                    "message": message,
                    "user_stopped": False,
                },
                "account": {},
            })
            self.add_log(ident, message, "ERROR")
            self._remove_bot(ident, bot)
            auth_ident = billing_identifier(creds.get("identifier") or ident)
            auth_state = record_auth_failure(auth_ident)
            if auth_state.get("dropped"):
                message = "Authentication failed 3 times. Stopping retries for this account."
                bot.logger.error(f"{auth_ident}: {message}")
                self.add_log(ident, message, "ERROR")
            return

        if not creds.get("demo", True):
            orig_ident = billing_identifier(creds.get("_billing_ident") or creds.get("identifier") or ident)
            async def _sub_check():
                try:
                    bal = 0.0
                    if bot.client and bot.client.is_connected():
                        info = bot.client.get_account_info()
                        if info:
                            bal = info.get("balance", 0.0)
                    return await can_start_live(orig_ident, bal, demo=False)
                except Exception:
                    return False
            bot.set_can_trade_callback(_sub_check)

        self._write_state(ident, {
            "state": bot.state,
            "is_demo": bot.is_demo,
            "started_at": datetime.utcnow().isoformat(),
            "symbol": bot.symbol,
        })

        await bot.run()
        self._remove_bot(ident, bot)

    def _persist_payload(self, ident: str, payload: Dict) -> None:
        state_file = os.path.join(STATE_DIR, f"{ident}.json")
        try:
            existing = {}
            if os.path.exists(state_file):
                try:
                    with open(state_file) as f:
                        existing = json.load(f) or {}
                except Exception:
                    existing = {}
            merged = self._deep_merge(existing, payload)
            tmp = state_file + ".tmp"
            with open(tmp, "w") as f:
                json.dump(merged, f, indent=2, default=str)
            os.replace(tmp, state_file)
            mtime = os.path.getmtime(state_file)
            with self._lock:
                self._state_cache_mtime[ident] = mtime
        except IOError:
            pass

    def _write_state(self, ident: str, extra: Optional[Dict] = None):
        ident = _fmt_id(ident)
        payload: Dict = {}
        with self._lock:
            bot = self._bots.get(ident)
        if bot is not None:
            account = dict(bot.get_state_summary().get("account") or {})
            state = bot.get_state_summary(account=account)
            logs = bot.logger.logs[-50:]
            running = self.is_running(ident)
            payload = {
                "state": bot.state,
                "running": running,
                "is_demo": bot.is_demo,
                "account": account,
                "bot": state,
                "logs": logs,
                "timestamp": datetime.utcnow().isoformat() + "Z",
            }
            if extra:
                payload = self._deep_merge(payload, extra)
        else:
            payload = self._deep_merge({}, extra or {})
            payload.setdefault("state", (payload.get("bot") or {}).get("state") or "STOPPED")
            payload["running"] = False
            payload.setdefault("timestamp", datetime.utcnow().isoformat() + "Z")
        if not payload:
            return
        self._persist_payload(ident, payload)
        with self._lock:
            cached = self._state_cache.get(ident) or {}
            self._state_cache[ident] = self._deep_merge(cached, payload)
            self._state_cache_ts[ident] = time.time()
