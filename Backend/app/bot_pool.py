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
            return ident in self._bots

    def open_count(self, identifier: str) -> int:
        ident = _fmt_id(identifier)
        with self._lock:
            bot = self._bots.get(ident)
            if bot is None:
                return 0
            return getattr(bot.position_manager, "open_count", 0)

    def get_state(self, identifier: str) -> Optional[Dict]:
        ident = _fmt_id(identifier)
        now = time.time()
        with self._lock:
            cached = self._state_cache.get(ident)
            ts = self._state_cache_ts.get(ident, 0)
            if cached is not None and now - ts < 2.0:
                return cached
        state_file = os.path.join(STATE_DIR, f"{ident}.json")
        if not os.path.exists(state_file):
            return None
        try:
            with open(state_file) as f:
                data = json.load(f)
            with self._lock:
                self._state_cache[ident] = data
                self._state_cache_ts[ident] = now
            # Best-effort equity snapshot for long-term analytics.
            try:
                last = getattr(self, '_last_equity_snap_ts', {}).get(ident, 0)
                if now - float(last) >= 60:
                    acct = (data.get('account') or {}) if isinstance(data, dict) else {}
                    bal = float(acct.get('balance') or 0)
                    eq = float(acct.get('equity') or bal or 0)
                    pnl = float(acct.get('pnl') or (eq - bal) or 0)
                    if bal > 0:
                        if not hasattr(self, '_last_equity_snap_ts'):
                            self._last_equity_snap_ts = {}
                        self._last_equity_snap_ts[ident] = now
                        import asyncio
                        from app import database as dbm
                        payload = {"identifier": ident, "ts": datetime.utcnow().isoformat(), "balance": bal, "equity": eq, "pnl": pnl}
                        async def _save_snap(p=payload):
                            try:
                                await dbm.execute(
                                    """INSERT INTO equity_snapshots (identifier,ts,balance,equity,pnl)
                                       VALUES (:identifier,:ts,:balance,:equity,:pnl)
                                       ON CONFLICT (identifier, ts) DO NOTHING""",
                                    p,
                                )
                            except Exception:
                                pass
                        try:
                            loop = asyncio.get_running_loop()
                            loop.create_task(_save_snap())
                        except RuntimeError:
                            pass
            except Exception:
                pass
            return data
        except (json.JSONDecodeError, IOError):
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
                    "time": datetime.now().isoformat(timespec="seconds"),
                    "message": message,
                    "level": level,
                })
                if len(self._device_logs[ident]) > 200:
                    self._device_logs[ident][:100] = []

    def get_logs(self, identifier: str, count: int = 50) -> List[Dict]:
        ident = _fmt_id(identifier)
        cutoff = (datetime.now() - timedelta(hours=24)).isoformat(timespec="seconds")
        with self._lock:
            bot_logs = []
            bot = self._bots.get(ident)
            if bot:
                bot_logs = bot.logger.logs
            dev_logs = self._device_logs.get(ident, [])
            merged = sorted(dev_logs + bot_logs, key=lambda e: e.get("time", ""))
            recent = [e for e in merged if str(e.get("time", "")) >= cutoff]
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
                "running": True,
                "state": (state or {}).get("state", "UNKNOWN"),
            })
        return result

    async def emergency_close(self, identifier: str) -> int:
        ident = _fmt_id(identifier)
        with self._lock:
            bot = self._bots.get(ident)
            if bot is None:
                return 0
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

    def _write_state(self, ident: str, extra: Optional[Dict] = None):
        payload = extra.copy() if extra else {}
        with self._lock:
            bot = self._bots.get(ident)
            if bot is not None:
                account = bot.client.get_account_info() if bot.client else {"error": "No connection"}
                symbol_info = bot.client.get_symbol_info(bot.symbol) if bot.client else {}
                if symbol_info:
                    account["bid"] = symbol_info.get("bid", 0)
                    account["ask"] = symbol_info.get("ask", 0)
                # Per-pair live quotes for the dashboard (armed strategy symbols).
                if bot.client:
                    try:
                        engines = getattr(bot, "_symbol_pull_engine", {}) or {}
                        active = [s for s, e in engines.items() if e is not None]
                        if not active:
                            active = list(getattr(bot, "symbols", None) or [bot.symbol])
                        quotes = []
                        for sym in active:
                            qi = bot.client.get_symbol_info(sym)
                            if not qi:
                                continue
                            quotes.append({
                                "symbol": sym,
                                "bid": qi.get("bid", 0),
                                "ask": qi.get("ask", 0),
                                "digits": qi.get("digits", 2),
                                "spread": qi.get("spread", 0),
                            })
                        account["quotes"] = quotes
                    except Exception:
                        account["quotes"] = []
                state = bot.get_state_summary() if hasattr(bot, 'get_state_summary') else {}
                logs = bot.logger.logs[-50:]
                payload = {
                    "account": account,
                    "bot": state,
                    "logs": logs,
                    "timestamp": datetime.utcnow().isoformat(),
                    **payload,
                }
        if not payload:
            return
        payload.setdefault("timestamp", datetime.utcnow().isoformat())
        state_file = os.path.join(STATE_DIR, f"{ident}.json")
        try:
            tmp = state_file + ".tmp"
            with open(tmp, "w") as f:
                json.dump(payload, f, indent=2, default=str)
            os.replace(tmp, state_file)
        except IOError:
            pass
        with self._lock:
            self._state_cache[ident] = payload
            self._state_cache_ts[ident] = time.time()
