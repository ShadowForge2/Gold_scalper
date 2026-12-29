import asyncio
import json
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from typing import Optional, Dict, List

import numpy as np
import pandas as pd

import config as cfg
from app.logger import BotLogger
from app.capital_client import CapitalClient
from app.risk_manager import RiskManager
from app.trade_executor import TradeExecutor
from app.position_manager import PositionManager
from app.economic_calendar import EconomicCalendar
from app.news_state_machine import NewsStateMachine
from app.candle_engine import compute_atr
from app.universal_pull_scanner import UniversalPullScanner

try:
    from app.pull_h1_scalper import PullPrevH1Scalper
    _HAS_PULL = True
except Exception:
    PullPrevH1Scalper = None
    _HAS_PULL = False

try:
    from app import pull_auto_tune
    _HAS_AUTO_TUNE = True
except Exception:
    pull_auto_tune = None
    _HAS_AUTO_TUNE = False

try:
    from app.clid_interpreter import CandleLanguageInterpreter
    _HAS_CLID = True
except Exception:
    CandleLanguageInterpreter = None
    _HAS_CLID = False

try:
    from app.clid_follow_trail import ClidFollowTrail
    _HAS_CLID_FOLLOW_TRAIL = True
except Exception:
    ClidFollowTrail = None
    _HAS_CLID_FOLLOW_TRAIL = False

try:
    from app.pair_scanner import PairScanner
    _HAS_SCANNER = True
except Exception:
    PairScanner = None
    _HAS_SCANNER = False


class Bot:
    STATES = {
        "IDLE": "IDLE",
        "ENTERING": "ENTERING",
        "IN_TRADE": "IN_TRADE",
        "STOPPED": "STOPPED",
        "WAITING_FOR_FUNDS": "WAITING_FOR_FUNDS",
        "MARKET_CLOSED": "MARKET_CLOSED",
    }

    def __init__(self, logger: Optional[BotLogger] = None):
        self.logger = logger or BotLogger()
        self.client: object = None
        self.symbols: List[str] = cfg.SYMBOLS
        self._symbol_states: Dict[str, str] = {}
        self._symbol_signals: Dict[str, Optional[Dict]] = {}
        self._symbol_event_start_ts: Dict[str, Optional[float]] = {}
        self._symbol_atr_history: Dict[str, list] = {}  # rolling ATR for vol detection
        # Pull-into-H1 scalper per-symbol state
        self._symbol_pull_engine: Dict[str, Optional[object]] = {}  # PullPrevH1Scalper instances
        self._symbol_pull_entry: Dict[str, bool] = {}   # current trade is a pull entry
        self._symbol_pull_cache_ts: Dict[str, float] = {}  # M1 history fetch time
        self._symbol_pull_last_stop: Dict[str, float] = {}  # last stopLevel ratcheted per symbol (broker stop sync)
        self._symbol_pull_profit_stop: Dict[str, float] = {}  # active profit-floor stop per symbol
        self._symbol_pull_disaster_stop: Dict[str, float] = {}  # last disaster stopLevel armed per symbol
        self._symbol_pull_disaster_bar: Dict[str, object] = {}  # completed M5 ts last disaster-stop re-arm was evaluated for
        self._symbol_pull_last_pos: Dict[str, Dict] = {}  # last known pull position per symbol (for broker-stop close recording)
        self._symbol_pos_missing_since: Dict[str, float] = {}  # first tick a pull position vanished from the snapshot
        self._last_pull_warn_ts: float = 0.0  # throttle for pull history warnings
        self._symbol_engine_failures: Dict[str, int] = {}  # consecutive pull engine failures per symbol
        self._clid_interpreters: Dict[str, object] = {}
        self._clid_readings: Dict[str, Dict] = {}
        self._clid_last_log: Dict[str, str] = {}
        self._last_clid_warn_ts: float = 0.0
        self._symbol_clid_hold_start: Dict[str, str] = {}
        self._symbol_clid_entry_bar: Dict[str, str] = {}
        self._symbol_clid_early_last_bar: Dict[str, str] = {}
        self._clid_overseer_decisions: Dict[str, Dict] = {}
        # Whole-board scanner: the active tradeable universe is the scanner's
        # top-K momentum leaders (no fixed symbol configuration — scan and see).
        self.scanner: Optional[object] = (
            PairScanner(None, self.logger)
            if _HAS_SCANNER and getattr(cfg, "SCANNER_ENABLED", False) else None
        )
        self._scanner_pull_syms: set = set()  # dynamic/configured syms armed with the general pull engine
        self._candidate_map: Dict[str, Dict] = {}  # canonical sym -> scanner candidate row
        # Universal pull scanner — scans ALL symbols using proven pull-into-H1 strategy
        self.universal_pull_scanner = UniversalPullScanner(self.logger)

        # Load per-symbol pull scalper engines. The pull scalper owns entry/exit
        # for every symbol — there is no other strategy path.
        for sym in self.symbols:
            clid_follow = self._is_clid_follow(sym)
            pull_owns = (
                bool(getattr(cfg, "PULL_ENGINE_ENABLED", {}).get(sym, False))
                and _HAS_PULL
                and not clid_follow
            )

            self._symbol_states[sym] = self.STATES["IDLE"]
            self._symbol_signals[sym] = None
            self._symbol_event_start_ts[sym] = None
            self._symbol_atr_history[sym] = []
            self._symbol_engine_failures[sym] = 0  # consecutive pull engine failures

            # ── Pull-into-H1 scalper engine (owns entry/exit when enabled) ──
            pull_eng = None
            if clid_follow:
                try:
                    cp = dict(getattr(cfg, "CLID_FOLLOW_TRAIL_PARAMS", {}).get(sym, {}) or {})
                    pull_eng = ClidFollowTrail(
                        symbol=sym,
                        logger=self.logger,
                        sl_r=float(cp.get("sl_r", 0.8)),
                        trail_r=float(cp.get("trail_r", 0.3)),
                        max_hold_bars=int(cp.get("max_hold_bars", 24)),
                        cadence_min=int(cp.get("cadence_min", 30)),
                        cadence_offset_min=int(cp.get("cadence_offset_min", 5)),
                        session=tuple(cp.get("session", (13, 21))),
                        min_conf=str(cp.get("min_conf", "moderate")),
                        round_trip_price=float(cp.get("round_trip", 2.0)),
                        atr_period=int(cp.get("atr_period", 14)),
                        direction_mode=str(cp.get("direction_mode", "clid_ft")),
                        mom_bars=int(cp.get("mom_bars", 6)),
                        mom_th=float(cp.get("mom_th", 0.25)),
                    )
                    self.logger.info(
                        f"[{sym}] CLID follow-trail enabled (mode {pull_eng.direction_mode} "
                        f"SL {pull_eng.sl_r}R trail {pull_eng.trail_r}R max_hold {pull_eng.max_hold_bars} "
                        f"cadence {pull_eng.cadence_min}m offset {pull_eng.cadence_offset_min}m "
                        f"session {pull_eng.session_lo}-{pull_eng.session_hi} "
                        f"min_conf {pull_eng.min_conf} cost {pull_eng.round_trip_price:.2f})"
                    )
                except Exception as e:
                    self.logger.warning(f"[{sym}] CLID follow-trail init failed: {e}")
                    pull_eng = None
            elif pull_owns:
                try:
                    pp = dict(getattr(cfg, "SYMBOL_PULL_PARAMS", {}).get(sym, {}) or {})
                    pull_eng = PullPrevH1Scalper(
                        symbol=sym,
                        logger=self.logger,
                        pull_r=float(pp.get("pull_r", 0.30)),
                        trail_r=float(pp.get("trail_r", 0.35)),
                        max_hold_bars=int(pp.get("max_hold", 0)),
                        round_trip_price=float(pp.get("round_trip", 0.0)),
                        min_h1_bars=int(getattr(cfg, "PULL_MIN_H1_BARS", 30)),
                        pump_atr=float(pp.get("pump_atr", getattr(cfg, "PULL_PUMP_ATR", 0.5))),
                        bigalign_enabled=bool(pp.get("bigalign_enabled", False)),
                        bigalign_mult=float(pp.get("bigalign_mult", 1.0)),
                        continuation_reentry=bool(getattr(cfg, "PULL_CONTINUATION_REENTRY", True)),
                        reverse_on_flip=bool(getattr(cfg, "PULL_REVERSE_ON_FLIP", True)),
                        liquidity_filter=bool(getattr(cfg, "PULL_LIQUIDITY_FILTER_ENABLED", True)),
                        liq_sweep_atr=float(getattr(cfg, "PULL_LIQ_SWEEP_ATR", 0.10)),
                        liq_retake_atr=float(getattr(cfg, "PULL_LIQ_RETAKE_ATR", 0.05)),
                        liq_reclaim_entry=bool(getattr(cfg, "PULL_LIQ_RECLAIM_ENTRY", True)),
                        liq_reclaim_max_age=int(getattr(cfg, "PULL_LIQ_RECLAIM_MAX_AGE", 3)),
                        disaster_reeval_atr=float(getattr(cfg, "PULL_DISASTER_REEVAL_ATR", 1.0)),
                        regime_lookback=int(getattr(cfg, "PULL_REGIME_LOOKBACK", 4)),
                        regime_min_body=float(getattr(cfg, "PULL_REGIME_MIN_BODY", 0.55)),
                        regime_max_wick=float(getattr(cfg, "PULL_REGIME_MAX_WICK", 0.35)),
                        regime_weak_wick=float(getattr(cfg, "PULL_REGIME_WEAK_WICK", 0.50)),
                        regime_strong_bars=int(getattr(cfg, "PULL_REGIME_STRONG_BARS", 2)),
                    )
                    self.logger.info(
                        f"[{sym}] Pull scalper enabled (pull {pull_eng.pull_r}R "
                        f"trail {pull_eng.trail_r}R max_hold {pull_eng.max_hold_bars} "
                        f"cost {pull_eng.round_trip_price:.2f} "
                        f"liq {'ON' if pull_eng.liquidity_filter else 'OFF'} "
                        f"reclaim={'ON' if pull_eng.liq_reclaim_entry else 'OFF'})"
                    )
                except Exception as e:
                    self.logger.warning(f"[{sym}] Pull scalper init failed: {e}")
                    pull_eng = None
            self._symbol_pull_engine[sym] = pull_eng
            self._symbol_pull_entry[sym] = False
            self._symbol_pull_cache_ts[sym] = 0.0

        # Legacy single-symbol reference (use first symbol for backward compat)
        first_sym = self.symbols[0] if self.symbols else cfg.SYMBOL

        self.risk_manager = RiskManager()

        self.state: str = self.STATES["IDLE"]
        self.symbol: str = first_sym
        self.magic: int = cfg.MAGIC_NUMBER
        self._running = False
        self._starting_balance: Optional[float] = None
        self.is_demo: bool = True  # set to False by initialize() or initialize_with_credentials()

        self._current_signal: Optional[Dict] = None
        self._last_tick: Optional[Dict] = None
        self._last_signal_diag_key: Optional[str] = None
        self._last_signal_diag_time = 0.0
        self._last_signal_found_key: Optional[str] = None
        self._last_signal_found_time = 0.0
        self._last_signal_blocked_key: Optional[str] = None
        self._last_signal_blocked_time = 0.0

        self._accounts_file: str = os.path.join(os.path.dirname(os.path.dirname(__file__)), "accounts.json")
        self._account_id: Optional[str] = None
        self._state_file: Optional[str] = None
        self._last_state_write = 0.0
        self._last_low_balance_log = 0.0
        self._history_ident: Optional[str] = None
        self.position_manager = PositionManager(None)
        self.trade_executor = TradeExecutor(None, self.logger)
        self._reconnect_attempts = 0
        self._last_reconnect_time = 0.0
        self._reconnect_backoff_max = 60.0

        self._can_trade_cb = None
        self._winding_down = False

        # News-aware trading
        self.news_calendar = EconomicCalendar(
            cache_path="data/calendar_cache.pkl",
            cache_ttl_hours=cfg.NEWS_CACHE_TTL_HOURS,
            user_events_path=cfg.NEWS_USER_EVENTS_PATH,
            jblanked_api_key=cfg.JBLANKED_API_KEY,
            finnhub_api_key=cfg.FINNHUB_API_KEY,
        ) if cfg.NEWS_AWARE_ENABLED else None
        self.news_state = NewsStateMachine(
            pre_window_min=cfg.NEWS_PRE_WINDOW_MINUTES,
            spike_window_min=cfg.NEWS_SPIKE_WINDOW_MINUTES,
            post_window_min=cfg.NEWS_POST_WINDOW_MINUTES,
        ) if cfg.NEWS_AWARE_ENABLED else None
        if self.news_state and self.news_calendar:
            self.news_state.set_calendar(self.news_calendar)
            ev = self.news_calendar.get_next_event()
            if ev:
                self.logger.info(f"[NEWS] Next event: '{ev['title']}' @ {ev['datetime'].strftime('%H:%M UTC %d-%b')}")
            else:
                self.logger.info("[NEWS] No upcoming events found")
        self._shutdown_deadline = None
        self._last_sub_check = 0.0
        self._creds: Optional[Dict] = None
        self._last_market_status_check = 0.0
        self._market_check_interval = 60


    def _check_market_dynamic(self) -> Optional[bool]:
        now = time.time()
        if now - self._last_market_status_check < self._market_check_interval:
            return None
        self._last_market_status_check = now
        if not self.client:
            return None
        try:
            info = self.client.get_symbol_info(self.symbol)
            if info is None:
                return None
            return info.get("market_status") == "TRADEABLE"
        except Exception:
            return None

    @staticmethod
    def _fmt_leverages(levs: dict) -> str:
        """Render the per-asset-class leverage map (leverage is dynamic per
        instrument type, NOT a single account value)."""
        if not levs:
            return "per-instrument (n/a)"
        parts = []
        for cls, lev in levs.items():
            cur = lev.get("current") if isinstance(lev, dict) else None
            if cur:
                parts.append(f"{cls} 1:{cur}")
        return " | ".join(parts) if parts else "per-instrument (n/a)"


    def _low_balance_msg(self, balance: float) -> str:
        return (
            f"Insufficient funds, please top up your account to continue trading. "
            f"Low balance (${balance:.2f}) — waiting for deposit. "
            f"Minimum ${cfg.MIN_BALANCE:.2f} required to start trading."
        )

    def _log_low_balance(self, balance: float, force: bool = False):
        now = time.time()
        if not force and now - self._last_low_balance_log < 60:
            return
        self._last_low_balance_log = now
        self.logger.warning(self._low_balance_msg(balance))

    async def _notify(self, ntype: str, title: str, message: str, data: Optional[Dict] = None):
        ident = getattr(self, '_account_id', None) or cfg.CAPITAL_IDENTIFIER or "unknown"
        try:
            from app.subscription import create_notification
            await create_notification(ident, ntype, title, message, data)
        except Exception as e:
            self.logger.warning(f"Notification failed ({ntype}): {e}")

    def _attach_client(self, client, demo: Optional[bool] = None, identifier: Optional[str] = None) -> None:
        self.client = client
        if self.scanner is not None:
            self.scanner.client = client
        if getattr(self, "position_manager", None) is None:
            self.position_manager = PositionManager(client)
        else:
            self.position_manager.bind_client(client)
        if not self._history_ident:
            raw_id = identifier or self._account_id or getattr(client, "identifier", None) or cfg.CAPITAL_IDENTIFIER
            base = str(raw_id or "").strip().lower()
            if base.endswith("__live"):
                base = base[:-6]
            if base and base != "unknown":
                is_d = self.is_demo if demo is None else bool(demo)
                self._history_ident = base if is_d else f"{base}__live"
        if self._history_ident:
            self.position_manager.owner_identifier = self._history_ident
        self.position_manager._sync_ownership_to_client()
        self.trade_executor = TradeExecutor(client, self.logger)

    async def initialize(self) -> bool:
        n_cfg = len(self.symbols)
        scanner_on = bool(getattr(cfg, "SCANNER_ENABLED", False))
        self.is_demo = cfg.CAPITAL_DEMO
        self.logger.info(
            f"Initializing multi-symbol pull-into-H1 scalper (whole-board scanner) — "
            f"{n_cfg} configured symbol(s), board scanner {'ENABLED' if scanner_on else 'disabled'}, "
            f"auto-tune {'ON' if getattr(cfg, 'PULL_AUTO_TUNE_ENABLED', True) else 'OFF'}"
        )
        self.logger.info(f"Config: LOT_MULTIPLIER={cfg.LOT_MULTIPLIER}")
        self.logger.warning(
            f"*** ACCOUNT TYPE: {'DEMO' if cfg.CAPITAL_DEMO else 'LIVE'} *** "
            f"Signals computed from {'DEMO' if cfg.CAPITAL_DEMO else 'LIVE'} chart data. "
            f"Base URL: {'demo-api-capital' if cfg.CAPITAL_DEMO else 'api-capital'}.backend-capital.com"
        )

        self.logger.info("Broker: Capital.com (REST API)")
        new_client = CapitalClient()
        self._attach_client(new_client, demo=cfg.CAPITAL_DEMO, identifier=cfg.CAPITAL_IDENTIFIER)
        success = self.client.initialize(
            api_key=cfg.CAPITAL_API_KEY,
            identifier=cfg.CAPITAL_IDENTIFIER,
            password=cfg.CAPITAL_PASSWORD,
            demo=cfg.CAPITAL_DEMO,
        )

        if success:
            self._reconnect_attempts = 0
            info = self.client.get_account_info()
            if info:
                if self._starting_balance is None:
                    self._starting_balance = info["balance"]
                self.logger.info(
                    f"Connected: {info['name']} | "
                    f"Balance: ${info['balance']:.2f} | "
                    f"Leverage (per instrument): {self._fmt_leverages(info.get('leverages'))}"
                )
                if info["balance"] < cfg.MIN_BALANCE:
                    self._log_low_balance(info["balance"], force=True)
                    self.state = self.STATES["WAITING_FOR_FUNDS"]
                    for sym in self.symbols:
                        self._symbol_states[sym] = self.STATES["WAITING_FOR_FUNDS"]
                else:
                    self.state = self.STATES["IDLE"]
                    for sym in self.symbols:
                        self._symbol_states[sym] = self.STATES["IDLE"]
            else:
                self.state = self.STATES["IDLE"]
            return True
        else:
            err = self.client.last_error()
            self.logger.error(f"Connection failed: {err}")
            self.state = self.STATES["IDLE"]
            return False

    async def initialize_with_credentials(self, api_key: str, identifier: str, password: str, demo: bool = True) -> bool:
        self._creds = {"api_key": api_key, "identifier": identifier, "password": password, "demo": demo}
        self.is_demo = demo
        new_client = CapitalClient()
        self._attach_client(new_client, demo=demo, identifier=identifier)
        self.logger.info(f"Connecting to Capital.com — account type: {'DEMO' if demo else 'LIVE'}")
        self.logger.warning(
            f"*** ACCOUNT TYPE: {'DEMO' if demo else 'LIVE'} *** "
            f"Signals computed from {'DEMO' if demo else 'LIVE'} chart data. "
            f"Base URL: {'demo-api-capital' if demo else 'api-capital'}.backend-capital.com"
        )
        success = self.client.initialize(
            api_key=api_key,
            identifier=identifier,
            password=password,
            demo=demo,
        )

        if success:
            self._reconnect_attempts = 0
            info = self.client.get_account_info()
            if info:
                if self._starting_balance is None:
                    self._starting_balance = info["balance"]
                self.logger.info(f"Account connected ✓")
                self.logger.info(
                    f"Balance: ${info['balance']:.2f} | "
                    f"Leverage (per instrument): {self._fmt_leverages(info.get('leverages'))}"
                )
                if info["balance"] < cfg.MIN_BALANCE:
                    self._log_low_balance(info["balance"], force=True)
                    self.state = self.STATES["WAITING_FOR_FUNDS"]
                    for sym in self.symbols:
                        self._symbol_states[sym] = self.STATES["WAITING_FOR_FUNDS"]
                else:
                    self.state = self.STATES["IDLE"]
                    for sym in self.symbols:
                        self._symbol_states[sym] = self.STATES["IDLE"]
                self._write_state()
                self._verify_symbol_epics()
                return True
            self.state = self.STATES["IDLE"]
            for sym in self.symbols:
                self._symbol_states[sym] = self.STATES["IDLE"]
            self._write_state()
            self._verify_symbol_epics()
            return True
        else:
            err = self.client.last_error()
            self.logger.error("Authentication failed. Update your API key and password.")
            self.state = self.STATES["STOPPED"]
            for sym in self.symbols:
                self._symbol_states[sym] = self.STATES["STOPPED"]
            return False

    def _verify_symbol_epics(self):
        """Log the resolved epic + market status for every configured symbol."""
        try:
            for sym in self.symbols:
                if self._is_blacklisted(sym):
                    self.logger.info(f"[{sym}] Skipped (blacklisted)")
                    continue
                info = self.client.get_symbol_info(sym)
                if info is None:
                    self.logger.warning(
                        f"[{sym}] Epic check: '{self.client._resolve_epic(sym)}' "
                        f"NOT resolvable — market_status unknown, symbol cannot trade"
                    )
                else:
                    self.logger.info(
                        f"[{sym}] Epic check: '{self.client._resolve_epic(sym)}' -> "
                        f"name={info.get('name')} status={info.get('market_status')}"
                    )
        except Exception as e:
            self.logger.warning(f"Epic verification failed: {e}")

    # ── Whole-board scanner: dynamic tradeable universe ──────────────
    # The bot does NOT rely on the configured symbol list. Each scan the
    # PairScanner pulls the full market board, screens it, ranks by momentum
    # and keeps the top-K as the active universe. Symbols are canonicalized to
    # configured codes (GOLD -> XAUUSD) so positions/state never double-key.

    @staticmethod
    def _is_blacklisted(sym: str) -> bool:
        return str(sym or "").strip().upper() in getattr(cfg, "BLACKLIST_SYMBOLS", set())

    def _canon_sym(self, key: str) -> str:
        key = str(key or "").strip().upper()
        if not key:
            return ""
        if self.client is None:
            return key
        try:
            epic = self.client._resolve_epic(key)
        except Exception:
            return key
        for s in self.symbols:
            try:
                if self.client._resolve_epic(s) == epic:
                    return s
            except Exception:
                continue
        return key

    def _make_general_pull_engine(self, sym: str) -> Optional[object]:
        if not _HAS_PULL or PullPrevH1Scalper is None:
            return None
        round_trip = 0.0
        cand = self._candidate_map.get(sym) or {}
        try:
            spread = float(cand.get("spread") or 0)
            if spread > 0:
                round_trip = spread
        except (TypeError, ValueError):
            round_trip = 0.0
        # Self-calibrate: use explicit SYMBOL_PULL_PARAMS if present, else
        # auto-tune from the symbol's own recent structure (cached/refreshed).
        pp = {}
        if _HAS_AUTO_TUNE and pull_auto_tune is not None:
            try:
                pp = pull_auto_tune.get_pull_params(sym, self.client, self.logger)
            except Exception as e:
                self.logger.debug(f"[{sym}] auto-tune failed: {e}")
                pp = {}
        if not pp:
            pp = {
                "pull_r": float(getattr(cfg, "SCANNER_PULL_R", 0.30)),
                "trail_r": float(getattr(cfg, "SCANNER_TRAIL_R", 0.35)),
                "max_hold": int(getattr(cfg, "SCANNER_MAX_HOLD", 12)),
            }
        return PullPrevH1Scalper(
            symbol=sym,
            logger=self.logger,
            pull_r=float(pp.get("pull_r", getattr(cfg, "SCANNER_PULL_R", 0.30))),
            trail_r=float(pp.get("trail_r", getattr(cfg, "SCANNER_TRAIL_R", 0.35))),
            max_hold_bars=int(pp.get("max_hold", getattr(cfg, "SCANNER_MAX_HOLD", 12))),
            round_trip_price=round_trip,
            min_h1_bars=int(getattr(cfg, "PULL_MIN_H1_BARS", 30)),
            pump_atr=float(pp.get("pump_atr", getattr(cfg, "PULL_PUMP_ATR", 0.5))),
            bigalign_enabled=bool(pp.get("bigalign_enabled", False)),
            bigalign_mult=float(pp.get("bigalign_mult", 1.0)),
            continuation_reentry=bool(getattr(cfg, "PULL_CONTINUATION_REENTRY", True)),
            reverse_on_flip=bool(getattr(cfg, "PULL_REVERSE_ON_FLIP", True)),
            liquidity_filter=bool(getattr(cfg, "PULL_LIQUIDITY_FILTER_ENABLED", True)),
            liq_sweep_atr=float(getattr(cfg, "PULL_LIQ_SWEEP_ATR", 0.10)),
            liq_retake_atr=float(getattr(cfg, "PULL_LIQ_RETAKE_ATR", 0.05)),
            liq_reclaim_entry=bool(getattr(cfg, "PULL_LIQ_RECLAIM_ENTRY", True)),
            liq_reclaim_max_age=int(getattr(cfg, "PULL_LIQ_RECLAIM_MAX_AGE", 3)),
            disaster_reeval_atr=float(getattr(cfg, "PULL_DISASTER_REEVAL_ATR", 1.0)),
            regime_lookback=int(getattr(cfg, "PULL_REGIME_LOOKBACK", 4)),
            regime_min_body=float(getattr(cfg, "PULL_REGIME_MIN_BODY", 0.55)),
            regime_max_wick=float(getattr(cfg, "PULL_REGIME_MAX_WICK", 0.35)),
            regime_weak_wick=float(getattr(cfg, "PULL_REGIME_WEAK_WICK", 0.50)),
            regime_strong_bars=int(getattr(cfg, "PULL_REGIME_STRONG_BARS", 2)),
        )

    def _ensure_symbol_state(self, sym: str) -> None:
        """Create per-symbol state + a general pull engine for a scanner
        candidate. The pull engine owns entry/exit for EVERY scan trade."""
        if self._is_blacklisted(sym):
            # Blacklisted pair (DE40/JP225/US500): never arm a pull engine, so
            # no NEW entries ever fire here. State is kept only so any
            # already-open position is still recovered and managed (never
            # orphan a live trade).
            if sym not in self._symbol_states:
                self._symbol_states[sym] = self.STATES["IDLE"]
                self._symbol_signals[sym] = None
                self._symbol_event_start_ts[sym] = None
                self._symbol_atr_history[sym] = []
                self._symbol_pull_engine[sym] = None
                self._symbol_pull_entry[sym] = False
                self._symbol_pull_cache_ts[sym] = 0.0
            return

        if sym in self._symbol_states:
            # Configured symbol that is not pull-owned (e.g. US500): arm the
            # general engine once it becomes an active scanner candidate.
            if (self._symbol_pull_engine.get(sym) is None
                    and not getattr(cfg, "PULL_ENGINE_ENABLED", {}).get(sym, False)):
                eng = self._make_general_pull_engine(sym)
                self._symbol_pull_engine[sym] = eng
                self._symbol_pull_entry[sym] = False
                self._symbol_pull_cache_ts[sym] = 0.0
                if eng is not None:
                    self._scanner_pull_syms.add(sym)
                self.logger.info(
                    f"[SCANNER] Armed general pull engine for {sym} "
                    f"(pull {eng.pull_r}R trail {eng.trail_r}R hold {eng.max_hold_bars})"
                    if eng is not None else f"[SCANNER] No pull engine for {sym} (module missing)"
                )
            return

        self._symbol_states[sym] = self.STATES["IDLE"]
        self._symbol_signals[sym] = None
        self._symbol_event_start_ts[sym] = None
        self._symbol_atr_history[sym] = []
        self._symbol_pull_engine[sym] = self._make_general_pull_engine(sym)
        self._symbol_pull_entry[sym] = False
        self._symbol_pull_cache_ts[sym] = 0.0
        self._scanner_pull_syms.add(sym)
        eng = self._symbol_pull_engine.get(sym)
        self.logger.info(
            f"[SCANNER] Active candidate {sym}: pull scalper armed "
            f"(pull {eng.pull_r}R trail {eng.trail_r}R hold {eng.max_hold_bars})"
            if eng is not None else f"[SCANNER] Active candidate {sym}: no pull engine (module missing)"
        )

    def _current_candidates(self) -> List[str]:
        """Scanner top-K epics (canonicalized), or [] if the scanner is not ready.

        When the universal scanner is disabled the whole-board scan is skipped
        entirely — the bot only trades the manually configured symbols.
        """
        if not getattr(cfg, "UNIVERSAL_SCANNER_ENABLED", False):
            return []
        if self.scanner is None or getattr(self.scanner, "client", None) is None:
            return []
        try:
            cands = self.scanner.scan() or []
        except Exception as e:
            self.logger.debug(f"[SCANNER] scan failed: {e}")
            return []
        self._candidate_map = {}
        out, seen = [], set()
        for c in cands:
            s = self._canon_sym(c.get("epic", ""))
            if not s or s in seen or self._is_blacklisted(s):
                continue
            seen.add(s)
            out.append(s)
            self._candidate_map[s] = c
        return out

    async def shutdown(self, grace_period: float = 25.0, close_positions: bool = True):
        self._winding_down = True
        self._shutdown_deadline = time.time() + grace_period
        self.logger.info(
            f"Shutdown requested, managing {self.position_manager.open_count} open position(s) "
            f"gracefully (timeout={grace_period:.0f}s)..."
        )
        while self._running and self.position_manager.open_count > 0:
            if time.time() > self._shutdown_deadline:
                if close_positions:
                    self.logger.warning(
                        f"Grace period expired, force-closing {self.position_manager.open_count} position(s)"
                    )
                    if hasattr(self, 'trade_executor'):
                        for pos_data in self.trade_executor.close_all_bot_positions():
                            self.position_manager.note_closed(pos_data, exit_reason="shutdown")
                else:
                    self.logger.warning(
                        f"Grace period expired, leaving {self.position_manager.open_count} position(s) "
                        f"for the new leader to recover"
                    )
                break
            await asyncio.sleep(0.5)
        self._running = False
        client = getattr(self, 'client', None)
        if client is not None:
            try:
                client.shutdown()
            except Exception as e:
                self.logger.warning(f"Broker client shutdown failed: {e}")
        self.logger.info("Bot shutdown complete")

    def set_can_trade_callback(self, cb):
        self._can_trade_cb = cb

    async def run(self):
        self._running = True
        self.logger.info("Bot loop started")

        while self._running:
            try:
                await self._tick()
                await asyncio.sleep(1)
            except asyncio.CancelledError:
                break
            except Exception as e:
                self.logger.error(f"Bot loop error: {e}")
                await asyncio.sleep(5)

        self.logger.info("Bot loop ended")

    async def _tick(self):
        failover = getattr(self, '_failover', None)
        if failover and not await failover.can_manage():
            await asyncio.sleep(5)
            return

        active_syms = self._current_candidates()
        held_syms = [
            p.get("_symbol_code")
            for p in self.position_manager.open_positions
            if p.get("_symbol_code")
        ]
        refresh_syms = list(dict.fromkeys(list(self.symbols) + active_syms + held_syms))
        pnl_data = self.position_manager.refresh(symbols=refresh_syms)

        if self.state == self.STATES["STOPPED"]:
            self._running = False
            self._write_state(force=True)
            return

        now_t = time.time()
        if self._can_trade_cb and now_t - self._last_sub_check >= 30.0:
            self._last_sub_check = now_t
            can_trade = await self._can_trade_cb()
            if not can_trade and not self._winding_down:
                self._winding_down = True
                self.logger.warning("Subscription expired. Completing open trades, then stopping.")
            if self._winding_down and pnl_data["open_count"] == 0 and not pnl_data.get("stale"):
                reason = "shutdown" if self._shutdown_deadline is not None else "expired subscription"
                self.logger.warning(f"All trades closed. Stopping bot due to {reason}.")
                self.state = self.STATES["STOPPED"]
                self._running = False
                self._write_state(force=True)
                return

        if getattr(self, '_shutdown_deadline', None) and now_t > self._shutdown_deadline:
            if pnl_data["open_count"] > 0 and not pnl_data.get("stale"):
                self.logger.warning(
                    f"Shutdown deadline passed, force-closing {pnl_data['open_count']} position(s)"
                )
                for pos_data in self.trade_executor.close_all_bot_positions():
                    self.position_manager.note_closed(pos_data, exit_reason="shutdown")

        if not self.client.is_connected():
            now_t = time.time()
            backoff = min(2 ** self._reconnect_attempts, self._reconnect_backoff_max)
            if now_t - self._last_reconnect_time >= backoff:
                self.logger.warning(
                    f"Connection lost, reconnecting "
                    f"(attempt {self._reconnect_attempts + 1}, "
                    f"backoff={backoff:.0f}s)..."
                )
                if self._creds:
                    ok = await self.initialize_with_credentials(**self._creds)
                else:
                    ok = await self.initialize()
                if ok:
                    self._reconnect_attempts = 0
                    self.logger.info("Reconnected successfully")
                else:
                    self._reconnect_attempts += 1
                self._last_reconnect_time = now_t
            max_reconnect = getattr(cfg, "MAX_RECONNECT_ATTEMPTS", 10)
            if self._reconnect_attempts >= max_reconnect:
                self.logger.warning(
                    f"Connection lost after {self._reconnect_attempts} attempts — "
                    f"force-closing all positions to prevent unprotected exposure"
                )
                for sym in self.symbols:
                    closed = self.trade_executor.close_all_bot_positions(symbol=sym)
                    for pos_data in closed:
                        self.position_manager.note_closed(pos_data, exit_reason="reconnect_fail")
                self.state = self.STATES["STOPPED"]
                for sym in self.symbols:
                    self._symbol_states[sym] = self.STATES["STOPPED"]
                self._running = False
            self._write_state()
            return

        acct = self.client.get_account_info()
        balance = acct.get("balance", 0) if acct else 0
        has_open = pnl_data.get("open_count", 0) > 0

        if self.state == self.STATES["WAITING_FOR_FUNDS"]:
            if balance >= cfg.MIN_BALANCE:
                self.logger.info(
                    f"Deposit detected: balance ${balance:.2f} meets minimum "
                    f"${cfg.MIN_BALANCE:.2f}. Resuming trading."
                )
                self.state = self.STATES["IDLE"]
                for sym in self.symbols:
                    sym_positions = [p for p in pnl_data.get("positions", []) if p.get("_symbol_code") == sym]
                    self._symbol_states[sym] = self.STATES["IN_TRADE"] if sym_positions else self.STATES["IDLE"]
                self._write_state()
            elif not has_open:
                self._log_low_balance(balance)
                self.state = self.STATES["WAITING_FOR_FUNDS"]
                for sym in self.symbols:
                    self._symbol_states[sym] = self.STATES["WAITING_FOR_FUNDS"]
                self._write_state()
                return
        elif self.state != self.STATES["IN_TRADE"] and balance < cfg.MIN_BALANCE:
            self._log_low_balance(balance, force=True)
            self.state = self.STATES["WAITING_FOR_FUNDS"]
            for sym in self.symbols:
                sym_positions = [p for p in pnl_data.get("positions", []) if p.get("_symbol_code") == sym]
                if sym_positions:
                    self._symbol_states[sym] = self.STATES["IN_TRADE"]
                else:
                    self._symbol_states[sym] = self.STATES["WAITING_FOR_FUNDS"]
            self._write_state()
            return

        await self._update_news_state()

        # ── Dynamic universe: ONE scanner ranks ALL tradable pairs by the
        # proven pull-into-H1 edge. The whole-board momentum scan is the cheap
        # first stage that narrows ~4000 markets to the top-K leaders; those
        # candidates are merged with the configured symbols and handed to the
        # universal pull scanner, which evaluates every pair the same way.
        # Eligible pairs are then traded by the per-symbol pull engines (single
        # source of truth for entry/exit state). ─────────────────────────────
        # 1. Whole-board momentum leaders (cheap pre-filter across all markets).
        #    Empty when the universal scanner is disabled (manual universe only).
        scan_candidates = self._current_candidates()

        # 2. Universal pull-into-H1 scanner: ranks the FULL universe (configured
        #    symbols + whole-board candidates) by the proven strategy's edge.
        #    DISABLED by default — only runs when UNIVERSAL_SCANNER_ENABLED=true.
        scan_rank = []
        if getattr(cfg, "UNIVERSAL_SCANNER_ENABLED", False):
            try:
                scan_rank = await self.universal_pull_scanner.scan_all(
                    self.client, symbols=scan_candidates,
                )
            except Exception as e:
                self.logger.debug(f"[UNIVERSAL PULL] scan failed: {e}")
                scan_rank = []

        # 3. Combine into one priority-ordered active universe. With the
        #    universal scanner OFF this is the manually configured symbols plus
        #    any symbol still holding an open position (never orphan a trade).
        active_syms: List[str] = []
        seen = set()

        def _add(sym: str):
            if not sym or sym in seen:
                return
            seen.add(sym)
            active_syms.append(sym)

        if not getattr(cfg, "UNIVERSAL_SCANNER_ENABLED", False):
            for sym in self.symbols:
                if not self._is_blacklisted(sym):
                    _add(sym)
        for r in scan_rank:
            _add(self._canon_sym(r.get("symbol", "")))
        for sym in list(self._symbol_states.keys()):
            sym_open = any(p.get("_symbol_code") == sym for p in pnl_data.get("positions", []))
            if sym_open:
                _add(sym)
        if not active_syms:
            active_syms = [s for s in self.symbols if not self._is_blacklisted(s)]
            self.logger.debug("[SCANNER] No candidates yet — falling back to configured symbols")

        # The proven PullPrevH1Scalper lives on the per-symbol engine. Feeding the
        # scanner's best signal back into that engine keeps one state machine.
        best_signal = scan_rank[0].get("entry_signal") if scan_rank else None
        if best_signal and best_signal.get("direction"):
            best_sym = self._canon_sym(scan_rank[0].get("symbol", ""))
            self.logger.info(
                f"[UNIVERSAL PULL] Best edge: {best_sym} "
                f"{best_signal['direction']} @ {best_signal.get('entry', 0):.2f} "
                f"(atp={scan_rank[0].get('atr', 0):.2f})"
            )

        for sym in active_syms:
            self._ensure_symbol_state(sym)
            await self._tick_symbol(sym, pnl_data, balance)

        if self.state not in (self.STATES["STOPPED"], self.STATES["WAITING_FOR_FUNDS"]):
            has_trade = any(s == self.STATES["IN_TRADE"] for s in self._symbol_states.values())
            self.state = self.STATES["IN_TRADE"] if has_trade else self.STATES["IDLE"]

        self._write_state()

    # ── Global margin guard ─────────────────────────────────────────
    # When a NEW entry is rejected for insufficient margin we stop firing further
    # NEW entries everywhere and wait until free margin recovers (an open trade
    # closing frees margin). Existing positions are always managed/exited.

    @staticmethod
    def _is_margin_error(text: str) -> bool:
        t = (text or "").lower()
        if not t:
            return False
        return any(k in t for k in (
            "margin", "not enough", "insufficient", "available funds",
            "rejected_margin", "free margin", "not sufficient",
        ))

    async def _tick_symbol(self, sym: str, pnl_data: Dict, balance: float = 0.0):
        state = self._symbol_states[sym]

        if state == self.STATES["STOPPED"]:
            return

        sym_open = any(
            p.get("_symbol_code") == sym
            for p in pnl_data.get("positions", [])
        )

        if sym_open and state not in (self.STATES["IN_TRADE"], self.STATES["STOPPED"]):
            self.logger.info(f"[{sym}] Recovered open position(s), resuming management")
            self._symbol_states[sym] = self.STATES["IN_TRADE"]
            state = self.STATES["IN_TRADE"]
            if not self._symbol_event_start_ts.get(sym):
                self._symbol_event_start_ts[sym] = time.time()
            if not self._symbol_signals.get(sym):
                sym_positions = [p for p in pnl_data.get("positions", []) if p.get("_symbol_code") == sym]
                if sym_positions:
                    pos = sym_positions[0]
                    direction = pos.get("type", "BUY")
                    entry_price = pos.get("price_open", 0)
                    broker_sl = pos.get("sl") or 0
                    broker_tp = pos.get("tp") or 0
                    atr_val = 0.0
                    try:
                        m1_data = self.client.get_rates(sym, cfg.SIGNAL_TIMEFRAME, 500)
                        if m1_data is not None and len(m1_data) >= 20:
                            atr_val = self._compute_atr_m5(m1_data, cfg.ATR_PERIOD)
                    except Exception:
                        pass
                    if atr_val <= 0:
                        atr_val = entry_price * 0.001
                    age_bars = self._position_age_bars(pos)
                    sl_dist = atr_val * getattr(cfg, "SL_ATR_MULTIPLIER", 1.0)
                    tp_dist = atr_val * getattr(cfg, "TP1_MULTIPLIER", 2.0)
                    if direction == "BUY":
                        sl = broker_sl if broker_sl > 0 else entry_price - sl_dist
                        tp = broker_tp if broker_tp > 0 else entry_price + tp_dist
                    else:
                        sl = broker_sl if broker_sl > 0 else entry_price + sl_dist
                        tp = broker_tp if broker_tp > 0 else entry_price - tp_dist
                    # Every recovered position is a pull trade — the pull engine
                    # owns its exit path (pump / trail / signal-flip / daily guards).
                    pull_owns_rec = (bool(getattr(cfg, "PULL_ENGINE_ENABLED", {}).get(sym, False))
                                     or sym in self._scanner_pull_syms)
                    self._symbol_signals[sym] = {
                        "signal_type": "pull",
                        "direction": direction,
                        "sl": sl,
                        "tp1": tp,
                        "atr": atr_val,
                        "score": 0.5,
                        "recovered": True,
                    }
                    if pull_owns_rec:
                        pull_eng = self._symbol_pull_engine.get(sym)
                        if pull_eng is not None:
                            pull_eng.adopt_position(direction, entry_price, atr=atr_val, age_bars=age_bars)
                            self._symbol_pull_entry[sym] = True
                        else:
                            self.logger.warning(
                                f"[{sym}] Recovered position but pull engine missing — closing"
                            )
                            try:
                                closed_rec = self.trade_executor.close_all_bot_positions(symbol=sym)
                                for pos_data in closed_rec:
                                    self.position_manager.note_closed(
                                        pos_data, exit_reason="engine_missing", score=0)
                            except Exception:
                                pass
                    self.logger.info(
                        f"[{sym}] Reconstructed signal: {direction} entry={entry_price:.2f} "
                        f"sl={sl:.2f} tp={tp if tp else 'n/a'} atr={atr_val:.2f} type=pull"
                    )
            else:
                # Signal still present but the position vanished long enough to
                # drop _symbol_pull_entry: re-arm the pull engine so the exit
                # circuit (trail / signal-flip) resumes instead of leaving the
                # recovered trade permanently unmanaged.
                if (not self._symbol_pull_entry.get(sym, False)
                        and (bool(getattr(cfg, "PULL_ENGINE_ENABLED", {}).get(sym, False))
                             or sym in self._scanner_pull_syms)):
                    pull_eng = self._symbol_pull_engine.get(sym)
                    sym_positions = [p for p in pnl_data.get("positions", []) if p.get("_symbol_code") == sym]
                    if pull_eng is not None and sym_positions:
                        pos = sym_positions[0]
                        atr_val = 0.0
                        try:
                            m1_data = self.client.get_rates(sym, cfg.SIGNAL_TIMEFRAME, 500)
                            if m1_data is not None and len(m1_data) >= 20:
                                atr_val = self._compute_atr_m5(m1_data, cfg.ATR_PERIOD)
                        except Exception:
                            pass
                        if atr_val <= 0:
                            atr_val = float(self._symbol_signals[sym].get("atr") or 0.0)
                        pull_eng.adopt_position(
                            pos.get("type", "BUY"),
                            pos.get("price_open", 0) or 0,
                            atr=atr_val,
                            age_bars=self._position_age_bars(pos),
                        )
                        self._symbol_pull_entry[sym] = True
                        self.logger.info(
                            f"[{sym}] Re-armed pull engine on recovered position "
                            f"({pos.get('type', 'BUY')} @ {pos.get('price_open', 0)})"
                        )

        info = self.client.get_symbol_info(sym)
        market_open = info is not None and info.get("market_status") == "TRADEABLE"

        if not market_open:
            if state == self.STATES["IN_TRADE"]:
                if sym_open:
                    self.logger.info(f"[{sym}] Market closed, managing open positions only")
                else:
                    self.logger.info(f"[{sym}] Market closed, no open positions, pausing")
                    self._symbol_states[sym] = self.STATES["MARKET_CLOSED"]
                    self._last_market_status_check = 0.0
            elif state != self.STATES["MARKET_CLOSED"]:
                self.logger.info(f"[{sym}] Market closed, pausing until reopen")
                self._symbol_states[sym] = self.STATES["MARKET_CLOSED"]
                self._last_market_status_check = 0.0
            return
        elif state == self.STATES["MARKET_CLOSED"]:
            info = self.client.get_symbol_info(sym)
            if info is not None and info.get("market_status") == "TRADEABLE":
                self.logger.info(f"[{sym}] Market reopened, resuming normal operation")
                self._symbol_states[sym] = self.STATES["IDLE"]
            return

        if self._winding_down:
            if state == self.STATES["IN_TRADE"]:
                await self._handle_in_trade(sym, pnl_data)
            return

        # Per-symbol balance gate: each symbol only trades once balance reaches
        # its minimum (e.g. US500 unlocks at $30). Open positions are never
        # orphaned — if a trade is open, it stays IN_TRADE and is managed.
        sym_min_balance = cfg.SYMBOL_MIN_BALANCE.get(sym, cfg.MIN_BALANCE)
        if balance < sym_min_balance:
            if state != self.STATES["WAITING_FOR_FUNDS"] and not sym_open:
                self.logger.info(
                    f"[{sym}] Balance ${balance:.2f} below ${sym_min_balance:.2f} "
                    f"threshold — waiting for funds"
                )
                self._symbol_states[sym] = self.STATES["WAITING_FOR_FUNDS"]
            if not sym_open:
                return

        state = self._symbol_states[sym]

        if state == self.STATES["IN_TRADE"]:
            await self._handle_in_trade(sym, pnl_data)
        elif pnl_data.get("stale"):
            return
        elif state == self.STATES["WAITING_FOR_FUNDS"]:
            await self._handle_waiting_for_funds(sym)
        else:
            failover = getattr(self, '_failover', None)
            if failover and not await failover.can_trade():
                return
            await self._search_symbol(sym, pnl_data)

    async def _update_news_state(self):
        if self.news_state is None:
            return
        try:
            state = self.news_state.update()
            prev = getattr(self, '_prev_news_state', None)
            if state != prev:
                self.logger.info(f"[NEWS] State: {state}")
                self._prev_news_state = state
                info = self.news_state.get_state_info()
                event = info.get("last_event")
                event_title = event.get("title", "Unknown") if event else None
                if state == "PRE_NEWS" and event_title:
                    mins_until = int((event['datetime'] - datetime.now(timezone.utc)).total_seconds() / 60)
                    await self._notify(
                        "news_alert",
                        "News Alert",
                        f"{event_title} in ~{mins_until} min — bot continues trading normally",
                        {"state": state, "event": event_title},
                    )
                elif state == "SPIKE":
                    await self._notify(
                        "news_alert",
                        "Volatility Spike",
                        f"High volatility detected ({'event' if event_title else 'unknown cause'}) — bot continues trading normally",
                        {"state": state, "event": event_title},
                    )
                elif state == "POST_NEWS" and event_title:
                    await self._notify(
                        "news_alert",
                        "Post-News Window",
                        f"{event_title} passed — elevated volatility possible for ~60 min",
                        {"state": state, "event": event_title},
                    )
        except Exception as e:
            self.logger.debug(f"[NEWS] State update failed: {e}")

    @staticmethod
    def _compute_atr_m5(m1_data: pd.DataFrame, period: int = 14) -> float:
        """Resample M1 -> completed M5 bars and return the trailing ATR."""
        try:
            m1_idx = m1_data.set_index("time") if "time" in m1_data.columns else m1_data
            m5 = m1_idx.resample("5min").agg({
                "open": "first", "high": "max", "low": "min", "close": "last",
            }).dropna()
            if len(m5) < period + 2:
                return 0.0
            atr = compute_atr(m5.iloc[:-1], period)
            val = float(atr.iloc[-1])
            return 0.0 if val != val else val
        except Exception:
            return 0.0

    @staticmethod
    def _compute_adx(highs, lows, closes, period=14):
        n = len(closes)
        if n < period + 1:
            return 0.0
        h, l, c = np.asarray(highs, dtype=float), np.asarray(lows, dtype=float), np.asarray(closes, dtype=float)
        tr = np.maximum(h[1:] - l[1:],
              np.maximum(np.abs(h[1:] - c[:-1]), np.abs(l[1:] - c[:-1])))
        up = h[1:] - h[:-1]
        dn = l[:-1] - l[1:]
        plus_dm = np.where((up > dn) & (up > 0), up, 0.0)
        minus_dm = np.where((dn > up) & (dn > 0), dn, 0.0)
        alpha = 1.0 / period
        atr_s = tr[0]
        pdm_s = plus_dm[0]
        mdm_s = minus_dm[0]
        dx_vals = []
        for i in range(1, len(tr)):
            atr_s = atr_s * (1 - alpha) + tr[i] * alpha
            pdm_s = pdm_s * (1 - alpha) + plus_dm[i] * alpha
            mdm_s = mdm_s * (1 - alpha) + minus_dm[i] * alpha
            if atr_s <= 0:
                dx_vals.append(0.0)
                continue
            pdi = (pdm_s / atr_s) * 100
            mdi = (mdm_s / atr_s) * 100
            s = pdi + mdi
            dx_vals.append(abs(pdi - mdi) / s * 100 if s > 0 else 0.0)
        if len(dx_vals) < period:
            return dx_vals[-1] if dx_vals else 0.0
        adx = sum(dx_vals[:period]) / period
        for dx in dx_vals[period:]:
            adx = adx * (1 - alpha) + dx * alpha
        return round(adx, 2)

    def _feed_m5_volatility(self, m1_data):
        if self.news_state is None or m1_data is None or len(m1_data) < 5:
            return
        try:
            if "time" not in m1_data.columns:
                return
            m1_idx = m1_data.set_index("time") if m1_data.index.name != "time" else m1_data
            m5 = m1_idx.resample("5min").agg({"high": "max", "low": "min", "close": "last"}).dropna()
            for _, row in m5.iterrows():
                self.news_state.feed_m5_bar(
                    float(row["high"]), float(row["low"]), float(row["close"])
                )
        except Exception as e:
            self.logger.debug(f"[NEWS] M5 feed failed: {e}")


    def _is_clid_follow(self, sym: str) -> bool:
        return bool(
            _HAS_CLID_FOLLOW_TRAIL
            and getattr(cfg, "CLID_ENABLED", False)
            and getattr(cfg, "CLID_FOLLOW_TRAIL_ENABLED", {}).get(sym, False)
        )

    def _clid_observe(self, sym: str, data) -> None:
        if not (getattr(cfg, "CLID_ENABLED", False) and _HAS_CLID):
            return
        try:
            interp = self._clid_interpreters.get(sym)
            if interp is None:
                interp = CandleLanguageInterpreter()
                self._clid_interpreters[sym] = interp
            interp.set_history(data, timeframe_minutes=1)
            now = datetime.utcnow()
            base_min = int(getattr(cfg, "CLID_BASE_MINUTES", 5))
            current_bar = (
                now.replace(second=0, microsecond=0)
                - timedelta(minutes=now.minute % base_min + base_min)
            ).strftime("%Y-%m-%d %H:%M")
            last = self._clid_readings.get(sym, {}).get("last_bar")
            if last == current_bar:
                return
            reading = interp.interpret(
                sym,
                as_of=now,
                base_minutes=base_min,
                context_minutes=int(getattr(cfg, "CLID_CONTEXT_MINUTES", 60)),
            )
            if reading is None:
                return
            self._clid_readings[sym] = reading.to_dict()
            if getattr(cfg, "CLID_LOG_ENABLED", False):
                key = (
                    f"{reading.last_bar}|{reading.primary_hypothesis.get('id')}"
                    f"|{reading.confidence}"
                )
                if self._clid_last_log.get(sym) != key:
                    self._clid_last_log[sym] = key
                    self.logger.info(reading.to_log_line())
        except Exception as e:
            if time.time() - self._last_clid_warn_ts > 600:
                self._last_clid_warn_ts = time.time()
                self.logger.warning(f"[{sym}] CLID interpreter failed: {e}")

    def _clid_factor(self, rd: Dict, name: str, d: int) -> float:
        if not rd:
            return 0.0
        return float(rd.get("factors", {}).get(name, {}).get("value", 0.0)) * d

    def _clid_symbol_rules(self, sym: str) -> Dict:
        rules = getattr(cfg, "CLID_OVERSEER_SYMBOL_RULES", {})
        out = rules.get(str(sym).upper())
        if out is None:
            profile = str(getattr(cfg, "CLID_OVERSEER_DEFAULT_PROFILE", "") or "").strip().lower()
            if profile == "v5":
                return {"veto": ["v5"], "hold": True, "strong_agree": False}
            return {"veto": [], "hold": False, "strong_agree": False}
        return {
            "veto": list(out.get("veto", [])),
            "hold": bool(out.get("hold", False)),
            "strong_agree": bool(out.get("strong_agree", False)),
        }


    def _clid_overseer(self, sym: str, direction, mode: str = "entry") -> Dict:
        enabled = (
            getattr(cfg, "CLID_OVERSEER_ENABLED", False)
            and getattr(cfg, "CLID_ENABLED", False)
            and _HAS_CLID
        )
        if not enabled:
            return {"approved": True, "verdict": "BYPASS", "reason": "overseer_disabled", "reading": None}
        rd = self._clid_readings.get(sym)
        fail_open = bool(getattr(cfg, "CLID_OVERSEER_FAIL_OPEN", False))
        if not rd:
            return {
                "approved": fail_open,
                "verdict": "FAIL_OPEN" if fail_open else "NO_READING",
                "reason": "no_clid_reading",
                "reading": None,
            }
        base_min = int(getattr(cfg, "CLID_BASE_MINUTES", 5))
        try:
            bar_ts = datetime.strptime(rd.get("last_bar", ""), "%Y-%m-%d %H:%M")
            now = datetime.utcnow()
            completed = now.replace(second=0, microsecond=0) - timedelta(
                minutes=now.minute % base_min + base_min
            )
            age_bars = (completed - bar_ts).total_seconds() / (base_min * 60)
            if age_bars > 2:
                return {
                    "approved": fail_open,
                    "verdict": "STALE_FAIL_OPEN" if fail_open else "STALE",
                    "reason": f"clid_reading_{int(age_bars)}_bars_old",
                    "reading": rd,
                    "bar": rd.get("last_bar"),
                }
        except Exception:
            return {
                "approved": fail_open,
                "verdict": "BAD_BAR_FAIL_OPEN" if fail_open else "BAD_BAR",
                "reason": "invalid_clid_bar",
                "reading": rd,
            }
        d = 1 if str(direction).upper() in ("BUY", "LONG", "1", "+1") else -1
        disp = self._clid_factor(rd, "DISPLACEMENT", d)
        conv = self._clid_factor(rd, "CONVICTION", d)
        rej = self._clid_factor(rd, "REJECTION_ASYMMETRY", d)
        struct = self._clid_factor(rd, "STRUCTURAL_LOCATION", d)
        ctx = self._clid_factor(rd, "CONTEXT_ALIGNMENT", d)
        hyp = rd.get("primary_hypothesis", {}).get("id", "NONE")
        aligned = (
            {"BULLISH_CONTROL_STRENGTHENING", "DOWNWARD_CONTROL_WEAKENING"}
            if d == 1
            else {"BEARISH_CONTROL_STRENGTHENING", "UPWARD_CONTROL_WEAKENING"}
        )
        opposed = (
            {"BEARISH_CONTROL_STRENGTHENING", "TRANSITION_TO_BEARISH_CONTROL", "UPWARD_CONTROL_WEAKENING"}
            if d == 1
            else {"BULLISH_CONTROL_STRENGTHENING", "TRANSITION_TO_BULLISH_CONTROL", "DOWNWARD_CONTROL_WEAKENING"}
        )
        factors = {
            "disp": round(disp, 3), "conv": round(conv, 3), "rej": round(rej, 3),
            "struct": round(struct, 3), "ctx": round(ctx, 3),
        }
        base = {
            "reading": rd,
            "factors": factors,
            "hypothesis": hyp,
            "revision": rd.get("revision"),
            "confidence": rd.get("confidence"),
            "decision": rd.get("decision_implication", {}).get("state"),
            "bar": rd.get("last_bar"),
        }
        rules = self._clid_symbol_rules(sym)
        vetoes = set(rules.get("veto", []))
        strong_agree_on = (
            bool(getattr(cfg, "CLID_OVERSEER_STRONG_AGREE_ENABLED", False))
            and bool(rules.get("strong_agree", False))
        )
        if mode == "entry":
            checks = []
            foll = self._clid_factor(rd, "FOLLOW_THROUGH", d)
            seq = self._clid_factor(rd, "SEQUENCE_PHASE", d)
            vol = self._clid_factor(rd, "VOLATILITY_AMPLIFIER", d)
            signed_all = [disp, conv, rej, foll, struct, ctx, seq, vol]
            net = sum(signed_all) / len(signed_all)
            oppose_n = sum(1 for v in signed_all if v < -0.05)
            align_n = sum(1 for v in signed_all if v > 0.05)
            factors.update({
                "foll": round(foll, 3), "seq": round(seq, 3), "vol": round(vol, 3),
                "net": round(net, 3), "opp_n": oppose_n, "ali_n": align_n,
            })
            if strong_agree_on:
                if hyp not in aligned:
                    checks.append("strong_agree_hyp_not_aligned")
                if net <= 0:
                    checks.append("strong_agree_net_not_positive")
                if conv <= 0:
                    checks.append("strong_agree_conv_not_positive")
            v5_impulse = (
                disp > getattr(cfg, "CLID_OVERSEER_DISP_MIN", 0.40)
                and getattr(cfg, "CLID_OVERSEER_CONV_NEG_MAX", -0.25) < conv < 0
                and rej > getattr(cfg, "CLID_OVERSEER_REJ_ABSORB_MIN", -0.30)
            )
            v5_struct = struct < getattr(cfg, "CLID_OVERSEER_STRUCT_MIN", -0.45) and conv < 0
            v5_ctx = ctx < getattr(cfg, "CLID_OVERSEER_CTX_MIN", -0.50) and conv < -0.05
            v5_conf = rd.get("confidence") == "high" and hyp in opposed
            v5_rev = rd.get("revision") == "REVERSED" and hyp in opposed
            if "v5" in vetoes:
                if v5_impulse:
                    checks.append("impulse_trap")
                if v5_struct:
                    checks.append("structural_opposition")
                if v5_ctx:
                    checks.append("context_conflict")
                if v5_conf:
                    checks.append("high_conf_opposition")
                if v5_rev:
                    checks.append("reversal_warning")
            else:
                if "impulse_trap" in vetoes and v5_impulse:
                    checks.append("impulse_trap")
                if "structural_opposition" in vetoes and v5_struct:
                    checks.append("structural_opposition")
                if "context_conflict" in vetoes and v5_ctx:
                    checks.append("context_conflict")
                if "high_conf_opposition" in vetoes and v5_conf:
                    checks.append("high_conf_opposition")
                if "reversal_warning" in vetoes and v5_rev:
                    checks.append("reversal_warning")
            # Dynamic whole-reading intelligence: evaluates the full CLID reading
            # case-by-case (no single fixed characteristic). It vetoes only when
            # multiple independent parts of the reading agree there is danger.
            if "dynamic" in vetoes:
                conf = rd.get("confidence")
                rev = rd.get("revision")
                dec = rd.get("decision_implication", {}).get("state")
                # Clear danger: CLID is explicitly opposed with strong conviction.
                if hyp in opposed and conf == "high":
                    checks.append("dynamic_opposed_high_conf")
                if hyp in opposed and rev == "REVERSED":
                    checks.append("dynamic_opposed_reversed")
                # Confirmed danger: opposed hypothesis + moderate+ confidence and
                # structure/conviction or broad factor agreement against trade.
                if hyp in opposed and conf == "moderate" and conv < -0.05 and struct < -0.25:
                    checks.append("dynamic_opposed_struct_conv")
                if hyp in opposed and conf == "moderate" and oppose_n >= 4 and net < -0.10:
                    checks.append("dynamic_opposed_net")
                # Context danger: not aligned, most factors against, conviction weak.
                if (hyp not in aligned) and net < -0.20 and oppose_n >= 5 and conv < -0.05:
                    checks.append("dynamic_context_against")
                # Decision-layer danger.
                if dec == "AVOID" and (oppose_n >= 3 or hyp in opposed):
                    checks.append("dynamic_avoid")
            factor_map = {
                "follow_through_lt_-0.25": ("FOLLOW_THROUGH", -0.25, "follow_through_weak"),
                "follow_through_lt_-0.15": ("FOLLOW_THROUGH", -0.15, "follow_through_weak"),
                "volatility_lt_-0.05": ("VOLATILITY_AMPLIFIER", -0.05, "volatility_weak"),
                "conviction_lt_-0.05": ("CONVICTION", -0.05, "conviction_weak"),
            }
            for key, (fname, th, label) in factor_map.items():
                if key in vetoes and self._clid_factor(rd, fname, d) < th:
                    checks.append(label)
            if "monitor_decision" in vetoes and rd.get("decision_implication", {}).get("state") == "MONITOR":
                checks.append("monitor_decision")
            out = (
                {**base, "approved": False, "verdict": "VETO", "reason": ",".join(sorted(set(checks)))}
                if checks
                else {**base, "approved": True, "verdict": "APPROVE", "reason": "strong_agree" if strong_agree_on else "aligned_or_neutral"}
            )
        elif mode == "early_close":
            if (
                conv < getattr(cfg, "CLID_OVERSEER_EARLY_CONV_MAX", -0.05)
                and rej < getattr(cfg, "CLID_OVERSEER_EARLY_REJ_MAX", 0.0)
            ) or (rd.get("confidence") == "high" and hyp in opposed and conv < 0):
                out = {**base, "approved": True, "verdict": "EARLY_CLOSE", "reason": "clid_control_lost"}
            else:
                out = {**base, "approved": False, "verdict": "HOLD", "reason": "no_control_loss"}
        else:
            hold_ok = bool(self._clid_symbol_rules(sym).get("hold", False))
            if (
                hold_ok
                and conv > getattr(cfg, "CLID_OVERSEER_HOLD_CONV_MIN", 0.05)
                and rej < getattr(cfg, "CLID_OVERSEER_HOLD_REJ_MAX", 0.0)
                and disp > getattr(cfg, "CLID_OVERSEER_HOLD_DISP_MIN", 0.40)
                and hyp in aligned
                and rd.get("revision") != "REVERSED"
            ):
                out = {**base, "approved": False, "verdict": "HOLD", "reason": "clid_supports_continuation"}
            else:
                out = {**base, "approved": True, "verdict": "APPROVE", "reason": "exit_approved"}
        self._clid_overseer_decisions[sym] = {
            "verdict": out["verdict"],
            "reason": out["reason"],
            "bar": out["bar"],
            "direction": d,
            "mode": mode,
            "factors": factors,
            "hypothesis": hyp,
        }
        if getattr(cfg, "CLID_LOG_ENABLED", False):
            key = f"{out['bar']}|{mode}|{out['verdict']}|{d}"
            if self._clid_last_log.get(sym + ":ov") != key:
                self._clid_last_log[sym + ":ov"] = key
                self.logger.info(
                    f"[CLID OVERSEER {sym}] {mode.upper()} {out['verdict']} ({out['reason']}) "
                    f"dir={d:+d} hyp={hyp} rev={out['revision']} conf={out['confidence']} "
                    f"disp={disp:+.2f} conv={conv:+.2f} rej={rej:+.2f} ctx={ctx:+.2f} struct={struct:+.2f} net={factors.get('net', 0.0):+.2f}"
                )
        return out

    def _clid_early_entry(self, sym: str, current_price: float, eng) -> Optional[Dict]:
        enabled = (
            getattr(cfg, "CLID_OVERSEER_ENABLED", False)
            and getattr(cfg, "CLID_OVERSEER_EARLY_ENTRY_ENABLED", False)
            and getattr(cfg, "CLID_ENABLED", False)
            and _HAS_CLID
        )
        if not enabled:
            return None
        rd = self._clid_readings.get(sym)
        if not rd or rd.get("data_quality", {}).get("status", "OK") != "OK":
            return None
        if rd.get("confidence") not in ("moderate", "high") or rd.get("ambiguity") == "high":
            return None
        last_bar = rd.get("last_bar", "")
        if last_bar == self._symbol_clid_early_last_bar.get(sym):
            return None
        hyp = rd.get("primary_hypothesis", {}).get("id", "NONE")
        cmin = float(getattr(cfg, "CLID_OVERSEER_EARLY_ENTRY_CONV_MIN", 0.15))
        dmin = float(getattr(cfg, "CLID_OVERSEER_EARLY_ENTRY_DISP_MIN", 0.45))
        rmax = float(getattr(cfg, "CLID_OVERSEER_EARLY_ENTRY_REJ_MAX", -0.20))
        best = None
        for d in (1, -1):
            aligned = (
                {"BULLISH_CONTROL_STRENGTHENING", "DOWNWARD_CONTROL_WEAKENING"}
                if d == 1
                else {"BEARISH_CONTROL_STRENGTHENING", "UPWARD_CONTROL_WEAKENING"}
            )
            if hyp not in aligned:
                continue
            conv = self._clid_factor(rd, "CONVICTION", d)
            disp = self._clid_factor(rd, "DISPLACEMENT", d)
            rej = self._clid_factor(rd, "REJECTION_ASYMMETRY", d)
            if conv <= cmin or disp <= dmin or rej >= rmax:
                continue
            strength = conv + disp - rej
            if best is None or strength > best[0]:
                best = (strength, d, conv, disp, rej)
        if best is None:
            return None
        prev = self._symbol_clid_early_last_bar.get(sym)
        cooldown = int(getattr(cfg, "CLID_OVERSEER_EARLY_ENTRY_COOLDOWN_BARS", 6))
        try:
            if prev and last_bar:
                pb = datetime.strptime(prev, "%Y-%m-%d %H:%M")
                cb = datetime.strptime(last_bar, "%Y-%m-%d %H:%M")
                if (cb - pb).total_seconds() / 300 < cooldown:
                    return None
        except Exception:
            pass
        _, d, conv, disp, rej = best
        direction = "BUY" if d == 1 else "SELL"
        ov = self._clid_overseer(sym, direction, "entry")
        if not ov["approved"]:
            return None
        self._symbol_clid_early_last_bar[sym] = last_bar
        self.logger.info(
            f"[CLID OVERSEER {sym}] EARLY_ENTRY {direction} hyp={hyp} bar={last_bar} "
            f"disp={disp:+.2f} conv={conv:+.2f} rej={rej:+.2f}"
        )
        return {
            "direction": direction,
            "score": round(min(1.0, 0.5 + 0.25 * (conv + disp)), 3),
            "price": current_price,
            "candle_open": current_price,
            "sl": None,
            "tp1": None,
            "signal_type": "clid_early",
            "atr": eng.atr if eng.atr > 0 else (current_price * 0.001),
            "high_volatility": False,
            "bar_time": time.time(),
            "gate_ok": True,
            "regime": "pessimistic",
        }

    def _pull_refresh(self, sym: str, pull_eng) -> Optional[pd.DataFrame]:
        """Fetch fresh M1 bars for the pull engine (long history on a refresh
        timer, short tail every tick). Returns the recent frame or None."""
        now = time.time()
        settle = float(getattr(cfg, "SHARED_BAR_SETTLE_SEC", 10.0))
        now_dt = datetime.utcnow()
        bar_end = now_dt.replace(
            minute=(now_dt.minute // 5) * 5, second=0, microsecond=0
        )
        if settle > 0 and now_dt < bar_end + timedelta(seconds=settle):
            return None
        refresh = getattr(cfg, "PULL_REFRESH_SEC", 15)
        # Force refresh near H1 boundary (last 2 min before the hour) so the
        # engine doesn't trade on stale h1dir/ATR when the candle can flip.
        utc_min = datetime.utcnow().minute
        near_h1 = utc_min >= 58 or utc_min <= 1
        force = near_h1 and (now - self._symbol_pull_cache_ts.get(sym, 0.0)) >= 5
        try:
            if force or (now - self._symbol_pull_cache_ts.get(sym, 0.0)) >= refresh:
                hist = int(getattr(cfg, "PULL_M1_HISTORY_BARS", 8000))
                window_min = hist + 600
                to_dt = datetime.utcnow()
                from_dt = to_dt - timedelta(seconds=window_min * 60)
                fetched = self.client.get_rates_range(sym, 1, from_dt, to_dt)
                self._symbol_pull_cache_ts[sym] = now
                if fetched is not None and len(fetched) > 0:
                    pull_eng.set_history(fetched)
                    self._clid_observe(sym, fetched)
        except Exception as e:
            self.logger.warning(f"[{sym}] Pull M1 history refresh failed: {e}")
        try:
            recent = self.client.get_rates(sym, 1, 30)
            if recent is not None and len(recent) > 0:
                if settle > 0:
                    max_t = pd.to_datetime(recent["time"]).max()
                    if (
                        pd.isna(max_t)
                        or max_t < bar_end - timedelta(minutes=1)
                        or max_t > bar_end
                    ):
                        return None
                self._clid_observe(sym, recent)
                return recent
        except Exception as e:
            if time.time() - self._last_pull_warn_ts > 600:
                self._last_pull_warn_ts = time.time()
                self.logger.warning(f"[{sym}] Pull M1 fetch failed: {e}")
        return None

    def _sync_pull_trail_stop(self, sym: str, pos: Dict) -> None:
        """Arm and ratchet the broker stop at the engine's live profit floor."""
        enabled = getattr(cfg, "PULL_TRAIL_STOP_ENABLED", {})
        per_sym = enabled.get(sym, False) if isinstance(enabled, dict) else bool(enabled)
        if not per_sym:
            per_sym = bool(getattr(cfg, "PULL_TRAIL_STOP_DEFAULT", False))
        if not per_sym:
            return
        eng = self._symbol_pull_engine.get(sym)
        if eng is None or not eng.in_position:
            return
        is_long = str(pos.get("type", "BUY")).upper() == "BUY"
        direction = 1 if is_long else -1
        entry = float(pos.get("price_open", getattr(eng, "_entry", 0)) or getattr(eng, "_entry", 0) or 0)
        cost = float(getattr(eng, "round_trip_price", 0) or 0)
        current_px = float(pos.get("price_current", pos.get("price_open", 0)) or 0)
        if current_px > 0:
            if (current_px - entry) * direction <= cost:
                return
            eng.observe_live_price(current_px)
        level = eng.trail_stop_level()
        if level <= 0:
            self._symbol_pull_profit_stop.pop(sym, None)
            return
        pending = eng.pending_action()
        if pending is not None and pending.get("type") == "exit":
            return
        self._symbol_pull_disaster_stop.pop(sym, None)
        breakeven = entry + cost if is_long else entry - cost
        guard = getattr(cfg, "PULL_SLIP_GUARD_ATR", 0.75)
        atr = eng.atr
        if atr > 0 and guard > 0 and current_px > 0:
            if is_long:
                max_level = current_px - guard * atr
                if level > max_level:
                    if max_level < breakeven - 1e-9:
                        self._symbol_pull_profit_stop[sym] = level
                        return
                    level = float(max_level)
            else:
                min_level = current_px + guard * atr
                if level < min_level:
                    if min_level > breakeven + 1e-9:
                        self._symbol_pull_profit_stop[sym] = level
                        return
                    level = float(min_level)
        if (level - breakeven) * (1 if is_long else -1) < 0:
            return
        last = self._symbol_pull_last_stop.get(sym, 0.0)
        better = (level > last + 1e-9) if is_long else (last == 0.0 or level < last - 1e-9)
        if not better:
            if self._symbol_pull_profit_stop.get(sym, 0.0) > 0:
                return
            self._symbol_pull_profit_stop[sym] = level
            return
        ticket = pos.get("ticket")
        if not ticket:
            return
        curb = pos.get("sl", 0) or 0
        if curb and ((is_long and curb >= level - 1e-9) or (not is_long and curb <= level + 1e-9)):
            self._symbol_pull_last_stop[sym] = level
            self._symbol_pull_profit_stop[sym] = level
            return
        try:
            ok = self.client.modify_position(ticket, stop_loss=level)
        except Exception as e:
            self.logger.warning(f"[{sym}] pull profit stop modify failed: {e}")
            self._symbol_pull_profit_stop[sym] = level
            return
        if ok:
            applied = self._verify_pull_stop(sym, ticket, level)
            self._symbol_pull_last_stop[sym] = level
            self._symbol_pull_profit_stop[sym] = level
            if applied:
                self.logger.signal(
                    f"[{sym}] Pull profit stop ratcheted & VERIFIED -> {level:.2f} "
                    f"(hold={getattr(eng, '_hold', '?')} atr={atr:.4f})"
                )
            else:
                self.logger.warning(
                    f"[{sym}] Pull profit stop VERIFY FAILED — broker returned OK but "
                    f"position does NOT carry SL ~{level:.2f} (demo may ignore stopLevel). "
                    f"Bot-managed price-touch close remains active."
                )
        else:
            self.logger.warning(f"[{sym}] Pull profit stop modify rejected ({level:.2f}) — bot-managed close active")
            self._symbol_pull_profit_stop[sym] = level

    def _profit_floor_exit(self, sym: str, pos: Dict, eng) -> Optional[Dict]:

        current_px = float(pos.get("price_current", pos.get("price_open", 0)) or 0)
        if current_px <= 0:
            return None
        is_long = str(pos.get("type", "BUY")).upper() == "BUY"
        direction = 1 if is_long else -1
        entry = float(pos.get("price_open", getattr(eng, "_entry", 0)) or getattr(eng, "_entry", 0) or 0)
        cost = float(getattr(eng, "round_trip_price", 0) or 0)
        if (current_px - entry) * direction <= cost:
            return None
        eng.observe_live_price(current_px)
        level = eng.trail_stop_level()
        if level <= 0:
            return None
        breakeven = entry + cost if is_long else entry - cost
        if (level - breakeven) * (1 if is_long else -1) < 0:
            return None
        hit = current_px <= level + 1e-9 if is_long else current_px >= level - 1e-9
        if not hit:
            return None
        self.logger.warning(
            f"[{sym}] Profit floor hit at {level:.2f} (px={current_px:.2f}) — closing on price touch"
        )
        eng.arm_exit("trail", level)
        return eng.pending_action()

    def _verify_pull_stop(self, sym: str, ticket, level: float) -> bool:
        """Read back the position after a ratchet and confirm the broker set the
        stopLevel we asked for (within tolerance). Returns True if verified."""
        if not ticket:
            return False
        try:
            positions = self.client.get_positions(symbol=sym) or []
        except Exception as e:
            self.logger.warning(f"[{sym}] pull trail stop verify read-back failed: {e}")
            return False
        for p in positions:
            if str(p.get("ticket", "")) != str(ticket):
                continue
            sl = p.get("sl", 0) or 0
            if sl and abs(sl - level) <= max(1e-6, abs(level) * 1e-4):
                return True
            # broker may have rounded/offset slightly; accept a small band
            if sl and abs(sl - level) <= max(1e-6, abs(level) * 2e-3):
                return True
            break
        return False

    def _disaster_stop_enabled(self, sym: str) -> bool:
        enabled = getattr(cfg, "PULL_DISASTER_SL_ENABLED", {})
        if isinstance(enabled, dict):
            return bool(enabled.get(sym, False))
        return bool(enabled)

    def _set_disaster_stop(self, sym: str, ticket, level: float, tag: str) -> None:
        """Push a disaster-stop level to the broker and verify it took."""
        try:
            ok = self.client.modify_position(ticket, stop_loss=level)
        except Exception as e:
            self.logger.warning(f"[{sym}] disaster stop {tag} failed: {e}")
            return
        if not ok:
            self.logger.warning(
                f"[{sym}] disaster stop {tag} rejected ({level:.2f}) — trading unprotected"
            )
            return
        applied = self._verify_pull_stop(sym, ticket, level)
        self._symbol_pull_disaster_stop[sym] = level
        if applied:
            self.logger.signal(
                f"[{sym}] Disaster stop {tag} & VERIFIED -> {level:.2f}"
            )
        else:
            self.logger.warning(
                f"[{sym}] Disaster stop {tag} VERIFY FAILED — broker returned OK but no "
                f"SL ~{level:.2f} (demo may ignore stopLevel). Trading unprotected."
            )

    def _arm_clid_follow_initial_stop(self, sym: str, ticket, direction: str,
                                      price: float, atr: float) -> None:
        if not ticket or not self._is_clid_follow(sym):
            return
        eng = self._symbol_pull_engine.get(sym)
        sl_r = float(getattr(eng, "sl_r", 0.8)) if eng is not None else 0.8
        if atr <= 0 or price <= 0:
            return
        is_long = str(direction).upper() == "BUY"
        level = price - sl_r * atr if is_long else price + sl_r * atr
        if level <= 0:
            return
        try:
            ok = self.client.modify_position(ticket, stop_loss=level)
        except Exception as e:
            self.logger.warning(f"[{sym}] CLID follow initial stop failed: {e}")
            return
        if not ok:
            self.logger.warning(
                f"[{sym}] CLID follow initial stop rejected ({level:.2f})"
            )
            return
        applied = self._verify_pull_stop(sym, ticket, level)
        self._symbol_pull_last_stop[sym] = level
        if applied:
            self.logger.signal(
                f"[{sym}] CLID follow initial SL {sl_r}R & VERIFIED -> {level:.2f}"
            )
        else:
            self.logger.warning(
                f"[{sym}] CLID follow initial SL VERIFY FAILED — broker returned OK but no "
                f"SL ~{level:.2f} (demo may ignore stopLevel). Bot-managed trail remains active."
            )

    def _arm_pull_disaster_stop(self, sym: str, ticket, direction: str,
                                price: float, atr: float) -> None:
        """Arm the wide flash-crash guard right after a pull entry fills."""
        if not ticket or not self._disaster_stop_enabled(sym):
            return
        mult = float(getattr(cfg, "PULL_DISASTER_SL_MULT", 5.0))
        if atr <= 0 or price <= 0 or mult <= 0:
            return
        is_long = str(direction).upper() == "BUY"
        level = price - mult * atr if is_long else price + mult * atr
        if level <= 0:
            return
        self._symbol_pull_disaster_bar.pop(sym, None)
        self._set_disaster_stop(sym, ticket, level, "armed")

    def _sync_pull_disaster_stop(self, sym: str, pos: Dict) -> None:
        """Keep the wide broker disaster stop out of the way while managing.

        The stop is a flash-crash guard only. It is re-anchored back to
        DISASTER_SL_MULT x ATR only when price drifts within REARM_ATR x ATR of
        it AND the last completed M5 bar was normal (not a spike). On a spike
        bar it is left untouched so the spike is actually capped.
        """
        if not self._disaster_stop_enabled(sym):
            return
        if self._symbol_pull_profit_stop.get(sym, 0.0) > 0:
            return
        eng = self._symbol_pull_engine.get(sym)
        if eng is None or not eng.in_position:
            return
        pending = eng.pending_action()
        if pending is not None and pending.get("type") == "exit":
            return
        atr = eng.atr
        mult = float(getattr(cfg, "PULL_DISASTER_SL_MULT", 5.0))
        if atr <= 0 or mult <= 0:
            return
        ticket = pos.get("ticket")
        if not ticket:
            return
        is_long = str(pos.get("type", "BUY")).upper() == "BUY"
        price = float(pos.get("price_current", pos.get("price_open", 0)) or 0)
        if price <= 0:
            return
        desired = eng.disaster_stop_level(price, mult)
        if desired <= 0:
            return
        tracked = self._symbol_pull_disaster_stop.get(sym) or 0.0
        pos_sl = float(pos.get("sl", 0) or 0)
        bar_ts = getattr(eng, "_last_m5_ts", None)
        fresh_bar = self._symbol_pull_disaster_bar.get(sym) != bar_ts

        if not tracked and not pos_sl:
            # No guard at all (new/recovered/manual) — arm it, once per bar.
            if not fresh_bar:
                return
            self._symbol_pull_disaster_bar[sym] = bar_ts
            self._set_disaster_stop(sym, ticket, desired, "armed")
            return

        if not tracked:
            # An existing stop (e.g. the old tight trail) is still on the trade.
            # Adopt the disaster policy: push it out to the far guard on a normal
            # bar (never during a spike), otherwise keep the wider of the two.
            if not fresh_bar:
                return
            self._symbol_pull_disaster_bar[sym] = bar_ts
            if not eng.last_bar_normal():
                return
            tighter = ((is_long and desired < pos_sl - 1e-9)
                       or (not is_long and desired > pos_sl + 1e-9))
            if tighter:
                self._set_disaster_stop(sym, ticket, desired, "migrated")
            else:
                self._symbol_pull_disaster_stop[sym] = pos_sl
            return

        # Guard already tracked: re-arm once per completed bar, only on a normal
        # bar, and only when price has drifted close to it.
        if not fresh_bar:
            return
        self._symbol_pull_disaster_bar[sym] = bar_ts
        if not eng.last_bar_normal():
            return
        dist = (price - tracked) if is_long else (tracked - price)
        rearm = float(getattr(cfg, "PULL_DISASTER_SL_REARM_ATR", 1.0)) * atr
        if dist > rearm:
            return
        # Only ever move the stop FURTHER away; never tighten it.
        if is_long and desired >= tracked - 1e-9:
            return
        if not is_long and desired <= tracked + 1e-9:
            return
        self._set_disaster_stop(sym, ticket, desired, "re-armed")

    def _disaster_guard_breached(self, sym: str, tracked: float, last_pos: Dict,
                                 eng=None) -> bool:
        """True when the broker closed the position at/through the disaster stop.

        Requires BOTH a verified-empty broker snapshot (not a failed poll) and a
        fresh quote at/beyond the tracked guard level, so a stale/empty snapshot
        can never be mistaken for a stop-out and flip the bot on noise.
        """
        if tracked <= 0:
            return False
        try:
            live = self.client.get_positions(symbol=sym, magic=None, force_refresh=True)
        except Exception as e:
            self.logger.warning(f"[{sym}] disaster check: broker snapshot failed: {e}")
            return False
        if live is None:
            return False
        tracked_tid = str((last_pos or {}).get("ticket") or "")
        if tracked_tid:
            if any(str(p.get("ticket")) == tracked_tid for p in live):
                return False
        elif len(live) > 0:
            return False
        info = self.client.get_symbol_info(sym)
        if info is None:
            return False
        side = str((last_pos or {}).get("type", "")).upper()
        if side == "BUY":
            is_long = True
        elif side == "SELL":
            is_long = False
        elif eng is not None and getattr(eng, "_pos", 0):
            is_long = eng._pos > 0
        else:
            return False
        ref = float(info.get("bid" if is_long else "ask", 0) or 0)
        if ref <= 0:
            ref = float((last_pos or {}).get("price_current", 0) or 0)
        if ref <= 0:
            return False
        return ref <= tracked if is_long else ref >= tracked

    async def _handle_disaster_exit(self, sym: str, eng, last_pos: Dict,
                                    tracked: float) -> None:
        """The broker's disaster stop closed the trade.

        A sudden move the running signal did not anticipate produced this fill,
        so re-evaluate the signal IMMEDIATELY (no waiting for the next M5 bar):
        if it has changed (H1 flip or a sudden live reversal), arm the opposite
        entry at once. Normal risk/market/duplicate guards still apply when the
        next tick actually opens it.
        """
        account = self.client.get_account_info()
        balance = account.get("balance", 0) if account else 0
        direction = str((last_pos or {}).get("type", "")).upper()
        if direction not in ("BUY", "SELL"):
            direction = "BUY" if getattr(eng, "_pos", 1) > 0 else "SELL"
        closed_dir = 1 if direction == "BUY" else -1
        exit_px = float(tracked or (last_pos or {}).get("sl", 0) or 0)
        exit_data = dict(last_pos or {})
        exit_data["price_current"] = exit_px
        exit_data["price_close"] = exit_px
        self.position_manager.note_closed(
            exit_data, exit_reason="disaster_stop", score=0, balance=balance)

        # A broker-side close never produced an engine exit action — force the
        # engine flat so it does not keep a phantom position forever.
        eng.force_flat(exit_price=exit_px)

        self._symbol_pull_last_stop[sym] = 0.0
        self._symbol_pull_profit_stop[sym] = 0.0
        self._symbol_pull_disaster_stop[sym] = 0.0
        self._symbol_pull_disaster_bar.pop(sym, None)
        self._symbol_pull_last_pos[sym] = {}
        self._symbol_pull_entry[sym] = False
        self._symbol_pos_missing_since[sym] = None
        self._symbol_event_start_ts[sym] = None
        self._symbol_engine_failures[sym] = 0

        info = self.client.get_symbol_info(sym) or {}
        px = float(info.get("ask" if closed_dir < 0 else "bid", 0) or 0)

        new_dir = 0
        if getattr(cfg, "PULL_DISASTER_REEVAL_ENABLED", True):
            new_dir = eng.reevaluate_signal(closed_dir, px)
        new_side = ""
        if new_dir != 0:
            new_side = "BUY" if new_dir > 0 else "SELL"
            if eng.force_entry(new_side, px, reason="disaster_reeval"):
                self.logger.signal(
                    f"[{sym}] DISASTER STOP {direction} @ {exit_px:.2f} — signal "
                    f"CHANGED: immediate re-eval -> {new_side} (no waiting)"
                )
            else:
                self.logger.signal(
                    f"[{sym}] DISASTER STOP {direction} @ {exit_px:.2f} — signal "
                    f"changed to {new_side} but entry blocked (guard/risk)"
                )
        else:
            self.logger.signal(
                f"[{sym}] DISASTER STOP {direction} @ {exit_px:.2f} — signal "
                f"unchanged, standing down (normal scan resumes)"
            )

        # Stay IDLE so the next tick consumes the armed pending entry (if any)
        # and otherwise resumes the normal scan.
        self._symbol_states[sym] = self.STATES["IDLE"]
        await self._notify(
            "trade_close",
            f"Trade Closed — {sym}",
            f"{direction} {sym} closed (disaster_stop) @ {exit_px:.2f}"
            + (f" | re-eval -> {new_side}" if new_side else " | signal unchanged"),
            {"symbol": sym, "direction": direction,
             "exit_reason": "disaster_stop", "reeval_direction": new_dir},
        )

    def _actual_fill_price(self, sym: str, pos: Dict, held_minutes: float) -> float:
        """Best-effort actual fill price for bookkeeping after a close.

        Capital.com's DELETE returns no fill price, so we infer one from the
        position's levels: its existing stopLevel (broker-stop close) if it had
        one, else the pre-close market price as a floor against stale data.
        Returns 0.0 if nothing usable (caller then keeps the engine's estimate)."""
        if not pos:
            return 0.0
        current = float(pos.get("price_current", pos.get("current_price", 0)) or 0)
        sl = float(pos.get("sl", 0) or 0)
        entry = float(pos.get("price_open", 0) or 0)
        is_long = str(pos.get("type", "BUY")).upper() == "BUY"
        if sl and entry and ((sl - entry) * (1 if is_long else -1)) < 0:
            return sl
        return current

    def _close_pull_position(self, sym: str, pos: Dict) -> List[Dict]:
        """Close a pull position immediately on the engine's exit trigger tick.

        Uses the incumbent position's ticket directly instead of re-querying the
        broker, so the market close fires with minimal latency from the moment
        `feed()` returns an exit action — filling as close to the trigger bar's
        close as possible rather than after a slow `get_positions()` + DELETE.

        Returns a list of closed position snapshots for bookkeeping, or an empty
        list if nothing was closed (caller retries next tick). Falls back to
        `close_all_bot_positions()` only if the direct ticket close fails (e.g.
        the position was already closed externally or has no ticket), preserving
        the previous robust multi-position close behaviour.
        """
        ticket = pos.get("ticket")
        if ticket:
            try:
                if hasattr(self.trade_executor, "close_position_detailed"):
                    d = self.trade_executor.close_position_detailed(ticket)
                else:
                    d = {"ticket": ticket, "exit_confirmed": True} if self.trade_executor.close_position(ticket) else None
                if d is not None:
                    merged = dict(pos)
                    merged.update({k: v for k, v in d.items() if v is not None})
                    if d.get("profit") is not None:
                        merged["realized_profit"] = d["profit"]
                        merged["profit"] = d["profit"]
                    if not merged.get("price_exit"):
                        merged["price_exit"] = merged.get("price_close") or pos.get("price_current")
                    merged["price_close"] = merged.get("price_close") or merged["price_exit"]
                    return [merged]
            except Exception as e:
                self.logger.warning(f"[{sym}] direct pull close failed ({ticket}): {e}")
        return self.trade_executor.close_all_bot_positions(symbol=sym)

    def _pull_entry_signal(self, sym: str, current_price: float, symbol_info: Dict) -> Optional[Dict]:
        """Pull scalper entry: feed fresh M1 bars; return a signal dict when the
        engine fires a pullback-into-H1-trend entry trigger (order still needs
        confirmation)."""
        eng = self._symbol_pull_engine.get(sym)
        if eng is None:
            return None
        recent = self._pull_refresh(sym, eng)
        now = time.time()
        if recent is None:
            return None
        if self._is_clid_follow(sym):
            if not eng.warm_up(now):
                return None
            rd = self._clid_readings.get(sym) or {}
            try:
                action = eng.feed(recent, now_ts=now, clid_reading=rd)
            except Exception as e:
                self.logger.warning(f"[{sym}] CLID follow-trail eval failed: {e}")
                return None
            if action is None or action.get("type") != "enter":
                return None
            ft = float((rd.get("factors", {}).get("FOLLOW_THROUGH") or {}).get("value", 0.0))
            return {
                "direction": action["direction"],
                "score": round(min(1.0, abs(ft)), 3),
                "price": current_price,
                "candle_open": current_price,
                "sl": None,
                "tp1": None,
                "signal_type": "clid_follow",
                "atr": eng.atr if eng.atr > 0 else (current_price * 0.001),
                "high_volatility": False,
                "bar_time": now,
                "gate_ok": True,
            }
        if not eng.warm_up(now) and eng.pending_action() is None:
            return None
        try:
            action = eng.feed(recent, now_ts=now)
        except Exception as e:
            self.logger.warning(f"[{sym}] Pull eval failed: {e}")
            return None
        if action is None or action.get("type") != "enter":
            return self._clid_early_entry(sym, current_price, eng)
        ov = self._clid_overseer(sym, action["direction"], "entry")
        if not ov["approved"]:
            eng.cancel_entry()
            self.logger.signal(
                f"[{sym}] CLID OVERSEER VETO entry {action['direction']} "
                f"({ov['reason']}) bar={ov.get('bar')} hyp={ov.get('hypothesis')}"
            )
            return None
        atr = eng.atr if eng.atr > 0 else (current_price * 0.001)
        pull_quality = min(1.0, (eng.pull_r / max(eng.atr, 1e-6)) * 10) if eng.atr > 0 else 0.5
        return {
            "direction": action["direction"],
            "score": round(pull_quality, 3),
            "price": current_price,
            "candle_open": current_price,
            "sl": None,
            "tp1": None,
            "signal_type": "pull",
            "atr": atr,
            "high_volatility": False,
            "bar_time": now,
            "gate_ok": True,
        }

    async def _search_symbol(self, sym: str, pnl_data: Dict):
        """Search for a pull-scalper entry signal on a single symbol."""
        pull_eng = self._symbol_pull_engine.get(sym)
        if pull_eng is None:
            return

        m1_data = None
        current_atr = 0.0
        high_vol = False
        symbol_info = None
        current_price = 0.0

        m1_data = self.client.get_rates(sym, cfg.SIGNAL_TIMEFRAME, 500)
        if m1_data is None or len(m1_data) < 10:
            return

        self._feed_m5_volatility(m1_data)

        symbol_info = self.client.get_symbol_info(sym)
        if symbol_info is None:
            return

        current_price = symbol_info.get("ask", 0)

        current_atr = self._compute_atr_m5(m1_data, cfg.ATR_PERIOD)

        signal = self._pull_entry_signal(sym, current_price, symbol_info)
        if signal is not None:
            self.logger.signal(
                f"[{sym}] Pull: {signal['direction']} score={signal['score']:.2f} "
                f"px={current_price:.2f} atr={signal.get('atr', 0):.4f}"
            )

        if signal and m1_data is not None and len(m1_data) >= 15:
            signal["adx_at_entry"] = self._compute_adx(
                m1_data["high"].values, m1_data["low"].values, m1_data["close"].values
            )

        if signal:
            sig_dir = signal.get('direction', 'UNKNOWN')
            sf_key = f"{sym}|{sig_dir}|{signal['score']:.2f}"
            sf_now = time.monotonic()
            if sf_key != self._last_signal_found_key or sf_now - self._last_signal_found_time >= 30:
                self._last_signal_found_key = sf_key
                self._last_signal_found_time = sf_now
                sig_type = "CLID_FOLLOW" if signal.get("signal_type") == "clid_follow" else "PULL"
                self.logger.signal(
                    f"[{sym}] Signal found: [{sig_type}] {sig_dir} | "
                    f"{sig_type} prediction at ${current_price:.2f} "
                    f"(score={signal['score']:.3f} SL={signal.get('sl', 'n/a')} TP={signal.get('tp1', 'n/a')})"
                )

        if signal:
            can_enter, reason = self.risk_manager.can_enter_trade(
                symbol_info, datetime.utcnow(), symbol=sym,
            )
            if not can_enter:
                bk_key = f"{sym}|blocked_{signal['direction']}|{reason}"
                bk_now = time.monotonic()
                if bk_key != self._last_signal_blocked_key or bk_now - self._last_signal_blocked_time >= 30:
                    self._last_signal_blocked_key = bk_key
                    self._last_signal_blocked_time = bk_now
                    self.logger.signal(
                        f"[{sym}] Signal {signal.get('direction', 'UNKNOWN')} "
                        f"blocked: {reason} | "
                        f"price={current_price:.2f} "
                        f"spread={symbol_info.get('spread', 0)}"
                    )
                return

            self._current_signal = signal
            self._symbol_signals[sym] = signal
            self.logger.signal(
                f"[{sym}] Signal triggered: "
                f"[{'CLID_FOLLOW' if signal.get('signal_type') == 'clid_follow' else 'PULL'}] "
                f"{signal.get('direction', 'UNKNOWN')} score={signal['score']:.2f}"
            )
            await self._execute_entry(signal, symbol_info, symbol=sym)

    def _is_high_volatility(self, sym: str, current_atr: float) -> bool:
        if not getattr(cfg, "VOLATILITY_REGIME_ENABLED", True):
            return False
        hist = self._symbol_atr_history.get(sym, [])
        if len(hist) < 20:
            self._symbol_atr_history[sym] = hist + [current_atr]
            return False
        avg_atr = sum(hist[-50:]) / len(hist[-50:])
        self._symbol_atr_history[sym] = hist[-99:] + [current_atr]
        if avg_atr <= 0:
            return False
        return current_atr > avg_atr * cfg.VOLATILITY_ATR_MULT

    def _log_signal_diagnostic(self, reason: str, context: Dict):
        now = time.monotonic()
        key = f"{reason}|{context.get('direction')}|{context.get('price')}"
        if key == self._last_signal_diag_key and now - self._last_signal_diag_time < 30:
            return

        self._last_signal_diag_key = key
        self._last_signal_diag_time = now

        def fmt_num(value, decimals=2):
            if value is None:
                return "n/a"
            try:
                return f"{float(value):.{decimals}f}"
            except (TypeError, ValueError):
                return str(value)

        self.logger.signal(
            f"No entry: {reason} | "
            f"direction={context.get('direction', 'n/a')} "
            f"price={fmt_num(context.get('price'))} "
            f"score={fmt_num(context.get('score'), 3)} "
            f"threshold={fmt_num(context.get('threshold', 0.75), 3)}"
        )

    def _position_age_bars(self, pos: Dict) -> int:
        """Full M5 bars since the position was created (holds for max_hold)."""
        if not pos:
            return 0
        created = pos.get("time")
        ts = None
        if isinstance(created, datetime):
            ts = (created if created.tzinfo else created.replace(tzinfo=timezone.utc)).timestamp()
        elif isinstance(created, (int, float)) and created:
            ts = float(created)
        if not ts:
            return 0
        return int(max(0.0, (time.time() - ts) / 300.0))

    async def _handle_in_trade(self, sym: str, pnl_data: Dict):
        if pnl_data.get("stale"):
            return
        sym_positions = [p for p in pnl_data.get("positions", []) if p.get("_symbol_code") == sym]

        if not sym_positions:
            eng = self._symbol_pull_engine.get(sym)
            last_pos = self._symbol_pull_last_pos.get(sym)
            tracked = self._symbol_pull_disaster_stop.get(sym) or 0.0
            # Disaster stop: detect it immediately (verified-empty broker
            # snapshot + a fresh quote beyond the guard) instead of waiting out
            # the missing-poll grace, then re-evaluate the signal at once.
            if (eng is not None and eng.in_position and tracked > 0
                    and self._disaster_guard_breached(sym, tracked, last_pos, eng)):
                self.logger.warning(
                    f"[{sym}] DISASTER STOP breached — broker closed the position; "
                    f"re-evaluating signal immediately"
                )
                await self._handle_disaster_exit(sym, eng, last_pos, tracked)
                return

            grace = getattr(cfg, "POSITION_GRACE_SECONDS", 30)
            # Grace is measured from when the position first VANISHED from the
            # snapshot, not from entry: a trade older than `grace` must not be
            # declared closed off a single missed poll. get_positions() returns
            # [] on any client/session failure, so one bad tick used to wipe
            # _symbol_pull_entry and permanently orphan the exit circuit.
            missing_since = self._symbol_pos_missing_since.get(sym)
            if missing_since is None:
                self._symbol_pos_missing_since[sym] = time.time()
                self.logger.info(
                    f"[{sym}] Position missing from snapshot — grace {grace}s before treating as closed"
                )
                return
            if time.time() - missing_since < grace:
                return
            self._symbol_pos_missing_since[sym] = None
            self.logger.info(f"[{sym}] Position gone (external close / margin call) — resetting state")
            # If this was a pull trade closed by the ratcheted profit stop, record
            # it as a trail exit at the stop level; other external closes stay
            # external and are never booked as a profit-floor exit.
            if eng is not None and eng.in_position:
                fill_px = 0.0
                if last_pos:
                    acct2 = self.client.get_account_info()
                    bal2 = acct2.get("balance", 0) if acct2 else 0
                    sl = last_pos.get("sl", 0) or 0
                    fill_px = float(sl) if sl else float(last_pos.get("price_current", 0) or 0)
                    trail_level = self._symbol_pull_profit_stop.get(sym, 0.0)
                    pos_dir = 1 if str(last_pos.get("type", "BUY")).upper() == "BUY" else -1
                    entry_px = float(last_pos.get("price_open", getattr(eng, "_entry", 0)) or getattr(eng, "_entry", 0) or 0)
                    cost = float(getattr(eng, "round_trip_price", 0) or 0)
                    profit_stop_hit = trail_level > 0 and fill_px > 0 and (fill_px - entry_px) * pos_dir > cost
                    exit_data = dict(last_pos)
                    exit_data["price_current"] = fill_px
                    self.position_manager.note_closed(
                        exit_data,
                        exit_reason="trail" if profit_stop_hit else "external_close",
                        score=0,
                        balance=bal2,
                    )
                    eng.force_flat(exit_price=fill_px or None)
            self._symbol_states[sym] = self.STATES["IDLE"]
            self._symbol_event_start_ts[sym] = None
            self._symbol_pull_entry[sym] = False
            self._symbol_engine_failures[sym] = 0
            self._symbol_pull_last_stop[sym] = 0.0
            self._symbol_pull_profit_stop[sym] = 0.0
            self._symbol_pull_disaster_stop[sym] = 0.0
            self._symbol_pull_disaster_bar.pop(sym, None)
            self._symbol_pull_last_pos[sym] = {}
            return

        # Position is visible again — the transient snapshot gap is over; from
        # here the exit circuit (trail / signal-flip) resumes normally.
        self._symbol_pos_missing_since[sym] = None

        acct = self.client.get_account_info()
        balance = acct.get("balance", 0) if acct else 0

        # ── Blacklisted pair: never hold — force-close any open position ──
        if self._is_blacklisted(sym):
            self.logger.warning(f"[{sym}] Blacklisted pair — force-closing open position(s)")
            closed = self.trade_executor.close_all_bot_positions(symbol=sym)
            for pos_data in closed:
                self.position_manager.note_closed(
                    pos_data, exit_reason="blacklist", score=0, balance=balance)
            if closed:
                pnl = sum(p.get("profit", 0) for p in closed)
                await self._notify(
                    "trade_close",
                    f"Trade Closed — {sym}",
                    f"Blacklisted pair closed | PnL: ${pnl:+.2f}",
                    {"symbol": sym, "exit_reason": "blacklist", "pnl": pnl},
                )
            self._symbol_states[sym] = self.STATES["IDLE"]
            self._symbol_event_start_ts[sym] = None
            self._symbol_pull_entry[sym] = False
            return

        pos = sym_positions[0]
        # Remember the latest snapshot of the pull position so a later broker-stop
        # (external) close can still be recorded with a sane exit price.
        self._symbol_pull_last_pos[sym] = pos
        direction = pos.get("type", "BUY")
        entry_price = pos.get("price_open", 0)
        current_px = pos.get("price_current", pos.get("current_price", entry_price))
        event_start = self._symbol_event_start_ts.get(sym)

        pos_signal = self._symbol_signals.get(sym)
        minutes_held = (time.time() - event_start) / 60.0 if event_start else 0.0

        # ── Pull scalper exit — engine-driven banker exits ──
        # No timeout, no event loss. The engine emits a pending exit action on a
        # completed M5 bar (pump_tip / trail / signal_flip); we close at market
        # and confirm_exit() so it can reverse on a flip or re-arm the next
        # pullback pattern from the exit price.
        if self._symbol_pull_entry.get(sym, False):
            eng = self._symbol_pull_engine.get(sym)
            if eng is None:
                self.logger.warning(
                    f"[{sym}] Pull engine missing for open pull trade — force-closing to prevent orphan"
                )
                closed = self.trade_executor.close_all_bot_positions(symbol=sym)
                for pos_data in closed:
                    self.position_manager.note_closed(
                        pos_data, exit_reason="engine_missing",
                        score=0, balance=balance)
                if closed:
                    pnl = sum(p.get("profit", 0) for p in closed)
                self._symbol_states[sym] = self.STATES["IDLE"]
                self._symbol_event_start_ts[sym] = None
                self._symbol_pull_entry[sym] = False
                self._symbol_clid_hold_start.pop(sym, None)
                self._symbol_clid_entry_bar.pop(sym, None)
                return
            else:
                recent = self._pull_refresh(sym, eng)
                action = None
                if recent is not None:
                    try:
                        if self._is_clid_follow(sym):
                            action = eng.feed(recent, now_ts=time.time(), clid_reading=self._clid_readings.get(sym))
                        else:
                            action = eng.feed(recent, now_ts=time.time())
                        self._symbol_engine_failures[sym] = 0
                    except Exception as e:
                        self._symbol_engine_failures[sym] = self._symbol_engine_failures.get(sym, 0) + 1
                        self.logger.warning(
                            f"[{sym}] Pull exit eval failed ({self._symbol_engine_failures[sym]}x): {e}"
                        )
                        max_fails = getattr(cfg, "MAX_ENGINE_FAILURES", 5)
                        if self._symbol_engine_failures[sym] >= max_fails:
                            self.logger.warning(
                                f"[{sym}] Pull engine failed {max_fails}x consecutively — force-closing"
                            )
                            closed = self.trade_executor.close_all_bot_positions(symbol=sym)
                            for pos_data in closed:
                                self.position_manager.note_closed(
                                    pos_data, exit_reason="engine_failure",
                                    score=0, balance=balance)
                            if closed:
                                pnl = sum(p.get("profit", 0) for p in closed)
                            self._symbol_states[sym] = self.STATES["IDLE"]
                            self._symbol_event_start_ts[sym] = None
                            self._symbol_pull_entry[sym] = False
                            self._symbol_clid_hold_start.pop(sym, None)
                            self._symbol_clid_entry_bar.pop(sym, None)
                            return
                if action is None or action.get("type") != "exit":
                    self._sync_pull_trail_stop(sym, pos)
                if not self._is_clid_follow(sym):
                    floor_action = self._profit_floor_exit(sym, pos, eng)
                    if floor_action is not None and (action is None or action.get("type") != "exit"):
                        action = floor_action
                direction_int = 1 if str(direction).upper() == "BUY" else -1
                if not self._is_clid_follow(sym) and getattr(cfg, "CLID_OVERSEER_EARLY_CLOSE_ENABLED", False):
                    ov_early = self._clid_overseer(sym, direction_int, "early_close")
                    if ov_early.get("verdict") == "EARLY_CLOSE":
                        min_bars = int(getattr(cfg, "CLID_OVERSEER_EARLY_MIN_BARS", 1))
                        entry_bar = self._symbol_clid_entry_bar.get(sym)
                        bar_now = ov_early.get("bar")
                        allow = True
                        try:
                            if entry_bar and bar_now:
                                eb = datetime.strptime(entry_bar, "%Y-%m-%d %H:%M")
                                bn = datetime.strptime(bar_now, "%Y-%m-%d %H:%M")
                                allow = (bn - eb).total_seconds() / 300 >= min_bars
                        except Exception:
                            allow = True
                        if allow:
                            action = {"type": "exit", "reason": "clid_early_close"}
                if (
                    not self._is_clid_follow(sym)
                    and action is not None
                    and action.get("type") == "exit"
                    and action.get("reason") not in ("clid_early_close", "pump_tip", "signal_flip")
                ):
                    ov_hold = self._clid_overseer(sym, direction_int, "hold")
                    if ov_hold.get("verdict") == "HOLD":
                        bar_now = ov_hold.get("bar")
                        start = self._symbol_clid_hold_start.get(sym)
                        if start != bar_now:
                            self._symbol_clid_hold_start[sym] = bar_now or "unknown"
                        max_bars = int(getattr(cfg, "CLID_OVERSEER_HOLD_MAX_BARS", 6))
                        expired = False
                        try:
                            if start and bar_now and start != "unknown":
                                sb = datetime.strptime(start, "%Y-%m-%d %H:%M")
                                bn = datetime.strptime(bar_now, "%Y-%m-%d %H:%M")
                                expired = (bn - sb).total_seconds() / 300 >= max_bars
                        except Exception:
                            expired = True
                        if not expired:
                            self.logger.signal(
                                f"[{sym}] CLID OVERSEER HOLD overrides {action.get('reason')} "
                                f"({ov_hold['reason']}) bar={bar_now}"
                            )
                            self._sync_pull_trail_stop(sym, pos)
                            if not self._is_clid_follow(sym):
                                self._sync_pull_disaster_stop(sym, pos)
                            return
                        self._symbol_clid_hold_start.pop(sym, None)
                    else:
                        self._symbol_clid_hold_start.pop(sym, None)
                else:
                    self._symbol_clid_hold_start.pop(sym, None)
                if action is None or action.get("type") != "exit":
                    # Wall-clock max_hold watchdog: the engine's exit circuit
                    # increments _hold only while completed M5 bars flow through
                    # feed(). If a pending action (or a stalled data feed) blocks
                    # bar processing, _hold freezes and max_hold can never fire.
                    # The engine hard-caps every trade at max_hold_bars, so a
                    # position whose REAL age exceeds that cap with no exit action
                    # is a stall — force-close it rather than let it run unmanaged.
                    max_hold_bars = int(getattr(eng, "max_hold_bars", 0) or 0)
                    if max_hold_bars > 0 and eng.in_position:
                        age_bars = self._position_age_bars(pos)
                        if age_bars >= max_hold_bars:
                            self.logger.warning(
                                f"[{sym}] Pull max_hold WATCHDOG: real age {age_bars} bars >= "
                                f"{max_hold_bars} with no engine exit (stall) — force-closing"
                            )
                            closed = self.trade_executor.close_all_bot_positions(symbol=sym)
                            for pos_data in closed:
                                self.position_manager.note_closed(
                                    pos_data, exit_reason="max_hold_watchdog",
                                    score=pos_signal.get("score", 0) if pos_signal else 0,
                                    balance=balance)
                            if closed:
                                pnl = sum(p.get("profit", 0) for p in closed)
                                fill_px = self._actual_fill_price(sym, pos, minutes_held) or 0.0
                                eng.confirm_exit(exit_price=fill_px)
                                self._symbol_states[sym] = self.STATES["IDLE"]
                                self._symbol_event_start_ts[sym] = None
                                self._symbol_pull_entry[sym] = False
                                self._symbol_pull_last_stop[sym] = 0.0
                                self._symbol_pull_profit_stop[sym] = 0.0
                                self._symbol_pull_disaster_stop[sym] = 0.0
                                self._symbol_pull_disaster_bar.pop(sym, None)
                                self._symbol_pull_last_pos[sym] = {}
                                self._symbol_clid_hold_start.pop(sym, None)
                                self._symbol_clid_entry_bar.pop(sym, None)
                                await self._notify(
                                    "trade_close",
                                    f"Trade Closed — {sym}",
                                    f"{direction} {sym} closed (max_hold_watchdog) | PnL: ${pnl:+.2f}",
                                    {"symbol": sym, "direction": direction, "exit_reason": "max_hold_watchdog", "pnl": pnl},
                                )
                            return
                    # Still holding: keep the wide disaster stop out of the way
                    # (flash-crash guard only — it must not close a managed trade).
                    if not self._is_clid_follow(sym):
                        self._sync_pull_disaster_stop(sym, pos)
                    return
                exit_reason = action.get("reason", "pull_exit")
                self.logger.signal(
                    f"[{sym}] Pull exit: {exit_reason} | dir={direction} entry={entry_price:.2f} "
                    f"px={current_px:.2f} atr={eng.atr:.4f} held={minutes_held:.1f}m "
                    f"daily_r={eng.daily_r:+.3f}"
                )
                # IMMEDIATE exit on this trigger tick: close the incumbent ticket
                # directly (no follow-on get_positions re-query) so the market
                # close fires with minimal latency after the engine emits its
                # exit — filling as close to the trigger bar's close `bc` as the
                # broker allows, instead of slipping on a slow re-query + DELETE.
                closed = self._close_pull_position(sym, pos)
                for pos_data in closed:
                    self.position_manager.note_closed(
                        pos_data, exit_reason=exit_reason,
                        score=pos_signal.get("score", 0) if pos_signal else 0,
                        balance=balance)
                if closed:
                    pnl = sum(p.get("profit", 0) for p in closed)
                    # Pass the real fill (stopLevel if broker-stop closed it,
                    # else pre-close market) so the engine's daily-R bookkeeping
                    # reflects the actual close price, not a stale bar close.
                    fill_px = self._actual_fill_price(sym, pos, minutes_held) or 0.0
                    eng.confirm_exit(exit_price=fill_px)
                    self._symbol_states[sym] = self.STATES["IDLE"]
                    self._symbol_event_start_ts[sym] = None
                    self._symbol_pull_entry[sym] = False
                    self._symbol_pull_last_stop[sym] = 0.0
                    self._symbol_pull_profit_stop[sym] = 0.0
                    self._symbol_pull_disaster_stop[sym] = 0.0
                    self._symbol_pull_disaster_bar.pop(sym, None)
                    self._symbol_pull_last_pos[sym] = {}
                    self._symbol_clid_hold_start.pop(sym, None)
                    self._symbol_clid_entry_bar.pop(sym, None)
                    await self._notify(
                        "trade_close",
                        f"Trade Closed — {sym}",
                        f"{direction} {sym} closed ({exit_reason}) | PnL: ${pnl:+.2f} | held {int(minutes_held)}m",
                        {"symbol": sym, "direction": direction, "exit_reason": exit_reason, "pnl": pnl, "held_minutes": minutes_held},
                    )
                else:
                    self.logger.warning(f"[{sym}] Pull exit close failed, retrying next tick")
                return

    async def _handle_waiting_for_funds(self, sym: str = None):
        info = self.client.get_account_info()
        min_balance = cfg.SYMBOL_MIN_BALANCE.get(sym, cfg.MIN_BALANCE) if sym else cfg.MIN_BALANCE
        if info and info["balance"] >= min_balance:
            self.logger.info(
                f"Funds detected: ${info['balance']:.2f} (need ${min_balance:.2f}). Starting bot."
            )
            self.state = self.STATES["IDLE"]
            if sym:
                self._symbol_states[sym] = self.STATES["IDLE"]

    async def _execute_entry(self, signal: Dict, symbol_info: Dict, symbol: str = None):
        sym = symbol or self.symbol
        self._symbol_states[sym] = self.STATES["ENTERING"]
        direction = signal["direction"]
        score = signal["score"]

        stale_positions = [p for p in self.position_manager.open_positions if p.get("_symbol_code") == sym]
        if stale_positions:
            self.logger.warning(f"[{sym}] Entry blocked: {len(stale_positions)} existing position(s) still open")
            self._symbol_states[sym] = self.STATES["IN_TRADE"]
            return

        # ── Single-writer guard (anti double-trade across failover instances) ──
        # Local position_manager only sees THIS instance's fills. If a stale
        # lease (or misconfigured failover) lets BOTH primary and backup trade
        # the same shared Capital.com account, they must never stack a second
        # position on the same symbol. Query the BROKER (ground truth shared by
        # every instance) for any live position on this epic and refuse to enter
        # while one exists. This fails closed: if we can't reach the broker we
        # skip the entry rather than risk a duplicate.
        try:
            broker_positions = self.client.get_positions(magic=None, symbol=sym, force_refresh=True)
            if broker_positions is None:
                # get_positions() returns None when the broker state could NOT
                # be verified (session/API failure) and [] only when a verified
                # empty snapshot came back. Fail CLOSED on the former — a
                # transient glitch must never unlock a duplicate entry on the
                # shared account.
                self.logger.warning(
                    f"[{sym}] Entry blocked (single-writer guard): could not verify broker "
                    f"state — skipping to avoid stacking"
                )
                self._symbol_states[sym] = self.STATES["IDLE"]
                return
            if broker_positions:
                self.logger.warning(
                    f"[{sym}] Entry blocked (single-writer guard): {len(broker_positions)} "
                    f"live position(s) on the shared account — skipping to avoid stacking"
                )
                self._symbol_states[sym] = self.STATES["IN_TRADE"]
                return
        except Exception as e:
            self.logger.warning(
                f"[{sym}] Entry aborted (single-writer guard could not verify broker): {e}"
            )
            self._symbol_states[sym] = self.STATES["IDLE"]
            return

        fresh_info = self.client.get_symbol_info(sym)
        if fresh_info is None:
            self.logger.warning(f"[{sym}] Entry blocked: cannot fetch symbol info")
            self._symbol_states[sym] = self.STATES["IDLE"]
            return

        if fresh_info.get("market_status") != "TRADEABLE":
            self.logger.warning(f"[{sym}] Entry blocked: market {fresh_info.get('market_status')}, pausing")
            self._symbol_states[sym] = self.STATES["MARKET_CLOSED"]
            self._last_market_status_check = 0.0
            return

        # Friday close awareness: no NEW positions inside the last
        # FRIDAY_CLOSE_BLOCK_MIN minutes before the weekly close, so no fresh
        # trade gets stuck over the weekend. Existing positions are unaffected.
        mins_left = cfg.minutes_to_friday_close(sym)
        block_min = getattr(cfg, "FRIDAY_CLOSE_BLOCK_MIN", 60)
        if mins_left is not None and mins_left < block_min:
            self.logger.info(
                f"[{sym}] Entry blocked: Friday close in {mins_left:.0f}m "
                f"(block window {block_min}m) — no new positions"
            )
            self._symbol_states[sym] = self.STATES["IDLE"]
            return

        account = self.client.get_account_info()
        if account is None:
            self.logger.warning(f"[{sym}] Entry blocked: cannot fetch account info")
            self._symbol_states[sym] = self.STATES["IDLE"]
            return
        balance = account.get("balance", 0)
        min_balance = cfg.SYMBOL_MIN_BALANCE.get(sym, cfg.MIN_BALANCE)
        if balance < min_balance:
            self.logger.warning(
                f"[{sym}] Entry blocked: balance ${balance:.2f} below minimum ${min_balance:.2f}"
            )
            self._symbol_states[sym] = self.STATES["WAITING_FOR_FUNDS"]
            return

        risk_pct = getattr(cfg, "RISK_PCT", 0.05)
        risk_amount = balance * risk_pct
        atr_at_entry = signal.get("atr", 0)
        contract_size = fresh_info.get("contract_size", 1) or 1
        sl_divisor = 1.0
        if self._is_clid_follow(sym) and getattr(cfg, "CLID_FOLLOW_TRAIL_SIZE_BY_SL", True):
            ft_eng = self._symbol_pull_engine.get(sym)
            sl_r = float(getattr(ft_eng, "sl_r", 1.0)) if ft_eng is not None else 1.0
            if sl_r > 0:
                sl_divisor = sl_r
        if atr_at_entry > 0 and contract_size > 0:
            lot = risk_amount / (atr_at_entry * sl_divisor * contract_size)
        else:
            lot = cfg.LOT_SIZE
        vol_step = max(fresh_info.get("volume_step", cfg.LOT_STEP) or cfg.LOT_STEP, cfg.LOT_STEP)
        lot = round(lot / vol_step) * vol_step
        lot = max(fresh_info.get("volume_min", cfg.MIN_LOT), min(lot, fresh_info.get("volume_max", cfg.MAX_LOT)))
        max_trades = 1

        current_price = fresh_info.get("bid", fresh_info.get("price", 0)) if direction == "SELL" else fresh_info.get("ask", fresh_info.get("price", 0))
        if current_price <= 0:
            self.logger.warning(f"[{sym}] Entry blocked: current price is ${current_price} (no valid bid/ask)")
            self._symbol_states[sym] = self.STATES["IDLE"]
            return
        signal_price = symbol_info.get("bid", 0) if direction == "SELL" else symbol_info.get("ask", 0)
        if signal_price <= 0:
            self.logger.warning(f"[{sym}] Entry blocked: signal price is ${signal_price} (no valid bid/ask)")
            self._symbol_states[sym] = self.STATES["IDLE"]
            return
        drift_amount = abs(current_price - signal_price)
        drift_pct = drift_amount / signal_price * 100
        max_drift = cfg.SYMBOL_MAX_DRIFT.get(sym, 5.00)
        if drift_amount > max_drift:
            self.logger.warning(
                f"[{sym}] Entry blocked: price drifted ${drift_amount:.2f} "
                f"from signal price ${signal_price:.2f} to ${current_price:.2f} "
                f"(max drift ${max_drift:.2f})"
            )
            self._symbol_states[sym] = self.STATES["IDLE"]
            return

        free_margin = account.get("free_margin", 0)
        single_margin = self.client.estimate_margin(sym, lot, current_price)
        if free_margin < single_margin:
            contract_size = fresh_info.get("contract_size", 1)
            leverage = self.client.get_leverage_for_class(fresh_info.get("asset_class", "COMMODITIES"))
            notional_per_lot = contract_size * current_price
            max_lot_by_margin = free_margin * 0.8 / (notional_per_lot / max(1.0, leverage or 1.0))
            vol_step = max(fresh_info.get("volume_step", cfg.LOT_STEP) or cfg.LOT_STEP, cfg.LOT_STEP)
            max_lot_by_margin = round(max_lot_by_margin / vol_step) * vol_step
            max_lot_by_margin = max(fresh_info.get("volume_min", cfg.MIN_LOT), max_lot_by_margin)
            if max_lot_by_margin < lot:
                self.logger.info(
                    f"[{sym}] Reducing lot from {lot:.4f} to {max_lot_by_margin:.4f} "
                    f"(margin: ${free_margin:.2f} available, "
                    f"${single_margin:.2f} needed)"
                )
                lot = max_lot_by_margin
                single_margin = self.client.estimate_margin(sym, lot, current_price)
            if free_margin < single_margin:
                self.logger.warning(
                    f"[{sym}] Entry blocked: insufficient margin "
                    f"(est ${single_margin:.2f} needed, ${free_margin:.2f} available)"
                )
                self._symbol_states[sym] = self.STATES["IDLE"]
                return

        entry_lev = self.client.get_leverage_for_class(fresh_info.get("asset_class", "COMMODITIES"))

        self.logger.info(
            f"[{sym}] Entry: {direction} | score={score:.2f} | "
            f"balance=${balance:.2f} | lot={lot:.2f} | "
            f"max_trades={max_trades} | drift={drift_pct:.3f}% | "
            f"leverage=1:{entry_lev:.0f} (per-instrument) | "
            f"margin=${free_margin:.2f} | "
            f"risk={risk_pct*100:.1f}% (${risk_amount:.2f})"
        )

        any_opened = False
        for i in range(max_trades):
            if i > 0:
                acct = self.client.get_account_info()
                fm = acct.get("free_margin", 0) if acct else 0
                if fm < single_margin:
                    self.logger.info(
                        f"[{sym}] Margin exhausted after {i} trade(s) "
                        f"(${fm:.2f} < ${single_margin:.2f} needed for next)"
                    )
                    break

            ticket = await self.trade_executor.open_market(
                sym, direction, lot, expected_price=current_price
            )
            if ticket is not None:
                any_opened = True
                self.position_manager.register_owned_ticket(ticket)
                if hasattr(self.client, "register_owned_tickets"):
                    self.client.register_owned_tickets([ticket])
                await asyncio.sleep(0.3)
            else:
                err_detail = ""
                err_attr = getattr(self.client, "last_order_error", None)
                if err_attr is not None:
                    try:
                        err_detail = err_attr() if callable(err_attr) else str(err_attr)
                    except Exception:
                        pass
                if "currently closed" in err_detail.lower():
                    self.logger.info(f"[{sym}] Market closed detected, pausing until reopen")
                    self._symbol_states[sym] = self.STATES["MARKET_CLOSED"]
                    return
                if self._is_margin_error(err_detail):
                    self.logger.warning(
                        f"[{sym}] Broker rejected for margin — will retry next tick"
                    )
                    return
                break

        fresh_acct = self.client.get_account_info()
        if fresh_acct:
            self.position_manager.refresh(symbols=list(self.symbols) + [sym])

        if any_opened:
            self._symbol_states[sym] = self.STATES["IN_TRADE"]
            if not getattr(self, "_is_demo", False):
                try:
                    from app.subscription import record_trade_day
                    ident = getattr(self, "_account_id", None) or cfg.CAPITAL_IDENTIFIER or "unknown"
                    await record_trade_day(str(ident))
                except Exception:
                    pass
            self._symbol_event_start_ts[sym] = time.time()
            actual_fill = current_price
            fill_positions = [p for p in self.position_manager.open_positions if p.get("_symbol_code") == sym]
            if fill_positions:
                actual_fill = fill_positions[0].get("price_open", current_price)
            if signal.get("signal_type") in ("pull", "clid_early", "clid_follow"):
                # Engine state machine owns all exits from here, anchored at the ACTUAL fill.
                pull_eng = self._symbol_pull_engine.get(sym)
                if pull_eng is not None:
                    if signal.get("signal_type") == "clid_early":
                        pull_eng.adopt_early_entry(actual_fill, direction, signal.get("regime", "pessimistic"))
                    else:
                        pull_eng.confirm_entry(actual_fill)
                    self._symbol_pull_entry[sym] = True
                    rd = self._clid_readings.get(sym) or {}
                    self._symbol_clid_entry_bar[sym] = rd.get("last_bar", "")
                    if signal.get("signal_type") == "clid_follow":
                        self._arm_clid_follow_initial_stop(
                            sym, ticket, direction, actual_fill, atr_at_entry
                        )
                    else:
                        self._arm_pull_disaster_stop(
                            sym, ticket, direction, actual_fill, atr_at_entry
                        )
                else:
                    self._symbol_pull_entry[sym] = False
            self.logger.info(
                f"[{sym}] Entered {direction} with {max_trades} position(s)"
            )
            await self._notify(
                "trade_open",
                f"Trade Opened — {sym}",
                f"{direction} {lot:.2f} lot {sym} @ ${current_price:.2f} | score={score:.2f}",
                {"symbol": sym, "direction": direction, "lot": lot, "price": current_price, "score": score},
            )
        else:
            self._symbol_states[sym] = self.STATES["IDLE"]
            if signal.get("signal_type") in ("pull", "clid_early", "clid_follow"):
                pull_eng = self._symbol_pull_engine.get(sym)
                if pull_eng is not None:
                    pull_eng.cancel_entry()

    def _write_state(self, force: bool = False):
        if not self._state_file:
            return
        now = time.time()
        if not force and now - self._last_state_write < 1.0:
            return
        self._last_state_write = now
        client = self.client
        account = (client.get_account_info() if client else None) or {}
        symbol_info = (client.get_symbol_info(self.symbol) if client else None) or {}
        state = self.get_state_summary(account=account, symbol_info=symbol_info)
        running = bool(self._running and self.state != self.STATES["STOPPED"])
        payload = {
            "state": self.state,
            "running": running,
            "is_demo": self.is_demo,
            "account": state.get("account", account),
            "bot": state,
            "logs": self.logger.logs[-50:],
            "timestamp": datetime.utcnow().isoformat() + "Z",
        }
        try:
            existing = {}
            if os.path.exists(self._state_file):
                try:
                    with open(self._state_file, "r") as f:
                        existing = json.load(f) or {}
                except Exception:
                    existing = {}
            merged_account = dict(existing.get("account") or {})
            merged_account.update({k: v for k, v in payload["account"].items() if v is not None})
            merged_bot = dict(existing.get("bot") or {})
            for k, v in state.items():
                if k == "positions" and isinstance(v, dict):
                    pos_m = dict(merged_bot.get("positions") or {})
                    pos_m.update(v)
                    merged_bot["positions"] = pos_m
                elif v is not None:
                    merged_bot[k] = v
            payload["account"] = merged_account
            payload["bot"] = merged_bot
            tmp = self._state_file + ".tmp"
            with open(tmp, "w") as f:
                json.dump(payload, f, indent=2, default=str)
            os.replace(tmp, self._state_file)
        except IOError:
            pass

    def get_state_summary(self, account: Optional[Dict] = None, symbol_info: Optional[Dict] = None) -> Dict:
        if account is None and self.client is not None:
            account = self.client.get_account_info()
        acct_out = dict(account or {})
        if symbol_info is None and self.client is not None:
            try:
                symbol_info = self.client.get_symbol_info(self.symbol)
            except Exception:
                symbol_info = None
        if symbol_info:
            acct_out["bid"] = symbol_info.get("bid", acct_out.get("bid", 0))
            acct_out["ask"] = symbol_info.get("ask", acct_out.get("ask", 0))

        pm_summary = self.position_manager.summary()
        open_pos = pm_summary.get("positions", [])
        if open_pos:
            acct_out["profit"] = round(sum(float(p.get("profit") or 0) for p in open_pos), 2)
            if acct_out.get("balance") is not None:
                acct_out["equity"] = round(float(acct_out.get("balance") or 0) + float(acct_out["profit"]), 2)
        quotes = []
        sym_list = list(dict.fromkeys(list(self.symbols) + [p.get("_symbol_code") for p in open_pos if p.get("_symbol_code")]))
        if self.client is not None:
            for s in sym_list[:12]:
                try:
                    si = symbol_info if (s == self.symbol and symbol_info) else self.client.get_symbol_info(s)
                    if si:
                        quotes.append({
                            "symbol": s,
                            "bid": si.get("bid", 0),
                            "ask": si.get("ask", 0),
                            "spread": si.get("spread", 0),
                            "digits": si.get("digits", 2),
                        })
                except Exception:
                    continue
        if quotes:
            acct_out["quotes"] = quotes

        signal = self._current_signal or {}
        news = self.news_state.get_state_info() if self.news_state else {"state": "DISABLED"}
        running = bool(self._running and self.state != self.STATES["STOPPED"])

        return {
            "state": self.state,
            "running": running,
            "is_running": running,
            "is_demo": self.is_demo,
            "account": acct_out,
            "symbol": self.symbol,
            "symbol_states": dict(self._symbol_states),
            "magic": self.magic,
            "signal": signal,
            "news": news,
            "clid": dict(self._clid_readings),
            "clid_overseer": dict(self._clid_overseer_decisions),
            "positions": pm_summary,
            "risk": {},
            "today_net_pnl": pm_summary.get("today_net_pnl", 0.0),
            "trades_version": self.position_manager.trades_version,
            "starting_balance": round(self._starting_balance, 2) if self._starting_balance else None,
            "last_logs": self.logger.logs[-50:],
            "closed_trades": list(self.position_manager.closed_history)[-500:],
        }

    def start(self):
        if self.state == self.STATES["STOPPED"]:
            pass
        self.state = self.STATES["IDLE"]
        for sym in self.symbols:
            self._symbol_states[sym] = self.STATES["IDLE"]
            self._symbol_event_start_ts[sym] = None
            self._symbol_signals[sym] = None
        self.logger.info("Bot manually started")

    def stop(self):
        self.state = self.STATES["STOPPED"]
        for sym in self.symbols:
            self._symbol_states[sym] = self.STATES["STOPPED"]
        self.logger.warning("Bot manually stopped")

    async def emergency_close(self):
        self.logger.warning("Emergency close triggered")
        total = 0
        for sym in self.symbols:
            closed = self.trade_executor.close_all_bot_positions(symbol=sym)
            for pos_data in closed:
                self.position_manager.note_closed(pos_data, exit_reason="emergency")
            total += len(closed)
            if closed:
                self._symbol_states[sym] = self.STATES["IDLE"]
                self._symbol_event_start_ts[sym] = None
        self.position_manager.refresh(symbols=self.symbols)
        await self._notify(
            "trade_close",
            "Emergency Close",
            f"Closed {total} position(s) manually",
            {"count": total, "reason": "emergency"},
        )
        self.state = self.STATES["IDLE"]
        self._write_state(force=True)
        return total

    def update_settings(self, settings: Dict):
        clamped = {}
        if "max_spread_pips" in settings:
            clamped["max_spread_pips"] = max(1.0, min(float(settings["max_spread_pips"]), 500.0))
            self.risk_manager.max_spread = clamped["max_spread_pips"]
        self.logger.info(f"Bot settings updated: {clamped}")

    def login(self, server: str, account: str, password: str) -> Dict:
        self.logger.info(f"Logging into {server} account {account}...")
        ok = self.client.reconnect(server, account, password)
        if ok:
            info = self.client.get_account_info()
            if info:
                if self._starting_balance is None:
                    self._starting_balance = info["balance"]
                self.state = self.STATES["IDLE"]
                for sym in self.symbols:
                    self._symbol_states[sym] = self.STATES["IDLE"]
                self.logger.info(
                    f"Reconnected: {info['name']} | Balance: ${info['balance']:.2f} | "
                    f"Leverage (per instrument): {self._fmt_leverages(info.get('leverages'))}"
                )
                return {"success": True, "account": info}
        err = self.client.last_error()
        self.logger.error(f"Login failed: {err}")
        return {"success": False, "error": str(err)}

    def _load_accounts(self) -> List[Dict]:
        if not os.path.exists(self._accounts_file):
            return []
        try:
            with open(self._accounts_file) as f:
                return json.load(f)
        except (json.JSONDecodeError, IOError):
            return []

    def _save_accounts(self, accounts: List[Dict]):
        with open(self._accounts_file, "w") as f:
            json.dump(accounts, f, indent=2)

    def _anonymize(self, acct: Dict) -> Dict:
        pw = acct.get("password", "")
        masked = pw[:1] + "****" + pw[-1:] if len(pw) > 4 else "****"
        return {k: v if k != "password" else masked for k, v in acct.items()}

    def list_accounts(self) -> List[Dict]:
        return [self._anonymize(a) for a in self._load_accounts()]

    def add_account(self, label: str, server: str, account: str, password: str) -> Dict:
        accounts = self._load_accounts()
        for a in accounts:
            if a["account"] == account and a["server"] == server:
                a["password"] = password
                a["label"] = label
                self._save_accounts(accounts)
                self.logger.info(f"Updated account {account}")
                return {"success": True, "message": "Account updated"}
        accounts.append({"label": label, "server": server, "account": account, "password": password})
        self._save_accounts(accounts)
        self.logger.info(f"Added account {account}")
        return {"success": True, "message": "Account added"}

    def remove_account(self, account_id: str) -> Dict:
        accounts = self._load_accounts()
        filtered = [a for a in accounts if a["account"] != account_id]
        if len(filtered) == len(accounts):
            return {"success": False, "message": "Account not found"}
        self._save_accounts(filtered)
        self.logger.info(f"Removed account {account_id}")
        return {"success": True, "message": "Account removed"}
