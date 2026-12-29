import requests
import math
import json
import pandas as pd
import time
import asyncio
import threading
from typing import Optional, List, Dict, Tuple
from datetime import datetime, timedelta, timezone
from collections import deque
from urllib.parse import urlsplit
import logging
import config as cfg


logger = logging.getLogger(__name__)


TIMEFRAME_MAP = {
    1: "MINUTE",
    5: "MINUTE_5",
    15: "MINUTE_15",
    30: "MINUTE_30",
    16385: "HOUR",
    16408: "HOUR_4",
    16415: "DAY",
    32769: "WEEK",
}

EPIC_MAP = {
    "XAUUSD": "GOLD",
    "GOLD": "GOLD",
    "XAGUSD": "SILVER",
    "SILVER": "SILVER",
    "EURUSD": "EURUSD",
    "GBPUSD": "GBPUSD",
    "US100": "US100",
    "NASDAQ": "US100",
    "NAS100": "US100",
    "US500": "US500",
    "SP500": "US500",
    "US30": "US30",
    "DOW": "US30",
    "DJ30": "US30",
    "DJIA": "US30",
    "JP225": "J225",
    "JPN225": "J225",
    "N225": "J225",
    "J225": "J225",
    "NIKKEI": "J225",
    "DE40": "DE40",
    "GER40": "DE40",
    "GERMANY40": "DE40",
    "DAX": "DE40",
}

EPIC_TO_SYMBOL = {
    "GOLD": "XAUUSD",
    "SILVER": "XAGUSD",
    "US100": "US100",
    "US500": "US500",
    "US30": "US30",
    "J225": "JP225",
    "DE40": "DE40",
    "EURUSD": "EURUSD",
    "GBPUSD": "GBPUSD",
    "NAS100": "US100",
    "SPX500": "US500",
    "DJIA": "US30",
}


class CapitalClient:
    def __init__(self):
        self.connected = False
        self.api_key = None
        self.identifier = None
        self.password = None
        self.demo = True
        self.base_url = None
        self.cst = None
        self.security_token = None
        # Canonical customer identity returned by POST /api/v1/session.
        # clientId is customer-level (shared by that customer's demo/live/
        # multiple sub-accounts); currentAccountId identifies the active one.
        self.client_id: Optional[str] = None
        self.current_account_id: Optional[str] = None
        self._session = requests.Session()
        self._last_activity = 0.0
        self._symbol_info_cache: Dict[str, Dict] = {}
        self._prev_balance = None
        self._daily_pnl_date = None
        self._realized_daily_pnl = 0.0
        self._last_position_pnl: Dict[str, float] = {}
        self._last_order_error = ""
        self._last_error_code = ""
        self._last_error_hint = ""
        self._request_times: deque = deque(maxlen=80)
        self._max_requests_per_sec = 40
        self._ep_request_times: Dict[str, deque] = {}
        self._max_ep_requests_per_sec = 8
        self._lock = threading.RLock()
        self._timeout = 12
        self._preferences_cache: Optional[Dict] = None
        self._preferences_ts = 0.0
        self._preferences_ttl = 300.0
        self._acct_cache: Optional[Dict] = None
        self._acct_cache_ts = 0.0
        self._symbol_info_ts: Dict[str, float] = {}
        self._symbol_info_ttl = 0.8
        self._pos_cache: Optional[List[Dict]] = None
        self._pos_cache_ts = 0.0
        self._pos_cache_ttl = 0.8
        self._rates_cache: Dict[tuple, Tuple[float, pd.DataFrame]] = {}
        self._rates_cache_ttl = 2.0
        self._owned_tickets: set = set()
        self._last_open_fills: Dict[str, Dict] = {}

    def initialize(self, api_key: Optional[str] = None,
                   identifier: Optional[str] = None,
                   password: Optional[str] = None,
                   demo: bool = True) -> bool:
        if api_key:
            self.api_key = api_key
        if identifier:
            self.identifier = identifier
        if password:
            self.password = password
        self.demo = demo
        self.base_url = "https://demo-api-capital.backend-capital.com" if demo else "https://api-capital.backend-capital.com"
        self._symbol_info_cache.clear()
        return self._login()

    def _login(self) -> bool:
        headers = {'X-CAP-API-KEY': self.api_key, 'Content-Type': 'application/json'}
        body = {'identifier': self.identifier, 'password': self.password, 'encryptedPassword': False}
        max_attempts = 5
        for attempt in range(max_attempts):
            try:
                self._throttle()
                r = self._session.post(
                    f"{self.base_url}/api/v1/session",
                    headers=headers,
                    json=body,
                    timeout=self._timeout,
                )
                if r.ok:
                    self.cst = r.headers.get("CST")
                    self.security_token = r.headers.get("X-SECURITY-TOKEN")
                    self.connected = True
                    self._last_activity = time.time()
                    data = r.json()
                    # Canonical identity for billing/trial + account merging.
                    # POST /session returns currentAccountId; GET /session returns
                    # clientId (customer-level) per Capital.com Open API docs.
                    self.client_id = str(data.get("clientId") or "").strip() or None
                    self.current_account_id = str(data.get("currentAccountId") or "").strip() or None
                    if not self.client_id:
                        try:
                            rs = self._session.get(
                                f"{self.base_url}/api/v1/session",
                                headers=self._auth_headers(),
                                timeout=self._timeout,
                            )
                            if rs.ok:
                                sd = rs.json() or {}
                                self.client_id = str(sd.get("clientId") or "").strip() or None
                                if not self.current_account_id:
                                    self.current_account_id = str(sd.get("accountId") or sd.get("currentAccountId") or "").strip() or None
                        except Exception:
                            pass
                    self._prev_balance = data.get("accountInfo", {}).get("balance", 0)
                    self._last_order_error = ""
                    self._last_error_code = ""
                    self._last_error_hint = ""
                    with self._lock:
                        self._pos_cache_ts = 0.0
                        self._acct_cache_ts = 0.0
                        self._symbol_info_ts.clear()
                        self._rates_cache.clear()
                    return True
                self._record_login_error(r.status_code, r.text)
                if r.status_code not in (429, 502, 503, 504):
                    break
            except Exception as exc:
                self._last_order_error = f"{type(exc).__name__}: {exc}"
            if attempt < max_attempts - 1:
                backoff = min(2 ** attempt, 30)
                time.sleep(backoff)
        self.connected = False
        return False

    def _record_login_error(self, status: int, text: str) -> None:
        """Parse a Capital.com login failure into a stable code + friendly hint.

        Capital returns e.g. {'errorCode': 'error.invalid.details', ...} or a
        bare string body. Keep the raw HTTP text too so callers can fall back.
        """
        code = ""
        message = ""
        if text:
            try:
                data = json.loads(text)
                if isinstance(data, dict):
                    code = str(data.get("errorCode") or "")
                    message = str(data.get("errorMessage") or data.get("message") or "")
            except (ValueError, TypeError):
                pass
        if not message:
            message = text[:500]
        self._last_error_code = code
        self._last_error_hint = self._friendly_auth_error(code, message, status)
        self._last_order_error = f"HTTP {status}: {message}"

    @staticmethod
    def _friendly_auth_error(code: str, message: str, status: int) -> str:
        """Map Capital login errors to actionable, human-readable messages."""
        known = {
            "error.invalid.api-key": "The API key is invalid or was revoked. Generate a new key in Capital.com → Settings → API integrations.",
            "error.invalid.details": "The identifier or password is incorrect. Capital.com uses the same credentials for demo and live — double-check your email and API key password.",
            "error.invalid.identifier": "No Capital.com account matches this identifier/email.",
            "error.invalid.password": "The password is incorrect.",
            "error.account.disabled": "This Capital.com account is disabled. Contact Capital.com support.",
            "error.too.many.requests": "Capital.com is rate-limiting login attempts. Wait a few minutes and try again.",
            "error.invalid.session": "Session rejected. Try again.",
        }
        lowered = code.lower()
        if lowered in known:
            return known[lowered]
        if "api" in lowered and "key" in lowered:
            return known["error.invalid.api-key"]
        if "invalid" in lowered:
            return "The identifier or password is incorrect for this account type."
        if status == 401:
            return "Authentication failed — check your email and API key password (same for demo and live)."
        if status == 403:
            return "Access denied by Capital.com. The API key may lack trading permissions or the account is restricted."
        if status in (429, 502, 503, 504):
            return f"Capital.com is temporarily unavailable (HTTP {status}). Try again shortly."
        return message or f"Broker authentication failed (HTTP {status})."

    def _auth_headers(self) -> Dict:
        return {"CST": self.cst or "", "X-SECURITY-TOKEN": self.security_token or "", "Content-Type": "application/json"}

    def _ensure_session(self) -> bool:
        if not self.connected:
            return False
        if time.time() - self._last_activity > 280:
            try:
                self._throttle("GET", f"{self.base_url}/api/v1/ping")
                r = self._session.get(
                    f"{self.base_url}/api/v1/ping",
                    headers=self._auth_headers(),
                    timeout=self._timeout,
                )
                if r.status_code in (401, 403):
                    self._login()
                elif r.status_code != 200:
                    return False
            except Exception:
                return False
        if self.connected:
            self._last_activity = time.time()
        return self.connected

    @staticmethod
    def _endpoint_bucket(method: str, url: str) -> str:
        path = urlsplit(url or "").path or ""
        idx = path.find("/api/v1")
        if idx >= 0:
            path = path[idx + len("/api/v1"):]
        parts = [p for p in path.split("/") if p]
        if parts and parts[0] in ("positions", "confirms", "prices", "markets") and len(parts) > 1:
            parts = parts[:1] + ["*"]
        return f"{method.upper()}:" + "/" + "/".join(parts)

    def _throttle(self, method: str = "GET", url: str = ""):
        bucket = self._endpoint_bucket(method, url) if url else f"{method.upper()}:/session"
        while True:
            sleep_for = 0.0
            now = time.time()
            with self._lock:
                while self._request_times and now - self._request_times[0] > 1.0:
                    self._request_times.popleft()
                ep_q = self._ep_request_times.get(bucket)
                if ep_q is None:
                    ep_q = deque()
                    self._ep_request_times[bucket] = ep_q
                while ep_q and now - ep_q[0] > 1.0:
                    ep_q.popleft()
                if len(ep_q) >= self._max_ep_requests_per_sec:
                    sleep_for = max(sleep_for, 1.0 - (now - ep_q[0]) + 0.01)
                if len(self._request_times) >= self._max_requests_per_sec:
                    sleep_for = max(sleep_for, 1.0 - (now - self._request_times[0]) + 0.01)
                if sleep_for <= 0:
                    ep_q.append(now)
                    self._request_times.append(now)
                    return
            time.sleep(min(max(sleep_for, 0.01), 1.0))

    def _request(self, method: str, url: str, **kwargs) -> Optional[requests.Response]:
        kwargs.setdefault("timeout", self._timeout)
        for attempt in range(2):
            self._throttle(method, url)
            try:
                r = self._session.request(method, url, **kwargs)
                if r.status_code == 429:
                    try:
                        retry_after = float(r.headers.get("Retry-After", 1.0) or 1.0)
                    except (ValueError, TypeError):
                        retry_after = 1.0
                    retry_after = min(max(retry_after, 0.2), 2.0)
                    self._last_order_error = f"HTTP 429: rate limited (endpoint {self._endpoint_bucket(method, url)})"
                    logger.warning("Rate limited on %s %s (attempt %d), backing off %.2fs", method, self._endpoint_bucket(method, url), attempt + 1, retry_after)
                    if attempt == 0:
                        time.sleep(retry_after)
                        continue
                    return r
                if r.status_code == 401 and attempt == 0:
                    self._last_order_error = "HTTP 401: unauthorized, re-authenticating"
                    if self._login():
                        kwargs["headers"] = self._auth_headers()
                        continue
                    self._last_order_error = "Re-authentication failed"
                    return r
                return r
            except Exception as exc:
                logger.warning("Capital API %s %s failed (attempt %d): %s", method, url, attempt + 1, exc)
                if attempt == 0:
                    time.sleep(0.2)
                    continue
                self._last_order_error = f"{type(exc).__name__}: {exc}"
                return None
        return None

    def shutdown(self):
        with self._lock:
            self._pos_cache_ts = 0.0
            self._acct_cache_ts = 0.0
            self._symbol_info_ts = 0.0
            self._rates_cache.clear()
        if self.connected:
            try:
                self._session.delete(
                    f"{self.base_url}/api/v1/session",
                    headers=self._auth_headers(),
                    timeout=self._timeout,
                )
            except Exception:
                pass
        self.connected = False

    def is_connected(self) -> bool:
        return self.connected

    def reconnect(self, server: str, account: str, password: str, api_key: Optional[str] = None, demo: Optional[bool] = None) -> bool:
        self.shutdown()
        if demo is not None:
            self.demo = demo
        else:
            self.demo = "demo" in server.lower() if server else self.demo
        return self.initialize(api_key or self.api_key, account, password, demo=self.demo)

    def last_error(self) -> Tuple[int, str]:
        return 0, self._last_order_error or "No error"

    def last_error_hint(self) -> str:
        return self._last_error_hint or self._last_order_error or ""

    def last_error_code(self) -> str:
        return self._last_error_code

    def last_order_error(self) -> str:
        return self._last_order_error

    def select_symbol(self, symbol: str) -> bool:
        info = self.get_symbol_info(symbol)
        if info is None:
            return False
        return info.get("market_status") == "TRADEABLE"

    def get_account_preferences(self) -> Optional[Dict]:
        """Fetch leverage per asset class from /accounts/preferences.

        Returns {"leverages": {"COMMODITIES": {"current": 5, ...}, ...}} or None.
        Cached for _preferences_ttl seconds to avoid hammering the endpoint.
        """
        if not self._ensure_session():
            return self._preferences_cache
        now = time.time()
        if self._preferences_cache is not None and now - self._preferences_ts < self._preferences_ttl:
            return self._preferences_cache
        try:
            r = self._request("GET", f"{self.base_url}/api/v1/accounts/preferences",
                              headers=self._auth_headers())
            if r is not None and r.ok:
                data = r.json() or {}
                self._preferences_cache = data
                self._preferences_ts = now
                return data
        except Exception:
            pass
        return self._preferences_cache

    def get_leverage_for_class(self, asset_class: str) -> float:
        """Current leverage for an asset class (e.g. COMMODITIES, INDICES).

        Falls back to 1 / margin_factor style defaults if preferences are
        unavailable. Capital.com caps commodities/indices leverage (<=20), so a
        missing value defaults to 20 (the least-margin requirement) rather than
        the old hardcoded 100.
        """
        pref = self.get_account_preferences()
        if pref:
            lev = (pref.get("leverages") or {}).get(asset_class, {})
            current = lev.get("current") if isinstance(lev, dict) else None
            if current:
                try:
                    return float(current)
                except (TypeError, ValueError):
                    pass
        return 20.0

    def _max_account_leverage(self) -> float:
        """Largest current leverage across asset classes (for display only)."""
        pref = self.get_account_preferences()
        if pref:
            levs = pref.get("leverages") or {}
            values = []
            for lev in levs.values():
                if isinstance(lev, dict):
                    try:
                        values.append(float(lev.get("current") or 0))
                    except (TypeError, ValueError):
                        pass
            if values:
                return max(values)
        return 20.0

    def estimate_margin(self, symbol: str, lot: float, price: float) -> float:
        """Estimate required margin for an order before submitting it.

        margin = (lot * contract_size * price) / leverage

        Uses the real per-asset-class leverage from /accounts/preferences and
        the per-symbol contract size (config). This replaces the old formula
        `lot * price * margin_rate * 1`, which (a) ignored contract size (the
        `* 1`), (b) read marginFactor from the wrong location, and (c) treated
        a PERCENTAGE value as a decimal fraction.
        """
        info = self.get_symbol_info(symbol) or {}
        asset_class = info.get("asset_class") or getattr(cfg, "SYMBOL_ASSET_CLASS", {}).get(symbol, "COMMODITIES")
        contract_size = info.get("contract_size") or float(getattr(cfg, "SYMBOL_CONTRACT_SIZE", {}).get(symbol, 1))
        leverage = self.get_leverage_for_class(asset_class)
        try:
            return max(0.0, float(lot)) * max(0.0, float(contract_size)) * max(0.0, float(price)) / max(1.0, leverage)
        except (TypeError, ValueError):
            return 0.0

    def get_account_info(self, force_refresh: bool = False) -> Optional[Dict]:
        now = time.time()
        if not force_refresh and self._acct_cache is not None and now - self._acct_cache_ts < 1.0:
            return dict(self._acct_cache)
        if not self._ensure_session():
            self._last_order_error = "session_not_connected"
            return None
        try:
            r = self._request("GET", f"{self.base_url}/api/v1/accounts", headers=self._auth_headers())
            if r is not None and r.ok:
                accounts = r.json().get("accounts", [])
                preferred = None
                if self.current_account_id:
                    for acct in accounts:
                        if str(acct.get("accountId")) == str(self.current_account_id):
                            preferred = acct
                            break
                if preferred is None:
                    for acct in accounts:
                        if acct.get("preferred"):
                            preferred = acct
                            break
                if preferred is None and accounts:
                    preferred = accounts[0]
                if preferred is not None:
                    bal = preferred.get("balance", {}) or {}
                    raw_balance = float(bal.get("balance", 0) or 0)
                    raw_profit = float(bal.get("profitLoss", 0) or 0)
                    info = {
                        "account_number": preferred.get("accountId", ""),
                        "client_id": self.client_id,
                        "current_account_id": self.current_account_id,
                        "balance": raw_balance,
                        "equity": raw_balance + raw_profit,
                        "margin": 0,
                        "free_margin": float(bal.get("available", 0) or 0),
                        "margin_level": 0,
                        "leverage": self._max_account_leverage(),
                        "leverages": (self.get_account_preferences() or {}).get("leverages", {}),
                        "currency": preferred.get("currency", "USD"),
                        "profit": raw_profit,
                        "server": "Capital.com Demo" if self.demo else "Capital.com Live",
                        "name": "Capital.com",
                    }
                    with self._lock:
                        self._acct_cache = dict(info)
                        self._acct_cache_ts = time.time()
                    return dict(info)
        except Exception as exc:
            logger.warning("get_account_info failed: %s", exc)
        return None

    def _resolve_epic(self, symbol: str) -> str:
        return EPIC_MAP.get((symbol or "").upper(), (symbol or "").upper())

    def get_symbol_info(self, symbol: str, force_refresh: bool = False) -> Optional[Dict]:
        epic = self._resolve_epic(symbol)
        now = time.time()
        if not force_refresh:
            cached = self._symbol_info_cache.get(epic)
            ts = self._symbol_info_ts.get(epic, 0.0)
            if cached is not None and now - ts < self._symbol_info_ttl:
                return dict(cached)
        if not self._ensure_session():
            return None
        try:
            r = self._request("GET", f"{self.base_url}/api/v1/markets/{epic}", headers=self._auth_headers())
            if r is not None and r.ok:
                data = r.json()
                snap = data.get("snapshot", {})
                inst = data.get("instrument", {})
                dr = data.get("dealingRules", {})
                dpf = int(snap.get("decimalPlacesFactor", 2))
                # Capital.com returns marginFactor under instrument (e.g. 10 =
                # 10%), NOT under dealingRules. It is a PERCENTAGE, so convert to
                # a decimal fraction of notional for the margin estimate.
                mf_raw = float(inst.get("marginFactor", 0) or 0)
                mf_unit = inst.get("marginFactorUnit", "PERCENTAGE")
                if mf_raw > 0 and mf_unit == "PERCENTAGE":
                    margin_rate = mf_raw / 100.0
                else:
                    margin_rate = float(getattr(cfg, "SYMBOL_MARGIN_FACTOR", {}).get(symbol, mf_raw or 0.01))
                info = {
                    "symbol": self._symbol_for_epic(epic) or symbol,
                    "name": inst.get("name", symbol),
                    "epic": epic,
                    "spread": max(0, float(snap.get("offer", 0) or 0) - float(snap.get("bid", 0) or 0)),
                    "digits": dpf,
                    "point": 10 ** -dpf,
                    "bid": float(snap.get("bid", 0) or 0),
                    "ask": float(snap.get("offer", 0) or 0),
                    "high": float(snap.get("high", 0) or 0),
                    "low": float(snap.get("low", 0) or 0),
                    "volume_min": float(dr.get("minDealSize", {}).get("value", 0.01)),
                    "volume_max": float(dr.get("maxDealSize", {}).get("value", 100)),
                    "volume_step": float(dr.get("minSizeIncrement", {}).get("value", 0.01)),
                    "margin_rate": margin_rate,
                    "margin_factor_raw": mf_raw,
                    "margin_factor_unit": mf_unit,
                    "contract_size": float(getattr(cfg, "SYMBOL_CONTRACT_SIZE", {}).get(symbol, 1)),
                    "asset_class": inst.get("type", getattr(cfg, "SYMBOL_ASSET_CLASS", {}).get(symbol, "COMMODITIES")),
                    "trade_mode": "ENABLED" if snap.get("marketStatus") == "TRADEABLE" else "DISABLED",
                    "market_status": snap.get("marketStatus", ""),
                    "filling_mode": 0,
                    "trade_stops_level": 0,
                }
                with self._lock:
                    self._symbol_info_cache[epic] = dict(info)
                    self._symbol_info_ts[epic] = time.time()
                return info
        except Exception as exc:
            logger.warning("get_symbol_info(%s) failed: %s", symbol, exc)
        return None

    def get_rates(self, symbol: str, timeframe: int, count: int) -> Optional[pd.DataFrame]:
        epic = self._resolve_epic(symbol)
        resolution = TIMEFRAME_MAP.get(timeframe, "MINUTE")
        key = (epic, resolution, int(count))
        now = time.time()
        with self._lock:
            hit = self._rates_cache.get(key)
            if hit is not None and now - hit[0] < self._rates_cache_ttl:
                return hit[1].copy()
        if not self._ensure_session():
            return None
        try:
            r = self._request("GET", f"{self.base_url}/api/v1/prices/{epic}",
                                  params={"resolution": resolution, "max": count},
                                  headers=self._auth_headers())
            if r is not None and r.ok:
                prices = r.json().get("prices", [])
                if not prices:
                    return None
                df = pd.DataFrame(self._parse_prices(prices))
                with self._lock:
                    self._rates_cache[key] = (time.time(), df)
                    if len(self._rates_cache) > 120:
                        oldest = sorted(self._rates_cache, key=lambda k: self._rates_cache[k][0])[:20]
                        for k in oldest:
                            self._rates_cache.pop(k, None)
                return df.copy()
        except Exception:
            pass
        return None

    def get_rates_range(self, symbol: str, timeframe: int,
                        from_dt: datetime, to_dt: datetime) -> Optional[pd.DataFrame]:
        epic = self._resolve_epic(symbol)
        resolution = TIMEFRAME_MAP.get(timeframe, "MINUTE")
        if not self._ensure_session():
            return None

        # Always page BACKWARD from the most recent candle. Capital.com caps a
        # single from/to range response (default/max candles per request), and a
        # capped response is NOT guaranteed to end at the newest bar — if it is
        # truncated to the OLDEST candles in range, the tail goes stale and any
        # candle-window detection silently never fires. Paginating from the
        # latest bar guarantees fresh data plus the requested history.
        page_max = 1000
        need = int((to_dt - from_dt).total_seconds() // 60) + 1
        pages = max(1, min(int(math.ceil(need / page_max)), 20))

        all_rows = []
        cursor_to = None
        for _ in range(pages):
            try:
                params = {"resolution": resolution, "max": page_max}
                if cursor_to:
                    params["to"] = cursor_to
                r = self._request("GET", f"{self.base_url}/api/v1/prices/{epic}",
                                  params=params,
                                  headers=self._auth_headers())
                if r is None or not r.ok:
                    break
                prices = r.json().get("prices", [])
                if not prices:
                    break
                all_rows.extend(self._parse_prices(prices))
                snap_times = [p.get("snapshotTime", "") for p in prices if p.get("snapshotTime")]
                if not snap_times:
                    break
                # Order-independent cursor: the oldest candle in this page is
                # the `to` bound for the next (older) page. Using min() rather
                # than prices[0] handles either ascending or descending order.
                oldest = min(snap_times)
                if oldest == cursor_to:
                    break  # no older data — start of available history reached
                cursor_to = oldest
            except Exception:
                break

        if not all_rows:
            # `to`-cursor pagination failed entirely (e.g. bad cursor rejected).
            # Fall back to the plain most-recent-N fetch used everywhere else —
            # returns the latest candles only, but at least we return data.
            try:
                r = self._request("GET", f"{self.base_url}/api/v1/prices/{epic}",
                                  params={"resolution": resolution, "max": page_max},
                                  headers=self._auth_headers())
                if r is not None and r.ok:
                    prices = r.json().get("prices", [])
                    if prices:
                        all_rows = self._parse_prices(prices)
            except Exception:
                pass

        if not all_rows:
            return None
        df = pd.DataFrame(all_rows)
        df.drop_duplicates(subset="time", keep="last", inplace=True)
        df.sort_values("time", inplace=True)
        df.reset_index(drop=True, inplace=True)

        mask = (df["time"] >= from_dt) & (df["time"] <= to_dt)
        return df[mask].copy() if mask.any() else df

    def get_all_markets(self) -> Optional[List[Dict]]:
        """Fetch the full tradable-market catalog in ONE request.

        Capital.com returns every market (4000+) with live snapshot fields
        (bid/offer/status/type/high/low/pct change) when a pageSize param is
        sent, regardless of its value. Used by the pair scanner to pick
        tradeable instruments on the whole board each scan."""
        if not self._ensure_session():
            return None
        try:
            r = self._request(
                "GET", f"{self.base_url}/api/v1/markets",
                params={"pageSize": 500},
                headers=self._auth_headers(),
            )
            if r is not None and r.ok:
                return r.json().get("markets") or []
        except Exception:
            pass
        return None

    @staticmethod
    def _extract_price(price_field, side: str = "bid") -> float:
        if isinstance(price_field, dict):
            return float(price_field.get(side if side == "bid" else "ask", 0))
        try:
            return float(price_field)
        except (TypeError, ValueError):
            return 0.0

    def _parse_prices(self, prices: list) -> list:
        rows = []
        for p in prices:
            t = p.get("snapshotTime", "").replace("Z", "+00:00") if p.get("snapshotTime") else ""
            if not t:
                continue
            if "." not in t and "+" not in t:
                t += "+00:00"
            try:
                dt = datetime.fromisoformat(t)
            except ValueError:
                continue
            if dt.tzinfo is not None:
                dt = dt.replace(tzinfo=None)
            open_price = p.get("openPrice", {})
            high_price = p.get("highPrice", {})
            low_price = p.get("lowPrice", {})
            close_price = p.get("closePrice", {})
            open_bid = self._extract_price(open_price, "bid")
            open_ask = self._extract_price(open_price, "ask")
            high_bid = self._extract_price(high_price, "bid")
            high_ask = self._extract_price(high_price, "ask")
            low_bid = self._extract_price(low_price, "bid")
            low_ask = self._extract_price(low_price, "ask")
            close_bid = self._extract_price(close_price, "bid")
            close_ask = self._extract_price(close_price, "ask")
            rows.append({
                "time": dt,
                "open": open_bid,
                "high": high_bid,
                "low": low_bid,
                "close": close_bid,
                "open_bid": open_bid,
                "open_ask": open_ask,
                "high_bid": high_bid,
                "high_ask": high_ask,
                "low_bid": low_bid,
                "low_ask": low_ask,
                "close_bid": close_bid,
                "close_ask": close_ask,
                "tick_volume": int(p.get("lastTradedVolume", 0)),
                "spread": round(max(0, open_ask - open_bid), 5),
                "real_volume": int(p.get("lastTradedVolume", 0)),
            })
        return rows

    @staticmethod
    def _bare_ticket(ticket) -> str:
        s = str(ticket if ticket is not None else "").strip()
        if s.lower().startswith("p_"):
            s = s[2:]
        return s

    def register_owned_tickets(self, tickets) -> None:
        cleaned = set()
        for t in tickets or []:
            b = self._bare_ticket(t)
            if b and b.lower() not in ("none", "null"):
                cleaned.add(b)
        if not cleaned:
            return
        with self._lock:
            self._owned_tickets.update(cleaned)

    def unregister_owned_tickets(self, tickets) -> None:
        cleaned = {self._bare_ticket(t) for t in (tickets or []) if self._bare_ticket(t)}
        if not cleaned:
            return
        with self._lock:
            self._owned_tickets.difference_update(cleaned)

    @staticmethod
    def _parse_broker_dt(raw) -> Optional[datetime]:
        if not raw:
            return None
        try:
            if isinstance(raw, datetime):
                dt = raw
            else:
                s = str(raw).strip()
                if s.endswith("Z"):
                    s = s[:-1] + "+00:00"
                dt = datetime.fromisoformat(s)
            if dt.tzinfo is not None:
                dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
            return dt
        except Exception:
            return None

    def _symbol_for_epic(self, epic: str) -> str:
        e = (epic or "").upper()
        if e in EPIC_TO_SYMBOL:
            return EPIC_TO_SYMBOL[e]
        if e in EPIC_MAP and EPIC_MAP[e] == e:
            return e
        return e

    def _matches_symbol(self, pos: Dict, symbol: Optional[str]) -> bool:
        if not symbol:
            return True
        target_epic = self._resolve_epic(symbol)
        return (pos.get("epic") == target_epic
                or pos.get("_symbol_code") == str(symbol).upper()
                or self._resolve_epic(str(pos.get("symbol") or "")) == target_epic)

    def _positions_snapshot(self, force_refresh: bool = False) -> Optional[List[Dict]]:
        now = time.time()
        if not force_refresh:
            with self._lock:
                if self._pos_cache is not None and now - self._pos_cache_ts < self._pos_cache_ttl:
                    return [dict(p) for p in self._pos_cache]
        if not self._ensure_session():
            return None
        try:
            r = self._request("GET", f"{self.base_url}/api/v1/positions", headers=self._auth_headers())
        except Exception as exc:
            logger.warning("get_positions request error: %s", exc)
            return None
        if r is None or not r.ok:
            logger.warning("get_positions failed: status=%s", getattr(r, "status_code", None))
            return None
        try:
            payload = r.json() or {}
        except Exception:
            return None
        parsed: List[Dict] = []
        for pos_data in payload.get("positions", []) or []:
            p = pos_data.get("position", {}) or {}
            mkt = pos_data.get("market", {}) or {}
            epic = mkt.get("epic", "")
            deal_id = str(p.get("dealId") or "")
            if not deal_id:
                continue
            sym_code = self._symbol_for_epic(epic)
            direction = "BUY" if str(p.get("direction", "")).upper() == "BUY" else "SELL"
            level = float(p.get("level", 0) or 0)
            bid = mkt.get("bid")
            offer = mkt.get("offer")
            cur_raw = (offer if offer is not None else bid) if direction == "SELL" else (bid if bid is not None else offer)
            cur = float(cur_raw) if cur_raw is not None else level
            upl = float(p.get("upl") or 0)
            created_dt = (self._parse_broker_dt(p.get("createdDateUTC"))
                          or self._parse_broker_dt(p.get("createdDate"))
                          or datetime.utcnow())
            parsed.append({
                "ticket": deal_id,
                "deal_id": deal_id,
                "symbol": sym_code,
                "_symbol_code": sym_code,
                "epic": epic,
                "instrument_name": mkt.get("instrumentName", ""),
                "type": direction,
                "direction": direction,
                "volume": float(p.get("size", 0) or 0),
                "price_open": level,
                "price_current": cur,
                "sl": float(p.get("stopLevel", 0)) if p.get("stopLevel") else 0.0,
                "tp": float(p.get("profitLevel", 0)) if p.get("profitLevel") else 0.0,
                "profit": upl,
                "swap": 0.0,
                "magic": getattr(cfg, "MAGIC_NUMBER", 0),
                "comment": str(p.get("reference") or ""),
                "time": created_dt,
            })
        with self._lock:
            self._pos_cache = [dict(p) for p in parsed]
            self._pos_cache_ts = time.time()
        self._update_position_pnl_cache(parsed)
        return parsed

    def get_positions(self, magic: Optional[int] = None, symbol: Optional[str] = None,
                      force_refresh: bool = False, owned_tickets=None) -> Optional[List[Dict]]:
        snapshot = self._positions_snapshot(force_refresh=force_refresh)
        if snapshot is None:
            return None
        result = [p for p in snapshot if self._matches_symbol(p, symbol)]
        if magic is not None:
            with self._lock:
                owned_bare = set(self._owned_tickets)
            for t in owned_tickets or ():
                b = self._bare_ticket(t)
                if b:
                    owned_bare.add(b)
            magic_str = str(int(magic)) if str(magic).lstrip("-").isdigit() else str(magic)
            filtered = []
            for p in result:
                bare = self._bare_ticket(p.get("ticket"))
                if bare and bare in owned_bare:
                    filtered.append(p)
                    continue
                ref = str(p.get("comment") or "").strip()
                if ref and not ref.lower().startswith(("p_", "o_")) and (ref == magic_str or ref.startswith(magic_str + ":")):
                    filtered.append(p)
            result = filtered
        return [dict(p) for p in result]

    def _update_position_pnl_cache(self, positions: List[Dict]):
        with self._lock:
            current = {str(p["ticket"]): float(p.get("profit", 0.0)) for p in positions}
            for ticket, last_pnl in list(self._last_position_pnl.items()):
                if ticket not in current:
                    self._realized_daily_pnl += last_pnl
                    del self._last_position_pnl[ticket]
            self._last_position_pnl.update(current)

    def get_history_deals(self, from_dt: datetime, to_dt: datetime,
                          magic: Optional[int] = None) -> List[Dict]:
        if not self._ensure_session():
            return []
        try:
            r = self._request("GET", f"{self.base_url}/api/v1/history/activity",
                                  params={"from": from_dt.strftime("%Y-%m-%dT%H:%M:%S"),
                                          "to": to_dt.strftime("%Y-%m-%dT%H:%M:%S"),
                                          "detailed": "true"},
                                  headers=self._auth_headers())
            if r.ok:
                result = []
                for act in r.json().get("activities", []):
                    if act.get("type") == "POSITION":
                        result.append({
                            "ticket": act.get("dealId", ""),
                            "symbol": act.get("epic", ""),
                            "type": act.get("status", ""),
                            "volume": 0,
                            "price": 0,
                            "profit": 0,
                            "magic": magic or 0,
                            "comment": "",
                            "time": datetime.fromisoformat(act.get("dateUTC", "").replace("Z", "+00:00")) if act.get("dateUTC") else datetime.now(),
                        })
                return result
        except Exception:
            pass
        return []

    def get_net_deposits(self, from_dt: datetime, to_dt: datetime) -> Optional[float]:
        """Net cash moved in/out of the trading account (deposits - withdrawals)
        over [from_dt, to_dt], read from Capital.com's transaction history.

        Used to strip funding events out of balance-difference P/L so a deposit
        never looks like profit (and never gets charged the 15% fee).  Returns
        ``None`` when the history could not be read, so billing can fall back to
        a stored value instead of silently treating a deposit as profit.
        """
        if not self._ensure_session():
            return None
        try:
            r = self._request(
                "GET",
                f"{self.base_url}/api/v1/history/transactions",
                params={
                    "from": from_dt.strftime("%Y-%m-%dT%H:%M:%S"),
                    "to": to_dt.strftime("%Y-%m-%dT%H:%M:%S"),
                },
                headers=self._auth_headers(),
            )
            if not r.ok:
                return None
            txns = r.json().get("transactions", []) or []
            net = 0.0
            for t in txns:
                ttype = str(
                    t.get("transactionType")
                    or t.get("type")
                    or t.get("status")
                    or ""
                ).upper()
                if "DEPOSIT" not in ttype and "WITHDRAW" not in ttype:
                    continue
                try:
                    amt = float(
                        t.get("amount")
                        or t.get("size")
                        or t.get("value")
                        or 0
                    )
                except (TypeError, ValueError):
                    amt = 0.0
                amt = abs(amt)
                if "WITHDRAW" in ttype:
                    net -= amt
                else:
                    net += amt
            return round(net, 2)
        except Exception:
            return None

    def get_filling_type(self, symbol: str) -> int:
        return 0

    def get_total_daily_pnl(self, magic: int) -> float:
        now = datetime.utcnow()
        today = now.date()

        if self._daily_pnl_date != today:
            info = self.get_account_info()
            if info:
                self._prev_balance = info.get("balance", 0)
                self._daily_pnl_date = today

        info = self.get_account_info()
        if info is None or self._prev_balance is None:
            return 0.0

        current_balance = info.get("balance", 0)
        all_positions = self.get_positions(magic, symbol=None) or []
        open_pnl = sum(p.get("profit", 0) for p in all_positions)
        return (current_balance - self._prev_balance) + open_pnl

    async def order_send(self, request: dict) -> Dict:
        epic = request.get("epic") or self._resolve_epic(request.get("symbol") or "GOLD")
        req_type = request.get("type")
        if req_type is None:
            logger.error("Missing 'type' in request")
            return {"retcode": 10004, "order": 0, "comment": "missing_order_type",
                    "volume": 0, "price": 0, "bid": 0, "ask": 0, "success": False}
        direction = "BUY" if req_type == 0 else "SELL"
        volume = request.get("volume", 0.01)

        sl = request.get("sl")
        tp = request.get("tp")

        result = await self._open_position_raw(epic, direction, volume, sl, tp)
        if result:
            return {"retcode": 10009, "order": result.get("dealReference", ""), "comment": "Done",
                    "volume": volume, "price": 0, "bid": 0, "ask": 0, "success": True}
        return {"retcode": 10004, "order": 0, "comment": "Open failed", "volume": 0, "price": 0,
                "bid": 0, "ask": 0, "success": False}

    async def _open_position_raw(self, epic: str, direction: str, volume: float,
                                   stop_loss: Optional[float] = None,
                                   take_profit: Optional[float] = None,
                                    force_open: bool = True,
                                    reference: str = "") -> Optional[Dict]:
        if not self._ensure_session():
            return None
        body = {"epic": epic, "direction": direction.upper(), "size": volume,
                "orderType": "MARKET", "guaranteedStop": False, "forceOpen": force_open}
        if stop_loss is not None:
            body["stopLevel"] = stop_loss
        if take_profit is not None:
            body["profitLevel"] = take_profit
        if reference:
            body["reference"] = reference
        try:
            r = self._request("POST", f"{self.base_url}/api/v1/positions",
                                   headers=self._auth_headers(), json=body)
            if r is not None and r.ok:
                self._last_order_error = ""
                return r.json()
            self._last_order_error = f"HTTP {r.status_code}: {r.text[:500]}" if r is not None else "Request returned None"
        except Exception as exc:
            self._last_order_error = f"{type(exc).__name__}: {exc}"
        return None

    def _get_confirm(self, deal_ref: str) -> Optional[Dict]:
        if not deal_ref:
            return None
        try:
            r = self._request("GET", f"{self.base_url}/api/v1/confirms/{deal_ref}", headers=self._auth_headers())
            if r is not None and r.ok:
                data = r.json()
                if isinstance(data, dict) and "errorCode" not in data:
                    return data
        except Exception:
            pass
        return None

    def _extract_open_tickets_from_confirm(self, confirm: Dict, symbol: str, existing_bare: set) -> List[str]:
        tickets: List[str] = []
        for ad in confirm.get("affectedDeals") or []:
            if not isinstance(ad, dict):
                continue
            st = str(ad.get("status") or "OPENED").upper()
            did = str(ad.get("dealId") or "").strip()
            if did and st in ("OPENED", "OPEN"):
                b = self._bare_ticket(did)
                if b and b not in tickets:
                    tickets.append(b)
        top_deal = str(confirm.get("dealId") or "").strip()
        if not tickets and top_deal and not top_deal.lower().startswith("o_"):
            b = self._bare_ticket(top_deal)
            if b and b not in tickets:
                tickets.append(b)
        if tickets:
            fresh = self.get_positions(symbol=symbol, force_refresh=True)
            if fresh is not None:
                live_bare = {self._bare_ticket(p.get("ticket")) for p in fresh}
                confirmed_live = [t for t in tickets if t in live_bare]
                if confirmed_live:
                    return confirmed_live
            return tickets
        # Narrow fallback: only brand-new positions on this epic absent from the
        # pre-POST snapshot AND matching the confirmed fill level — never adopt a
        # pre-existing manual/other-bot position.
        fresh = self.get_positions(symbol=symbol, force_refresh=True)
        if not fresh:
            return []
        level = float(confirm.get("level") or 0)
        now_utc = datetime.utcnow()
        for p in fresh:
            b = self._bare_ticket(p.get("ticket"))
            if not b or b in existing_bare or b in tickets:
                continue
            pt = p.get("time")
            if isinstance(pt, datetime):
                age_s = (now_utc - (pt.replace(tzinfo=None) if pt.tzinfo else pt)).total_seconds()
                if age_s > 120 or age_s < -60:
                    continue
            p_open = float(p.get("price_open") or 0)
            if level > 0 and p_open > 0 and abs(p_open - level) > max(0.003 * level, 0.5):
                continue
            tickets.append(b)
        return tickets

    async def open_position(self, symbol: str, direction: str, volume: float,
                            price: Optional[float] = None,
                            stop_loss: Optional[float] = None,
                            take_profit: Optional[float] = None,
                            comment: str = "",
                            magic: int = 0,
                            slippage: int = 30) -> Optional[str]:
        epic = self._resolve_epic(symbol)
        reference = str(magic) + ":" + comment if comment else str(magic)
        magic_eff = magic if magic else getattr(cfg, "MAGIC_NUMBER", 0)
        positions = self.get_positions(magic=magic_eff, symbol=symbol) or []
        for p in positions:
            p_epic = self._resolve_epic(p.get("epic") or p.get("symbol", ""))
            if p_epic != epic:
                continue
            p_dir = p.get("type", "")
            if p_dir and direction and p_dir != direction.upper():
                self._last_order_error = (
                    f"Opposing position exists ({p_dir}) for {epic} "
                    f"cannot open {direction.upper()}"
                )
                return None
        pre_all = self.get_positions(symbol=symbol, force_refresh=True)
        if pre_all is None:
            self._last_order_error = "Could not verify broker positions before entry"
            return None
        existing_bare = {self._bare_ticket(p.get("ticket")) for p in pre_all if p.get("ticket")}
        result = await self._open_position_raw(epic, direction, volume, stop_loss, take_profit, reference=reference)
        if result is None:
            return None
        deal_ref = str(result.get("dealReference") or "").strip()
        if not deal_ref:
            self._last_order_error = "Order response missing dealReference"
            return None
        deadline = time.monotonic() + 8.0
        last_confirm: Optional[Dict] = None
        while time.monotonic() < deadline:
            confirm = self._get_confirm(deal_ref)
            if confirm is not None:
                last_confirm = confirm
                ds = str(confirm.get("dealStatus") or "").upper()
                st = str(confirm.get("status") or "").upper()
                if ds == "REJECTED" or st in ("REJECTED", "CANCELLED"):
                    reason = confirm.get("reason") or confirm.get("errorCode") or str(confirm)[:200]
                    self._last_order_error = f"Order rejected: {reason}"
                    logger.warning("Open position rejected for %s: %s", symbol, reason)
                    return None
                if ds == "ACCEPTED" or st in ("OPEN", "OPENED"):
                    tickets = self._extract_open_tickets_from_confirm(confirm, symbol, existing_bare)
                    if tickets:
                        self.register_owned_tickets(tickets)
                        with self._lock:
                            self._pos_cache_ts = 0.0
                            for t in tickets:
                                self._last_open_fills[t] = {
                                    "level": float(confirm.get("level") or 0),
                                    "time": datetime.utcnow().isoformat(),
                                    "confirm": confirm,
                                }
                        return str(tickets[0])
            await asyncio.sleep(0.25)
        self._last_order_error = f"Order submitted but position not confirmed (dealReference={deal_ref})"
        logger.warning("Open confirm timed out for %s ref=%s last=%s", symbol, deal_ref, last_confirm)
        return None

    def _position_still_open(self, ticket: str) -> Optional[bool]:
        snapshot = self.get_positions(symbol=None, force_refresh=True)
        if snapshot is None:
            return None
        bare = self._bare_ticket(ticket)
        return any(self._bare_ticket(p.get("ticket")) == bare for p in snapshot)

    def close_position_detailed(self, ticket) -> Optional[Dict]:
        if isinstance(ticket, dict):
            raw_t = ticket.get("ticket") or ticket.get("deal_id") or ticket.get("dealId")
        else:
            raw_t = ticket
        ticket_str = self._bare_ticket(raw_t)
        if not ticket_str:
            return None
        if not self._ensure_session():
            return None
        try:
            r = self._request("DELETE", f"{self.base_url}/api/v1/positions/{ticket_str}",
                                     headers=self._auth_headers())
        except Exception as exc:
            self._last_order_error = f"{type(exc).__name__}: {exc}"
            return None
        now_iso = datetime.utcnow().isoformat()
        if r is None or not r.ok:
            still_open = self._position_still_open(ticket_str)
            if still_open is False:
                with self._lock:
                    self._pos_cache_ts = 0.0
                return {
                    "ticket": ticket_str,
                    "price_exit": 0.0,
                    "profit": None,
                    "closed_at": now_iso,
                    "broker_confirmed": False,
                    "exit_confirmed": True,
                    "close_reason_hint": "external_close",
                }
            self._last_order_error = f"HTTP {r.status_code}: {r.text[:300]}" if r is not None else "Close request returned None"
            logger.warning("Close DELETE failed for %s: %s", ticket_str, self._last_order_error)
            return None
        try:
            deal_ref = str((r.json() or {}).get("dealReference") or "").strip()
        except Exception:
            deal_ref = ""
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and deal_ref:
            confirm = self._get_confirm(deal_ref)
            if confirm is not None:
                ds = str(confirm.get("dealStatus") or "").upper()
                st = str(confirm.get("status") or "").upper()
                if ds == "REJECTED" or st == "REJECTED":
                    reason = confirm.get("reason") or confirm.get("errorCode") or str(confirm)[:200]
                    self._last_order_error = f"Close rejected: {reason}"
                    logger.warning("Close rejected for %s: %s", ticket_str, reason)
                    return None
                if ds == "ACCEPTED" and st != "OPEN":
                    level = float(confirm["level"]) if confirm.get("level") is not None else 0.0
                    profit = float(confirm["profit"]) if confirm.get("profit") is not None else None
                    dt_closed = self._parse_broker_dt(confirm.get("date")) or datetime.utcnow()
                    with self._lock:
                        self._pos_cache_ts = 0.0
                    out = {
                        "ticket": ticket_str,
                        "price_exit": level,
                        "price_close": level,
                        "profit": profit,
                        "closed_at": dt_closed.isoformat(),
                        "broker_confirmed": True,
                        "exit_confirmed": True,
                        "close_reason_hint": str(confirm.get("reason") or ""),
                        "deal_reference": deal_ref,
                    }
                    if profit is not None:
                        out["realized_profit"] = profit
                    return out
            time.sleep(0.25)
        # Confirm never arrived — only trust closure if broker positions prove the ticket is gone.
        still_open = self._position_still_open(ticket_str)
        if still_open is False:
            with self._lock:
                self._pos_cache_ts = 0.0
            return {
                "ticket": ticket_str,
                "price_exit": 0.0,
                "profit": None,
                "closed_at": datetime.utcnow().isoformat(),
                "broker_confirmed": False,
                "exit_confirmed": True,
                "close_reason_hint": "closed_verified_absent",
            }
        self._last_order_error = f"Close not confirmed within timeout for {ticket_str}"
        return None

    def close_position(self, ticket) -> bool:
        return self.close_position_detailed(ticket) is not None

    def get_closed_trade_from_broker(self, ticket, symbol: Optional[str] = None,
                                     since_iso: Optional[str] = None,
                                     entry_price: Optional[float] = None,
                                     direction: Optional[str] = None) -> Optional[Dict]:
        """Read-only broker reconciliation for a closed position dealId.

        Uses /history/activity (detailed) for exit price/time/reason and
        /history/transactions (TRADE) for exact realized PnL when available.
        """
        if not self._ensure_session():
            return None
        bare = self._bare_ticket(ticket)
        if not bare:
            return None
        now_dt = datetime.utcnow() + timedelta(seconds=5)
        opened_dt = self._parse_broker_dt(since_iso)
        start_dt = (opened_dt - timedelta(minutes=30)) if opened_dt else (now_dt - timedelta(hours=23))
        if start_dt < now_dt - timedelta(days=5):
            start_dt = now_dt - timedelta(days=5)
        chunks = []
        cur_start = start_dt
        while cur_start < now_dt and len(chunks) < 6:
            cur_end = min(cur_start + timedelta(hours=23, minutes=30), now_dt)
            chunks.append((cur_start, cur_end))
            cur_start = cur_end
        chunks.reverse()  # most recent window first
        dir_hint = str(direction or "").upper()
        dir_sign = 1 if dir_hint == "BUY" else (-1 if dir_hint == "SELL" else 0)
        for cs, ce in chunks:
            params = {
                "from": cs.strftime("%Y-%m-%dT%H:%M:%S"),
                "to": ce.strftime("%Y-%m-%dT%H:%M:%S"),
                "detailed": "true",
                "dealId": bare,
            }
            try:
                r = self._request("GET", f"{self.base_url}/api/v1/history/activity",
                                  params=params, headers=self._auth_headers())
            except Exception:
                r = None
            if r is None or not r.ok:
                continue
            try:
                activities = (r.json() or {}).get("activities", []) or []
            except Exception:
                continue
            candidates = []
            for act in activities:
                if not isinstance(act, dict):
                    continue
                if str(act.get("type") or "") != "POSITION" or str(act.get("status") or "") != "ACCEPTED":
                    continue
                act_bare = self._bare_ticket(act.get("dealId"))
                details = act.get("details") if isinstance(act.get("details"), dict) else {}
                ref = str(details.get("dealReference") or "")
                ref_bare = self._bare_ticket(ref) if ref else ""
                if act_bare != bare and ref_bare != bare:
                    continue
                try:
                    lvl = float(details.get("level") or 0)
                except (TypeError, ValueError):
                    lvl = 0.0
                if lvl <= 0:
                    continue
                src = str(act.get("source") or "").upper()
                det_dir = str(details.get("direction") or "").upper()
                is_close = src in ("TP", "SL", "CLOSE_OUT", "STOP_OUT", "TRAILING_STOP", "SYSTEM_CLOSE")
                if not is_close and dir_hint in ("BUY", "SELL") and det_dir in ("BUY", "SELL") and det_dir != dir_hint:
                    is_close = True
                if not is_close:
                    continue
                dt_act = self._parse_broker_dt(act.get("dateUTC") or act.get("date")) or datetime.utcnow()
                candidates.append((dt_act, src, det_dir, lvl, details, act))
            if not candidates:
                continue
            candidates.sort(key=lambda x: x[0], reverse=True)
            dt_close, src, det_dir, exit_px, details, act = candidates[0]
            closed_iso = dt_close.isoformat()
            reason_map = {
                "TP": "take_profit", "SL": "stop_loss", "CLOSE_OUT": "close_out",
                "STOP_OUT": "stop_out", "TRAILING_STOP": "trail",
            }
            close_reason = reason_map.get(src, "closed")
            profit_val = None
            if details.get("profit") is not None:
                try:
                    profit_val = round(float(details.get("profit")), 2)
                except (TypeError, ValueError):
                    profit_val = None
            if profit_val is None:
                tx_from = max(start_dt, dt_close - timedelta(minutes=15))
                tx_to = min(now_dt, dt_close + timedelta(minutes=60))
                try:
                    tr = self._request("GET", f"{self.base_url}/api/v1/history/transactions",
                                       params={"from": tx_from.strftime("%Y-%m-%dT%H:%M:%S"),
                                               "to": tx_to.strftime("%Y-%m-%dT%H:%M:%S"),
                                               "type": "TRADE"},
                                       headers=self._auth_headers())
                except Exception:
                    tr = None
                if tr is not None and tr.ok:
                    try:
                        txs = (tr.json() or {}).get("transactions", []) or []
                    except Exception:
                        txs = []
                    matches = []
                    for tx in txs:
                        if not isinstance(tx, dict):
                            continue
                        if str(tx.get("transactionType") or "") != "TRADE":
                            continue
                        note = str(tx.get("note") or "").lower()
                        if note and "close" not in note:
                            continue
                        tx_ref = str(tx.get("reference") or "").strip()
                        tx_deal = self._bare_ticket(tx.get("dealId")) if tx.get("dealId") else ""
                        ref_match = (
                            tx_deal == bare
                            or tx_ref == bare
                            or tx_ref == f"p_{bare}"
                            or (tx_ref and tx_ref.lower().endswith(bare.lower()) and not tx_ref.lower().startswith("o_"))
                        )
                        if ref_match:
                            matches.append(tx)
                    if matches:
                        total = 0.0
                        counted = 0
                        for tx in matches:
                            try:
                                sv = float(str(tx.get("size")).replace(",", ""))
                            except (TypeError, ValueError):
                                continue
                            if dir_sign != 0 and entry_price:
                                try:
                                    ep = float(entry_price)
                                    pnl_sign = 1 if (exit_px - ep) * dir_sign >= 0 else -1
                                    sv = pnl_sign * abs(sv)
                                except (TypeError, ValueError):
                                    pass
                            total += sv
                            counted += 1
                        if counted > 0:
                            profit_val = round(total, 2)
            return {
                "ticket": bare,
                "exit_price": exit_px,
                "closed_at": closed_iso,
                "close_reason": close_reason,
                "source": src,
                "direction": det_dir,
                "profit": profit_val,
                "exit_confirmed": True,
            }
        return None

    def get_tick(self, symbol: str) -> Optional[Dict]:
        info = self.get_symbol_info(symbol)
        if info is None:
            return None
        return {
            "bid": info.get("bid", 0),
            "ask": info.get("ask", 0),
            "time": datetime.now(),
        }

    def modify_position(self, deal_id: str, stop_loss: Optional[float] = None,
                        take_profit: Optional[float] = None) -> bool:
        if not self._ensure_session():
            return False
        body = {}
        if stop_loss is not None:
            body["stopLevel"] = stop_loss
        if take_profit is not None:
            body["profitLevel"] = take_profit
        if not body:
            return False
        try:
            r = self._request("PUT", f"{self.base_url}/api/v1/positions/{deal_id}",
                                  headers=self._auth_headers(), json=body)
            return r is not None and r.ok
        except Exception:
            return False
