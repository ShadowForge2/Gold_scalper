from collections import deque
import asyncio
import hashlib
import json
import os
import re
import time
import uuid
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional

from fastapi import FastAPI, Header, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, field_validator
import uvicorn

from app.bot import Bot
from app.bot_pool import BotPool, account_key, billing_identifier
from app.auth_failures import (
    clear_auth_failures,
    is_auth_dropped,
    record_auth_failure,
)
from app.subscription import (
    ensure_device, get_device,
    add_account, remove_account, restore_device_by_capital_id,
    set_account_active, get_active_accounts, get_account_by_identifier,
    get_account_by_client_id, update_credentials_by_client_id, delete_device_account,
    generate_account_id, _invalidate_device_cache,
    start_trial, get_subscription,
    can_start_live, initialize_payment, verify_payment,
    verify_paystack_webhook, process_paystack_webhook,
    get_notifications, get_unread_notification_count,
    mark_notification_read, mark_all_notifications_read,
    create_notification,
)
from app import database as db_mod
from app.capital_client import CapitalClient
from app import email_service
from app import funding
from app import identity
import config as cfg



import logging
logger = logging.getLogger("GoldScalper")

_APP_BOT_POOL = None
_GENERIC_EXIT_REASONS = {"", "closed", "position_closed", "external_close", "grace_timeout", "engine_missing", "broker_closed", "closed_verified_absent"}

INVALID_CREDENTIALS_MESSAGE = "Invalid credentials. Update your API key and password."
RESTORE_INVALID_CREDENTIALS_MESSAGE = "Account restore failed: invalid credentials. Consider changing your API key."
BOT_START_ERROR_MESSAGE = "Bot could not be started. Please try again."
AUTH_ERROR_MARKERS = ("auth", "credential", "login", "unauthorized", "forbidden")

class AddAccountRequest(BaseModel):
    api_key: str
    identifier: str
    password: str
    demo: bool = True

    @field_validator("api_key", "identifier", "password")
    @classmethod
    def _strip_whitespace(cls, v: str) -> str:
        return (v or "").strip()

    @field_validator("api_key")
    @classmethod
    def _validate_api_key(cls, v: str) -> str:
        if len(v) < 8:
            raise ValueError("API key is too short — it looks incomplete.")
        if any(ch.isspace() for ch in v):
            raise ValueError("API key must not contain spaces.")
        return v

    @field_validator("identifier")
    @classmethod
    def _validate_identifier(cls, v: str) -> str:
        if not re.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", v):
            raise ValueError("Identifier must be a valid email address.")
        return v.lower()

    @field_validator("password")
    @classmethod
    def _validate_password(cls, v: str) -> str:
        if len(v) < 4:
            raise ValueError("Password is too short.")
        return v

class SwitchModeRequest(BaseModel):
    demo: bool
    identifier: Optional[str] = None


class VerifyCredentialsRequest(BaseModel):
    api_key: str
    identifier: str
    password: str
    demo: bool = True

class PaystackInitRequest(BaseModel):
    email: str
    channels: Optional[List[str]] = None


class EmailPrefsRequest(BaseModel):
    allow_email: bool = False
    allow_push: bool = True
    allow_marketing: bool = False
    send_welcome: bool = False


def sanitize_account(acct: Dict) -> Dict:
    clean = dict(acct)
    clean["api_key"] = "****"
    clean["password"] = "****"
    return clean


def _norm_ts(val) -> str:
    if val is None or val == "":
        return ""
    if isinstance(val, datetime):
        dt = val
    else:
        s = str(val).strip()
        if s.endswith(("Z", "z")):
            s = s[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(s)
        except ValueError:
            dt = None
            for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y/%m/%d %H:%M:%S"):
                try:
                    dt = datetime.strptime(s[:19], fmt)
                    break
                except ValueError:
                    continue
            if dt is None:
                return str(val)
    if dt.tzinfo is not None:
        dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
    return dt.isoformat()


def _pick_account(dev: Optional[Dict], identifier: str = None, prefer_demo: Optional[bool] = None) -> Optional[Dict]:
    accts = (dev or {}).get("accounts") or []
    if not accts:
        return None
    ident = (identifier or "").strip().lower()
    if ident:
        for a in accts:
            if str(a.get("identifier", "")).strip().lower() == ident:
                return a
    if prefer_demo is not None:
        for a in accts:
            if bool(a.get("demo", True)) == bool(prefer_demo):
                return a
        for a in accts:
            if a.get("active"):
                return a
        return accts[0]
    pool = _APP_BOT_POOL
    if pool is not None:
        for a in accts:
            try:
                if pool.is_running(_acct_key(a)):
                    return a
            except Exception:
                continue
    for a in accts:
        if a.get("active"):
            return a
    return accts[0]


def _acct_key(acct: Optional[Dict]) -> str:
    if not acct:
        return "unknown"
    return account_key(str(acct.get("identifier") or ""), bool(acct.get("demo", True)))


def _dedup_closed_by_ticket(items):
    by_ticket: Dict[str, Dict] = {}
    for raw in items or []:
        if not isinstance(raw, dict):
            continue
        t = dict(raw)
        tid_raw = str(t.get("ticket") or "").strip()
        if not tid_raw or tid_raw.lower() in ("none", "null", "0"):
            continue
        tid = tid_raw[2:] if tid_raw[:2].lower() == "p_" else tid_raw
        closed_iso = _norm_ts(t.get("closed_at") or t.get("exit_time"))
        opened_iso = _norm_ts(t.get("entry_time") or t.get("opened_at"))
        est = bool(t.get("estimated", False))
        it_prof = float(t.get("profit") if t.get("profit") is not None else (t.get("pnl") or 0) or 0)
        it_exit = float(t.get("exit_price") or 0)
        it_entry = float(t.get("entry_price") or 0)
        it_vol = float(t.get("volume") if t.get("volume") is not None else (t.get("lot") or 0) or 0)
        direction = str(t.get("direction") or t.get("type") or "").upper()
        sym = str(t.get("_symbol_code") or t.get("symbol") or "")
        reason = str(t.get("exit_reason") or "")

        norm = {
            "ticket": tid,
            "type": direction or "BUY",
            "direction": direction or "BUY",
            "volume": it_vol,
            "entry_price": it_entry,
            "exit_price": it_exit,
            "profit": it_prof,
            "swap": float(t.get("swap") or 0),
            "symbol": sym,
            "closed_at": closed_iso,
            "entry_time": opened_iso,
            "opened_at": opened_iso,
            "exit_time": closed_iso,
            "exit_reason": reason,
            "score": float(t.get("score") or 0),
            "balance": float(t.get("balance") or 0),
            "estimated": est,
            "_exit_conf": not est,
        }
        prev = by_ticket.get(tid)
        if prev is None:
            by_ticket[tid] = norm
            continue
        if norm["volume"]:
            prev["volume"] = norm["volume"]
        if norm["entry_price"]:
            prev["entry_price"] = norm["entry_price"]
        if norm["opened_at"]:
            prev["opened_at"] = norm["opened_at"]
            prev["entry_time"] = norm["opened_at"]
        if norm["symbol"]:
            prev["symbol"] = norm["symbol"]
        if norm["direction"]:
            prev["direction"] = norm["direction"]
            prev["type"] = norm["direction"]
        if norm["balance"]:
            prev["balance"] = norm["balance"]
        if norm["score"]:
            prev["score"] = norm["score"]
        if norm["exit_price"] and (not est or not prev.get("exit_price") or prev.get("estimated", True)):
            prev["exit_price"] = norm["exit_price"]
        if not est:
            prev["profit"] = norm["profit"]
            prev["estimated"] = False
        elif prev.get("estimated", True):
            prev["profit"] = norm["profit"]
        old_r = str(prev.get("exit_reason") or "").strip()
        new_r = reason.strip()
        if new_r and (not old_r or (old_r.lower() in _GENERIC_EXIT_REASONS and new_r.lower() not in _GENERIC_EXIT_REASONS)):
            prev["exit_reason"] = new_r
        if norm["closed_at"] and (not prev.get("closed_at") or (norm["_exit_conf"] and not prev.get("_exit_conf"))):
            prev["closed_at"] = norm["closed_at"]
            prev["exit_time"] = norm["closed_at"]
        if norm["_exit_conf"]:
            prev["_exit_conf"] = True
    out = list(by_ticket.values())
    for r in out:
        r.pop("_exit_conf", None)
    return out


def _clear_mode_session(ident: str, demo: bool) -> None:
    if _APP_BOT_POOL is not None:
        _APP_BOT_POOL.clear_session(account_key(ident, demo))


def _validate_capital_credentials(api_key: str, ident: str, password: str, demo: bool):
    import requests
    base = ("https://demo-api-capital.backend-capital.com" if demo
            else "https://api-capital.backend-capital.com")
    headers = {"X-CAP-API-KEY": api_key, "Content-Type": "application/json"}
    body = {"identifier": ident, "password": password, "encryptedPassword": False}
    r = requests.post(f"{base}/api/v1/session", headers=headers, json=body, timeout=8)
    if not r.ok:
        msg = ""
        code = ""
        try:
            payload = r.json() if r.content else {}
            code = str(payload.get("errorCode") or "").strip().lower()
            msg = str(payload.get("error") or payload.get("message") or "").strip()
        except Exception:
            msg = (r.text or "").strip()[:200]
        if code in {"error.invalid.api.key", "error.invalid.details", "error.null.api.key"}:
            return False, INVALID_CREDENTIALS_MESSAGE, None
        if code == "error.security.api-key-disabled":
            return False, "Capital.com API key is disabled. Enable it in Capital.com settings and try again.", None
        if code == "error.security.api-key-invalid":
            return False, INVALID_CREDENTIALS_MESSAGE, None
        if r.status_code in (401, 403):
            return False, INVALID_CREDENTIALS_MESSAGE, None
        detail = code or (msg[:80] if msg else f"HTTP {r.status_code}")
        return False, f"Capital.com could not validate these credentials. Please try again. ({detail})", None
    cst = r.headers.get("CST")
    token = r.headers.get("X-SECURITY-TOKEN")
    payload = r.json() if r.content else {}
    cid = str(payload.get("clientId") or "").strip() or None
    if not cid and cst and token:
        try:
            rs = requests.get(
                f"{base}/api/v1/session",
                headers={"CST": cst, "X-SECURITY-TOKEN": token},
                timeout=8,
            )
            if rs.ok:
                sd = rs.json() or {}
                cid = str(sd.get("clientId") or "").strip() or None
            if not cid:
                ra = requests.get(
                    f"{base}/api/v1/accounts",
                    headers={"CST": cst, "X-SECURITY-TOKEN": token},
                    timeout=8,
                )
                if ra.ok:
                    ad = ra.json() or {}
                    if isinstance(ad, list):
                        ad = ad[0] if ad else {}
                    cid = str(ad.get("clientId") or "").strip() or None
        except Exception:
            pass
    return True, "", cid


_live_notice_sent: Dict[str, str] = {}


async def _push_live_subscription_notice(ident: str, sub: Dict) -> None:
    if bot_pool is None or not ident:
        return
    bot_key = account_key(ident, False)
    key = "trial" if sub.get("trial_active") else ("subscription" if sub.get("subscribed") else "due")
    if sub.get("due_amount", 0) > 0 and not sub.get("can_trade", True):
        key = "payment_due"
    signature = f"{key}|{sub.get('days_remaining', 0)}|{round(sub.get('due_amount', 0) or 0, 2)}"
    if _live_notice_sent.get(ident) == signature:
        return
    _live_notice_sent[ident] = signature
    if key == "trial":
        dr = sub.get("days_remaining", 0)
        used = sub.get("trial_trade_days_used", 0)
        required = sub.get("trial_trade_days_required", 30)
        msg = f"Live trial active — {dr} day(s) left ({used}/{required} trading days)."
        bot_pool.add_log_once(bot_key, msg, "INFO")
        await create_notification(ident, "live_trial_active", "Live trial active", msg, {"mode": "live", "days_remaining": dr})
    elif key == "subscription":
        dr = sub.get("days_remaining", 0)
        msg = f"Subscription cycle active — {dr} day(s) left. 15% fee on net profit."
        bot_pool.add_log_once(bot_key, msg, "INFO")
        await create_notification(ident, "subscription_active", "Subscription active", msg, {"mode": "live", "days_remaining": dr})
    elif key == "payment_due":
        due = sub.get("due_amount", 0) or 0
        msg = f"Payment due: ${due:.2f}. Settle on the Subscription page to resume trading."
        bot_pool.add_log_once(bot_key, msg, "WARNING")
        await create_notification(ident, "billing_payment_due", "Payment due", msg, {"mode": "live", "amount_due": due})


# ── Polling rate limiter ──────────────────────────────────────────────
# Per-device sliding window limiter for high-frequency polling endpoints.
# Returns the last cached response silently when exceeded — never shows
# an error to the user.
_POLL_WINDOW_SECONDS = int(os.environ.get("POLL_WINDOW_SECONDS", "10"))
_POLL_MAX_REQUESTS = int(os.environ.get("POLL_MAX_REQUESTS", "30"))
_SESSION_CACHE_TTL = float(os.environ.get("SESSION_CACHE_TTL_SECONDS", "86400"))
_SESSION_CACHE_MAX = int(os.environ.get("SESSION_CACHE_MAX_ENTRIES", "2000"))
_poll_windows: Dict[str, deque] = {}
_poll_cache: Dict[str, dict] = {}
_poll_ts: Dict[str, float] = {}
_POLL_LOCK = asyncio.Lock()


def _poll_rate_key(request: Request, device_id: str) -> str:
    ip = request.client.host if request.client else "unknown"
    return f"{device_id or 'unknown'}|{ip}|{request.url.path}|{request.url.query}"


def _invalidate_poll_cache(device_id: str) -> None:
    prefix = f"{device_id or 'unknown'}|"
    for key in [k for k in _poll_cache if k.startswith(prefix)]:
        _poll_cache.pop(key, None)
        _poll_ts.pop(key, None)
        _poll_windows.pop(key, None)


_poll_counter: int = 0


async def _poll_check(request: Request, device_id: str) -> Optional[dict]:
    """Return cached response if rate-limited, or None if request is allowed."""
    global _poll_counter
    key = _poll_rate_key(request, device_id)
    now = time.time()
    async with _POLL_LOCK:
        _poll_counter += 1
        if _poll_counter % 500 == 0:
            _poll_prune(now)
        window = _poll_windows.get(key)
        if window is None:
            window = deque()
            _poll_windows[key] = window
        # drop timestamps outside window
        while window and window[0] < now - _POLL_WINDOW_SECONDS:
            window.popleft()
        if len(window) >= _POLL_MAX_REQUESTS:
            ts = _poll_ts.get(key, 0)
            if now - ts > _SESSION_CACHE_TTL:
                _poll_cache.pop(key, None)
                _poll_ts.pop(key, None)
                window.clear()
                return None
            return _poll_cache.get(key)
        window.append(now)
        return None


def _poll_store(key: str, response: dict) -> None:
    """Cache a short-lived response for silent rate-limit delivery."""
    _poll_cache[key] = response
    _poll_ts[key] = time.time()
    if len(_poll_cache) > _SESSION_CACHE_MAX:
        oldest = sorted(_poll_ts, key=_poll_ts.get)[: len(_poll_cache) - _SESSION_CACHE_MAX]
        for k in oldest:
            _poll_cache.pop(k, None)
            _poll_ts.pop(k, None)
            _poll_windows.pop(k, None)


def _poll_prune(now: float = 0.0) -> None:
    """Drop stale entries to bound memory (called opportunistically)."""
    now = now or time.time()
    stale_windows = [k for k, v in _poll_windows.items() if not v or v[-1] < now - 300]
    for k in stale_windows:
        _poll_windows.pop(k, None)
    stale_cache = [k for k, ts in _poll_ts.items() if now - ts > _SESSION_CACHE_TTL]
    for k in stale_cache:
        _poll_cache.pop(k, None)
        _poll_ts.pop(k, None)
        _poll_windows.pop(k, None)


def _fire_async(coro):
    """Fire a background coroutine on the running loop (best-effort)."""
    try:
        asyncio.get_running_loop().create_task(coro)
    except RuntimeError:
        pass


def create_app(bot: Bot, bot_pool: Optional[BotPool] = None, db_check=None) -> FastAPI:
    global _APP_BOT_POOL
    if bot_pool is not None:
        _APP_BOT_POOL = bot_pool
    app = FastAPI(title="Gold Scalper", version="2.0.0")

    @app.exception_handler(Exception)
    async def _unhandled_exception(request: Request, exc: Exception):
        if isinstance(exc, (asyncio.TimeoutError, TimeoutError)):
            logger.warning("Request timeout on %s: %s", request.url.path, type(exc).__name__)
            return JSONResponse(status_code=503, content={
                "error": "Service temporarily busy. Please try again.",
            })
        logger.exception("Unhandled error on %s", request.url.path)
        return JSONResponse(status_code=503, content={
            "error": "Service temporarily unavailable. Please try again.",
        })

    origins = [
        "http://localhost:8080", "http://127.0.0.1:8080",
        "http://localhost:8081", "http://127.0.0.1:8081",
        "http://localhost:8082", "http://127.0.0.1:8082",
        "http://localhost:9090", "http://127.0.0.1:9090",
        "http://localhost:9091", "http://127.0.0.1:9091",
        "http://localhost:9092", "http://127.0.0.1:9092",
        "https://quantorafx-scalping-machine.onrender.com",
        "https://gold-scalper-22xr.onrender.com",
        "https://gold-scalper-qyhg.onrender.com",
        "https://gold-scalper.onrender.com",
    ]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_origin_regex=r"https://.*",
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    _public_write_paths = {
        "/api/payment/paystack/webhook",
    }
    _public_read_prefixes = ("/health", "/static")
    _public_read_exact = {"/", "/api/config", "/api/deploy/check"}
    _app_key_digests = {
        "43f77a45e01c61a05a01e4f640586bce1a5a5258cfd9ddae0d5e5ddee8f456d2",
    }

    @app.middleware("http")
    async def require_app_key(request: Request, call_next):
        path = request.url.path.rstrip("/") or "/"
        method = request.method.upper()
        if method in ("GET", "HEAD", "OPTIONS"):
            if path in _public_read_exact or path.startswith(_public_read_prefixes):
                return await call_next(request)
        if method == "OPTIONS":
            return await call_next(request)
        if path in _public_write_paths:
            return await call_next(request)
        provided = request.headers.get("X-App-Key") or ""
        if not provided:
            auth = request.headers.get("Authorization", "")
            if auth.lower().startswith("bearer "):
                provided = auth[7:].strip()
        if not cfg.APP_API_KEY and not provided:
            return JSONResponse(status_code=503, content={"error": "Server auth not configured"})
        digest = hashlib.sha256(provided.encode("utf-8")).hexdigest() if provided else ""
        if provided != cfg.APP_API_KEY and digest not in _app_key_digests:
            return JSONResponse(status_code=401, content={"error": "Unauthorized"})
        return await call_next(request)


    _static_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
    if os.path.isdir(_static_dir):
        app.mount("/static", StaticFiles(directory=_static_dir), name="static")

    def _db_ok() -> bool:
        return db_check() if db_check else True

    @app.get("/")
    async def root():
        return {"service": "Gold Scalper", "status": "running"}

    @app.get("/api/config")
    async def get_config():
        """Read-only dump of the env-resolved values the running process loaded.
        Lets us confirm no stale Render dashboard override beats the repo
        defaults for pull params / blacklist / broker mode. No secrets."""
        symbols = list(getattr(cfg, "SYMBOLS", []))
        pull_params = {}
        for sym in symbols:
            pp = (getattr(cfg, "SYMBOL_PULL_PARAMS", {}) or {}).get(sym, {}) or {}
            pull_params[sym] = {
                "pull_r": pp.get("pull_r"),
                "trail_r": pp.get("trail_r"),
                "max_hold": pp.get("max_hold"),
                "round_trip": pp.get("round_trip"),
            }
        return {
            "broker": getattr(cfg, "BROKER", None),
            "demo": bool(getattr(cfg, "CAPITAL_DEMO", False)),
            "symbols": symbols,
            "blacklist": sorted(
                str(s).strip().upper() for s in (getattr(cfg, "BLACKLIST_SYMBOLS", []) or []) if str(s).strip()
            ),
            "pull_enabled": {
                sym: bool((getattr(cfg, "PULL_ENGINE_ENABLED", {}) or {}).get(sym, False))
                for sym in symbols
            },
            "pull_params": pull_params,
            "pull_auto_tune_enabled": bool(getattr(cfg, "PULL_AUTO_TUNE_ENABLED", True)),
            "clid_follow_trail_enabled": {
                sym: bool((getattr(cfg, "CLID_FOLLOW_TRAIL_ENABLED", {}) or {}).get(sym, False))
                for sym in symbols
            },
            "clid_follow_trail_params": getattr(cfg, "CLID_FOLLOW_TRAIL_PARAMS", {}),
        }

    @app.api_route("/health", methods=["GET", "HEAD"])
    async def health():
        connected = bot.client is not None and bot.client.is_connected()
        from app import database as _db_mod
        db_connected = _db_ok()
        db_type = "disconnected"
        db_host = ""
        db_accounts = -1
        if db_connected:
            try:
                url = str(getattr(_db_mod.database, "url", ""))
                db_type = "postgresql" if "postgres" in url else "sqlite"
                from urllib.parse import urlsplit
                db_host = urlsplit(url).hostname or ""
                db_accounts = await asyncio.wait_for(
                    _db_mod.fetch_val("SELECT COUNT(*) FROM accounts"), timeout=8
                )
            except Exception:
                db_type = "unknown"
        db_error = "" if db_connected else getattr(_db_mod, "LAST_DB_ERROR", "")
        failover = getattr(bot, "_failover", None)
        failover_info = None
        if failover is not None:
            primary_alive = True
            try:
                primary_alive = await asyncio.wait_for(
                    failover.check_primary_alive(), timeout=5
                )
            except Exception:
                pass
            failover_info = {**failover.status(), "primary_alive": primary_alive}
        return {
            "status": "healthy",
            "state": bot.state,
            "connected": connected,
            "db_connected": db_connected,
            "db_type": db_type,
            "db_env_present": bool(getattr(_db_mod, "DB_ENV_PRESENT", False)),
            "db_host": db_host,
            "db_accounts": db_accounts,
            "db_error": db_error,
            "broker": cfg.BROKER,
            "symbol": bot.symbol,
            "failover": failover_info,
        }

    @app.get("/api/account")
    async def get_account():
        if bot.client is None:
            return JSONResponse(status_code=503, content={"error": "Client not initialized"})
        info = bot.client.get_account_info()
        if info is None:
            return JSONResponse(status_code=503, content={"error": "Account not connected"})
        return info

    @app.get("/api/state")
    async def get_state():
        return bot.get_state_summary()

    @app.get("/api/positions")
    async def get_positions():
        bot.position_manager.refresh()
        return bot.position_manager.summary()

    @app.post("/api/bot/start")
    async def start_bot():
        bot.start()
        return {"message": "Bot started", "state": bot.state}

    @app.post("/api/bot/stop")
    async def stop_bot():
        bot.stop()
        return {"message": "Bot stopped", "state": bot.state}

    @app.post("/api/trades/close_all")
    async def close_all():
        count = await bot.emergency_close()
        return {"message": f"Closed {count} position(s)", "closed_count": count}

    @app.post("/api/bot/settings")
    async def update_settings(settings: dict):
        bot.update_settings(settings)
        return {"message": "Settings updated", "settings": settings}

    @app.post("/api/bot/login")
    async def bot_login(data: dict):
        server = data.get("server", "")
        account = data.get("account", "")
        password = data.get("password", "")
        result = bot.login(server, account, password)
        if result["success"]:
            return {"message": "Login successful", "account": result["account"]}
        return JSONResponse(status_code=401, content={"error": result.get("error", "Login failed")})

    @app.get("/api/accounts")
    async def list_accounts():
        return {"accounts": bot.list_accounts()}

    @app.post("/api/accounts")
    async def mt_add_account(data: dict):
        label = data.get("label", "")
        server = data.get("server", "")
        account = data.get("account", "")
        password = data.get("password", "")
        result = bot.add_account(label, server, account, password)
        if result["success"]:
            return {"message": result["message"], "accounts": bot.list_accounts()}
        return JSONResponse(status_code=400, content=result)

    @app.delete("/api/accounts/{account_id}")
    async def mt_remove_account(account_id: str):
        result = bot.remove_account(account_id)
        if result["success"]:
            return {"message": result["message"], "accounts": bot.list_accounts()}
        return JSONResponse(status_code=404, content=result)

    def _no_db():
        return JSONResponse(status_code=503, content={"error": "Database not connected"})

    async def _restore_bot_after_payment(identifier: str):
        # Only auto-restart a bot that was stopped because its subscription
        # lapsed (account still marked active in the DB). A bot the user
        # stopped manually was deactivated (active=0) and must stay stopped.
        if not bot_pool:
            return
        acct = await get_account_by_identifier(identifier)
        if not acct or not acct.get("active"):
            return
        bot_key = _acct_key(acct)
        if bot_pool.is_running(bot_key):
            return
        result = await asyncio.to_thread(
            bot_pool.start,
            identifier=acct["identifier"],
            api_key=acct["api_key"],
            password=acct["password"],
            demo=bool(acct.get("demo", True)),
            skip_validation=True,
        )
        if result.get("success"):
            await set_account_active(identifier, True, demo=bool(acct.get("demo", True)))

    @app.post("/api/device/sync/ack")
    async def device_sync_ack(device_id: str = Header(None, alias="X-Device-Id")):
        _invalidate_poll_cache(device_id or "unknown")
        return {"ok": True}

    # ── Device-based Account Management ──────────────────────────
    @app.get("/api/device/accounts")
    async def device_list_accounts(device_id: str = Header(None, alias="X-Device-Id")):
        if not _db_ok():
            return _no_db()
        dev = await ensure_device(device_id or "unknown")
        return {"accounts": [sanitize_account(a) for a in dev.get("accounts", [])]}

    @app.get("/api/device/account/exists")
    async def device_account_exists(
        identifier: str = Query(...),
        device_id: str = Header(None, alias="X-Device-Id"),
    ):
        if not _db_ok():
            return _no_db()
        ident = (identifier or "").strip().lower()
        if not ident:
            return {"exists": False, "active": False, "credentials_dropped": False}
        acct = await get_account_by_identifier(ident)
        return {
            "exists": bool(acct),
            "active": bool(acct and acct.get("active")),
            "credentials_dropped": is_auth_dropped(ident),
        }

    @app.get("/api/device/status")
    async def device_status(device_id: str = Header(None, alias="X-Device-Id")):
        if not _db_ok():
            return _no_db()
        dev = await get_device(device_id or "unknown")
        acct = _pick_account(dev)
        registered = bool(acct)
        identifier = str(acct.get("identifier") or "").strip().lower() if acct else None
        return {
            "registered": registered,
            "exists": registered,
            "needs_registration": not registered,
            "active": bool(acct and acct.get("active")),
            "identifier": identifier,
        }

    async def _auto_start_saved_account(acct: Optional[Dict]) -> Dict[str, object]:
        out = {"auto_started": False, "already_running": False}
        if not bot_pool or not acct:
            return out
        ident = str(acct.get("identifier") or "").strip().lower()
        if not ident:
            return out
        bot_key = account_key(ident, bool(acct.get("demo", True)))
        if not bool(acct.get("active", False)):
            return out
        if is_auth_dropped(ident):
            logger.warning("Skipping auto-start for %s: stopped after repeated auth failures", ident)
            out["error_code"] = "auth_dropped"
            out["error"] = RESTORE_INVALID_CREDENTIALS_MESSAGE
            return out
        if await asyncio.to_thread(bot_pool.is_running, bot_key):
            out["already_running"] = True
            return out
        result = await asyncio.to_thread(
            bot_pool.start,
            identifier=ident,
            api_key=acct.get("api_key"),
            password=acct.get("password"),
            demo=bool(acct.get("demo", True)),
            skip_validation=False,
        )
        if result.get("success"):
            await set_account_active(ident, True, demo=bool(acct.get("demo", True)))
            clear_auth_failures(ident)
            out["auto_started"] = True
            if not bool(acct.get("demo", True)):
                try:
                    bal = 0.0
                    state_data = await asyncio.to_thread(bot_pool.get_state, bot_key)
                    if state_data and state_data.get("account") and not state_data["account"].get("error"):
                        bal = float(state_data["account"].get("balance", 0) or 0)
                    await start_trial(ident, bal)
                except Exception as e:
                    logger.warning("Auto-start trial sync failed for %s: %s", ident, e)
            bot_pool.add_log(bot_key, "Account restored and auto-started.", "INFO")
        else:
            error_text = str(result.get("error") or "")
            lowered = error_text.lower()
            if "already running" in lowered:
                out["already_running"] = True
                return out
            if any(marker in lowered for marker in AUTH_ERROR_MARKERS):
                auth_state = record_auth_failure(ident)
                out["error_code"] = "auth_dropped" if auth_state.get("dropped") else "invalid_credentials"
                out["error"] = RESTORE_INVALID_CREDENTIALS_MESSAGE
                bot_pool.add_log(bot_key, RESTORE_INVALID_CREDENTIALS_MESSAGE, "ERROR")
            else:
                out["error_code"] = "start_failed"
                out["error"] = BOT_START_ERROR_MESSAGE
                bot_pool.add_log(bot_key, BOT_START_ERROR_MESSAGE, "ERROR")
            logger.warning("Auto-start after restore failed for %s: %s", ident, error_text)
        return out

    @app.post("/api/device/accounts/restore")
    async def device_restore_account(request: Request, device_id: str = Header(None, alias="X-Device-Id")):
        if not _db_ok():
            return _no_db()
        did = device_id or "unknown"
        try:
            payload = await request.json()
        except Exception:
            payload = {}
        ident = str(payload.get("identifier") or payload.get("email") or "").strip().lower()
        if not ident:
            return JSONResponse(status_code=400, content={"error": "identifier required"})

        existing = await get_account_by_identifier(ident)
        if not existing:
            return {"ok": True, "restored": False, "account": None, "auto_started": False, "already_running": False}

        canonical_ident = str(existing.get("identifier") or ident).strip().lower()
        cid = str(existing.get("client_id") or "").strip() or None
        restored = await restore_device_by_capital_id(canonical_ident, did, client_id=cid)
        acct = None
        if restored:
            acct = next((a for a in restored.get("accounts", []) if str(a.get("identifier", "")).strip().lower() == canonical_ident), None)
        if acct is None:
            acct = await get_account_by_identifier(canonical_ident)
        if acct is None:
            return {"ok": True, "restored": False, "account": None, "auto_started": False, "already_running": False}

        final_ident = str(acct.get("identifier") or canonical_ident).strip().lower()
        _invalidate_device_cache(did)
        _invalidate_poll_cache(did)
        response = {
            "ok": True,
            "restored": True,
            "account": sanitize_account(acct),
            "canonical_identifier": final_ident if final_ident != ident else None,
            "auto_started": False,
            "already_running": bool(bot_pool and await asyncio.to_thread(bot_pool.is_running, account_key(final_ident, bool(acct.get("demo", True))))),
        }
        return response

    @app.post("/api/device/accounts")
    async def device_add_account(data: AddAccountRequest, request: Request, device_id: str = Header(None, alias="X-Device-Id")):
        if not _db_ok():
            return _no_db()
        did = device_id or "unknown"
        ident = data.identifier

        def _validate_creds():
            return _validate_capital_credentials(data.api_key, ident, data.password, bool(data.demo))

        try:
            ok, err_msg, customer_id = await asyncio.wait_for(asyncio.to_thread(_validate_creds), timeout=18)
        except asyncio.TimeoutError:
            logger.warning("Capital.com validation timed out for %s with demo=%s", ident, data.demo)
            return JSONResponse(status_code=400, content={
                "error": "Capital.com did not respond in time. Please try again.",
            })
        except Exception as exc:
            logger.warning("Capital.com validation failed for %s with demo=%s: %s", ident, data.demo, exc)
            return JSONResponse(status_code=400, content={
                "error": "Could not verify Capital.com credentials. Please try again.",
            })
        if not ok:
            logger.warning("Capital.com auth failed for %s with demo=%s: %s", ident, data.demo, err_msg)
            status = 401 if err_msg == INVALID_CREDENTIALS_MESSAGE or "Invalid credentials" in err_msg or "API key is disabled" in err_msg else 400
            return JSONResponse(status_code=status, content={
                "error": err_msg or INVALID_CREDENTIALS_MESSAGE,
                "action_required": "check_credentials",
            })

        if bot_pool:
            running = await asyncio.to_thread(bot_pool.list)
            same_running = [
                item for item in running
                if billing_identifier(str(item.get("identifier") or "")) == ident.lower()
            ]
            if same_running:
                stored = await get_account_by_identifier(ident)
                same_creds = bool(
                    stored
                    and str(stored.get("api_key") or "") == data.api_key
                    and str(stored.get("password") or "") == data.password
                    and bool(stored.get("demo", True)) == bool(data.demo)
                )
                if same_creds:
                    return JSONResponse(status_code=409, content={
                        "error": "Stop the bot and close all positions before editing account credentials.",
                        "action_required": "stop_bot",
                    })
                target_key = account_key(ident, bool(data.demo))
                to_stop = [
                    item for item in same_running
                    if str(item.get("identifier") or "") == target_key
                ] or same_running
                for item in to_stop:
                    old_key = str(item.get("identifier") or "")
                    try:
                        await asyncio.to_thread(bot_pool.stop, old_key, False)
                    except Exception as e:
                        logger.warning("Stop before credential swap failed for %s: %s", old_key, e)
                    _clear_mode_session(ident, True)
                    _clear_mode_session(ident, False)
                _invalidate_poll_cache(did)

        async def _save_account():
            t0 = time.monotonic()
            def _slow(stage, started):
                elapsed = time.monotonic() - started
                if elapsed >= 2:
                    logger.warning("Account save slow stage %s for %s: %.2fs", stage, ident, elapsed)

            norm_ident = (ident or "").strip().lower()
            cid = (customer_id or "").strip()

            t = time.monotonic()
            rows = await db_mod.fetch_all(
                """SELECT device_id, identifier, api_key, password, demo, active,
                          account_id, client_id
                   FROM accounts
                   WHERE identifier = :id
                      OR (:cid <> '' AND client_id = :cid)
                      OR (device_id = :did AND identifier = :id)""",
                {"id": norm_ident, "cid": cid, "did": did},
            )
            _slow("select", t)
            account_rows = [dict(r) for r in rows]
            current = next((r for r in account_rows
                            if str(r.get("device_id") or "") == did
                            and str(r.get("identifier") or "").strip().lower() == norm_ident), None)
            canonical = None
            if cid:
                canonical = next((r for r in account_rows
                                  if str(r.get("client_id") or "").strip() == cid
                                  and "detached:" not in str(r.get("device_id") or "")), None)
                if canonical is None:
                    canonical = next((r for r in account_rows
                                      if str(r.get("client_id") or "").strip() == cid), None)
            canonical_ident = (str(canonical.get("identifier") or "").strip().lower()
                               if canonical else norm_ident)
            merged = bool(canonical_ident and canonical_ident != norm_ident)
            save_ident = canonical_ident if merged else norm_ident
            existing = current or (canonical if canonical and str(canonical.get("device_id")) == did else None)
            prev_demo = bool(existing.get("demo", True)) if existing else bool(data.demo)
            mode_switched = prev_demo != bool(data.demo)
            notice = None

            t = time.monotonic()
            await db_mod.execute(
                """INSERT INTO devices (device_id, first_seen)
                   VALUES (:did, :fs)
                   ON CONFLICT (device_id) DO NOTHING""",
                {"did": did, "fs": datetime.utcnow().isoformat()},
            )
            _slow("device", t)
            account_id = (
                (canonical or {}).get("account_id")
                or (current or {}).get("account_id")
                or generate_account_id()
            )
            active = int((current or canonical or {}).get("active", 0) or 0)
            if mode_switched:
                active = 0
            else:
                active = 1
            t = time.monotonic()
            await db_mod.execute(
                """INSERT INTO accounts (device_id, api_key, identifier, password, demo,
                                         active, account_id, client_id)
                   VALUES (:did, :ak, :id, :pw, :dm, :act, :aid, NULLIF(:cid, ''))
                   ON CONFLICT (device_id, identifier)
                   DO UPDATE SET api_key = EXCLUDED.api_key,
                                 password = EXCLUDED.password,
                                 demo = EXCLUDED.demo,
                                 active = CASE WHEN :mode_switched = 1 THEN 0 WHEN accounts.active = 1 THEN 1 ELSE EXCLUDED.active END,
                                 account_id = COALESCE(accounts.account_id, EXCLUDED.account_id),
                                 client_id = COALESCE(NULLIF(EXCLUDED.client_id, ''), accounts.client_id)""",
                {"did": did, "ak": data.api_key, "id": ident, "pw": data.password, "dm": int(data.demo),
                 "act": active, "aid": account_id, "cid": cid, "mode_switched": int(mode_switched)},
            )
            _slow("upsert", t)
            if cid:
                t = time.monotonic()
                await db_mod.execute(
                    """UPDATE accounts SET api_key = :ak, password = :pw, demo = :dm,
                              client_id = :cid,
                              account_id = COALESCE(account_id, :aid)
                       WHERE client_id = :cid OR identifier = :id OR identifier = :save_ident""",
                    {"ak": data.api_key, "pw": data.password, "dm": int(data.demo),
                     "cid": cid, "aid": account_id, "id": ident,
                     "save_ident": save_ident},
                )
                _slow("client_update", t)
            if merged and norm_ident != save_ident:
                t = time.monotonic()
                await db_mod.execute(
                    "DELETE FROM accounts WHERE device_id = :did AND identifier = :id",
                    {"did": did, "id": norm_ident},
                )
                _slow("delete_merged", t)
            _slow("total", t0)

            _invalidate_device_cache(did)
            _invalidate_poll_cache(did)
            clear_auth_failures(save_ident)
            clear_auth_failures(norm_ident)
            if cid:
                clear_auth_failures(cid)
            try:
                await identity.migrate_key(norm_ident, cid or None)
            except Exception:
                pass
            identity.invalidate(norm_ident)
            identity.invalidate(save_ident)
            if cid:
                identity.invalidate(cid)
            if merged:
                notice = (
                    f"An account already exists with the email {save_ident}. "
                    "Logging in with your updated API key and password."
                )
            return existing, merged, notice, save_ident, mode_switched

        try:
            existing, merged, notice, ident, mode_switched = await asyncio.wait_for(_save_account(), timeout=35)
        except Exception:
            logger.exception("Account save failed for %s after validation", ident)
            return JSONResponse(status_code=503, content={
                "error": "Credentials verified, but account could not be saved right now. Please try again.",
            })

        bot_key = account_key(ident, bool(data.demo))
        if mode_switched and bot_pool:
            old_key = account_key(ident, not bool(data.demo))
            if await asyncio.to_thread(bot_pool.is_running, old_key):
                await asyncio.to_thread(bot_pool.stop, old_key, False)
            _clear_mode_session(ident, not bool(data.demo))
            _clear_mode_session(ident, bool(data.demo))
            _invalidate_poll_cache(did)
            prev_type = "demo" if not data.demo else "live"
            new_type = "demo" if data.demo else "live"
            bot_pool.add_log(bot_key, f"Account switched from {prev_type} to {new_type}. Fresh {new_type} session loaded.", "INFO")
            if not data.demo:
                await create_notification(
                    ident, "live_account_active", "Live account active",
                    f"Your {new_type} account is connected. Trial/limits and fee tracking now apply.",
                    {"mode": "live"},
                )

        if mode_switched and bot_pool and bool(existing and existing.get("active")):
            await set_account_active(ident, False)
        else:
            await set_account_active(ident, True, demo=bool(data.demo))
        auto_started = False
        already_running = bool(bot_pool and await asyncio.to_thread(bot_pool.is_running, bot_key))
        if not mode_switched and not already_running:
            saved_acct = await get_account_by_identifier(ident)
            started = await _auto_start_saved_account(saved_acct)
            auto_started = bool(started.get("auto_started"))
            already_running = bool(started.get("already_running"))
        return {
            "success": True,
            "auto_started": auto_started,
            "already_running": already_running,
            "merged": merged,
            "canonical_identifier": ident if merged else None,
            "notice": notice,
            "mode_switched": mode_switched,
            "demo": bool(data.demo),
        }

    @app.post("/api/device/account/mode")
    async def device_switch_mode(data: SwitchModeRequest, device_id: str = Header(None, alias="X-Device-Id")):
        if not _db_ok():
            return _no_db()
        did = device_id or "unknown"
        dev = await get_device(did)
        accounts = (dev or {}).get("accounts") or []
        ident = (data.identifier or "").strip().lower()
        acct = None
        if ident:
            for a in accounts:
                if str(a.get("identifier") or "").strip().lower() == ident:
                    acct = a
                    break
        if acct is None and accounts:
            acct = _pick_account(dev)
        if acct is None:
            return JSONResponse(status_code=404, content={"error": "No saved account on this device."})
        ident = str(acct.get("identifier") or "").strip().lower()
        demo = bool(data.demo)
        prev_demo = bool(acct.get("demo", True))
        mode_switched = prev_demo != demo
        if mode_switched and bot_pool:
            running = await asyncio.to_thread(bot_pool.list)
            for item in running:
                if billing_identifier(str(item.get("identifier") or "")) == ident:
                    return JSONResponse(status_code=409, content={
                        "error": "Stop the bot and close all positions before switching account mode.",
                        "action_required": "stop_bot",
                    })
        clear_auth_failures(ident)
        if mode_switched:
            await db_mod.execute(
                "UPDATE accounts SET demo = :dm, active = 0 WHERE identifier = :id",
                {"dm": int(demo), "id": ident},
            )
            bot_key = account_key(ident, demo)
            if bot_pool:
                _clear_mode_session(ident, not demo)
                _clear_mode_session(ident, demo)
                prev_type = "demo" if not demo else "live"
                new_type = "demo" if demo else "live"
                bot_pool.add_log(bot_key, f"Account switched from {prev_type} to {new_type}. Fresh {new_type} session loaded.", "INFO")
                if not demo:
                    await create_notification(
                        ident, "live_account_active", "Live account active",
                        "Your live account is connected. Trial/limits and fee tracking now apply.",
                        {"mode": "live"},
                    )
        _invalidate_device_cache()
        _invalidate_poll_cache(did)
        return {
            "success": True,
            "demo": demo,
            "mode_switched": mode_switched,
            "identifier": ident,
            "auto_started": False,
            "already_running": False,
        }

    @app.delete("/api/device/accounts/{identifier}")
    async def device_remove_account(identifier: str, device_id: str = Header(None, alias="X-Device-Id")):
        if not _db_ok():
            return _no_db()
        did = device_id or "unknown"
        # Logout/disconnect on this device only. Keep bot running and keep
        # credentials restorable so the same email can sign in again.
        ok = await remove_account(did, identifier)
        if not ok:
            return JSONResponse(status_code=404, content={"error": "Account not found"})
        identity.invalidate(identifier)
        _invalidate_poll_cache(did)
        dev = await get_device(did)
        return {"success": True, "accounts": [sanitize_account(a) for a in (dev.get("accounts") or [])]}

    # ── Device Notifications ────────────────────────────────────
    async def _device_ident(did: str) -> Optional[str]:
        dev = await get_device(did)
        acct = _pick_account(dev)
        if not acct:
            return None
        return str(acct.get("identifier") or "")

    @app.get("/api/device/notifications")
    async def device_list_notifications(device_id: str = Header(None, alias="X-Device-Id")):
        if not _db_ok():
            return _no_db()
        ident = await _device_ident(device_id or "unknown")
        if not ident:
            return {"notifications": [], "unread_count": 0}
        notes = await get_notifications(ident)
        unread = await get_unread_notification_count(ident)
        return {"notifications": notes, "unread_count": unread}

    @app.post("/api/device/notifications/mark-read")
    async def device_mark_notifications_read(request: Request, device_id: str = Header(None, alias="X-Device-Id")):
        if not _db_ok():
            return _no_db()
        try:
            payload = await request.json()
        except Exception:
            payload = {}
        payload = payload or {}
        nid = payload.get("id")
        if nid:
            await mark_notification_read(str(nid))
            return {"success": True}
        ident = await _device_ident(device_id or "unknown")
        if ident:
            await mark_all_notifications_read(ident)
        return {"success": True}

    # ── Device Email Preferences ────────────────────────────────
    @app.get("/api/device/email/status")
    async def device_email_status(device_id: str = Header(None, alias="X-Device-Id")):
        if not _db_ok():
            return _no_db()
        ident = await _device_ident(device_id or "unknown")
        if not ident:
            return {
                "configured": email_service.email_configured(),
                "email": None, "allow_email": False,
                "allow_push": True, "allow_marketing": False, "is_new": True,
            }
        prefs = await email_service.get_email_prefs(ident)
        return {
            "configured": email_service.email_configured(),
            "email": await identity.resolve_email(ident),
            "allow_email": prefs["allow_email"],
            "allow_push": prefs["allow_push"],
            "allow_marketing": prefs["allow_marketing"],
            "is_new": prefs.get("updated_at") is None,
        }

    @app.post("/api/device/email/prefs")
    async def device_email_prefs(request: Request, device_id: str = Header(None, alias="X-Device-Id")):
        if not _db_ok():
            return _no_db()
        ident = await _device_ident(device_id or "unknown")
        if not ident:
            return JSONResponse(status_code=400, content={"error": "No accounts saved"})
        try:
            payload = await request.json()
        except Exception:
            payload = {}
        payload = payload or {}
        allow_email = bool(payload.get("allow_email"))
        allow_push = bool(payload.get("allow_push", True))
        allow_marketing = bool(payload.get("allow_marketing"))
        send_welcome = bool(payload.get("send_welcome"))
        await email_service.set_email_prefs(ident, allow_email, allow_push, allow_marketing)
        if send_welcome and allow_email:
            try:
                sub = await get_subscription(ident, demo=False)
                await email_service.email_billing_welcome(ident, sub.get("trial_end") or "")
            except Exception as e:
                logger.debug("Welcome email failed: %s", e)
        return {"success": True, "email": await identity.resolve_email(ident)}

    # ── Device Bot Control (keyed by Capital.com identifier) ────
    @app.post("/api/device/bot/start")
    async def device_start_bot(device_id: str = Header(None, alias="X-Device-Id")):
        if not _db_ok():
            return _no_db()
        did = device_id or "unknown"
        if bot_pool is None:
            return JSONResponse(status_code=503, content={"error": "Bot pool not available"})
        dev = await get_device(did)
        if dev is None:
            return JSONResponse(status_code=400, content={"error": "Device not registered"})
        accounts = dev.get("accounts", [])
        if not accounts:
            return JSONResponse(status_code=400, content={"error": "No accounts saved"})
        acct = _pick_account(dev)
        ident = str(acct.get("identifier") or "")
        demo = bool(acct.get("demo", True))
        bot_key = _acct_key(acct)

        if await asyncio.to_thread(bot_pool.is_running, bot_key):
            await set_account_active(ident, True, demo=demo)
            return {"message": "Bot already running for this account", "already_running": True}

        if is_auth_dropped(ident):
            clear_auth_failures(ident)

        if not demo:
            state_data = await asyncio.to_thread(bot_pool.get_state, bot_key)
            bal = 0.0
            if state_data and state_data.get("account") and not state_data["account"].get("error"):
                bal = state_data["account"].get("balance", 0)
            try:
                allowed = await can_start_live(ident, bal, demo=demo)
            except Exception:
                logger.exception("Subscription check failed for %s", ident)
                allowed = True
            if not allowed:
                sub = await get_subscription(ident, bal, demo=demo)
                return JSONResponse(status_code=402, content={
                    "error": "Trial expired. Unpaid fees must be settled.",
                    "subscription": sub,
                })

        try:
            _clear_mode_session(ident, demo)
        except Exception:
            logger.exception("Failed to clear mode session before start for %s", bot_key)
        # Fresh manual start must not inherit a prior stopped/error UI state.
        try:
            await asyncio.to_thread(bot_pool._write_state, bot_key, {
                "bot": {
                    "state": "CONNECTING",
                    "is_running": True,
                    "running": True,
                    "symbols": [],
                    "error": None,
                    "message": "Starting bot...",
                    "user_stopped": False,
                },
                "account": {},
            })
        except Exception:
            logger.exception("Failed to write pre-start state for %s", bot_key)
        result = await asyncio.to_thread(
            bot_pool.start,
            identifier=ident,
            api_key=acct["api_key"],
            password=acct["password"],
            demo=demo,
            skip_validation=True,
        )
        if not result.get("success"):
            await asyncio.to_thread(bot_pool._write_state, bot_key, {
                "bot": {
                    "state": "IDLE",
                    "is_running": False,
                    "running": False,
                    "error": result.get("error") or "Bot could not start.",
                    "message": result.get("error") or "Bot could not start.",
                    "user_stopped": False,
                },
            })
        if result["success"]:
            await set_account_active(ident, True, demo=demo)
            if not demo:
                async def _post_start_live():
                    def _fetch_balance():
                        tc = CapitalClient()
                        tc._timeout = 10
                        if tc.initialize(
                            api_key=acct["api_key"],
                            identifier=acct["identifier"],
                            password=acct["password"],
                            demo=demo,
                        ):
                            info = tc.get_account_info()
                            tc.shutdown()
                            return info.get("balance", 0.0) if info else 0.0
                        tc.shutdown()
                        return 0.0
                    bal = await asyncio.to_thread(_fetch_balance)
                    await start_trial(ident, bal)
                    sub = await get_subscription(ident, bal, demo=demo)
                    if sub.get("trial_active") and sub.get("trial_end"):
                        _fire_async(email_service.email_billing_welcome(ident, sub.get("trial_end") or ""))
                    _push_live_subscription_notice(ident, sub)
                _fire_async(_post_start_live())
            else:
                bot_pool.add_log(bot_key, "Demo bot started. Unlimited free usage.", "INFO")
            _invalidate_poll_cache(did)
            return {"message": "Bot started"}
        return JSONResponse(status_code=400, content=result)

    @app.post("/api/device/bot/stop")
    async def device_stop_bot(device_id: str = Header(None, alias="X-Device-Id")):
        if not _db_ok():
            return _no_db()
        did = device_id or "unknown"
        if bot_pool is None:
            return JSONResponse(status_code=503, content={"error": "Bot pool not available"})
        dev = await get_device(did)
        if not dev:
            return JSONResponse(status_code=400, content={"error": "Device not found"})
        accounts = dev.get("accounts", [])
        if not accounts:
            return {"message": "No accounts to stop"}
        acct = _pick_account(dev)
        ident = str(acct.get("identifier") or "")
        bot_key = _acct_key(acct)
        open_positions = await asyncio.to_thread(bot_pool.open_count, bot_key)
        state_data = await asyncio.to_thread(bot_pool.get_state, bot_key)
        state_name = str((state_data or {}).get("state") or "").upper()
        idle_states = {"IDLE", "WAITING_FOR_FUNDS", ""}
        if open_positions > 0 and state_name not in idle_states:
            return JSONResponse(status_code=409, content={
                "error": f"Close all {open_positions} open position(s) or wait until the bot is idle before stopping it.",
                "open_count": open_positions,
                "state": state_name,
                "action_required": "close_all",
            })
        result = await asyncio.to_thread(bot_pool.stop, bot_key)
        if not result.get("success"):
            # Idempotent stop: still mark inactive and clear stale running state.
            already_stopped = "No bot running" in str(result.get("error") or "")
            if not already_stopped:
                return result
            result = {"success": True, "message": "Bot already stopped"}
        await set_account_active(ident, False)
        await db_mod.execute(
            "UPDATE accounts SET active = 0 WHERE lower(identifier) = :id",
            {"id": ident.lower()},
        )
        if bot_pool:
            bot_pool.add_log(bot_key, "Bot stopped by user.", "WARNING")
            await asyncio.to_thread(bot_pool._write_state, bot_key, {
                "bot": {
                    "state": "IDLE",
                    "is_running": False,
                    "running": False,
                    "symbols": [],
                    "error": "Bot stopped by user.",
                    "message": "Bot stopped by user.",
                    "user_stopped": True,
                },
                "account": {},
            })
        _invalidate_device_cache(did)
        _invalidate_poll_cache(did)
        return result

    @app.get("/api/device/bot/state")
    async def device_bot_state(request: Request, device_id: str = Header(None, alias="X-Device-Id")):
        cached = await _poll_check(request, device_id)
        if cached is not None:
            return cached
        if not _db_ok():
            return _no_db()
        did = device_id or "unknown"
        if bot_pool is None:
            return JSONResponse(status_code=503, content={"error": "Bot pool not available"})
        dev = await get_device(did)
        if not dev:
            return {"running": False, "state": None}
        accounts = dev.get("accounts", [])
        if not accounts:
            return {"running": False, "state": None}
        acct = _pick_account(dev)
        bot_key = _acct_key(acct)
        running = await asyncio.to_thread(bot_pool.is_running, bot_key) or False
        state = await asyncio.to_thread(bot_pool.get_state, bot_key)
        if state is None:
            if not running:
                return {"running": False, "state": None}
            state = {"bot": {}, "account": {}, "positions": {"positions": [], "open_count": 0}, "state": "IDLE"}
        result = {**state, "running": bool(running), "server_time": datetime.utcnow().isoformat() + "Z"}
        _poll_store(_poll_rate_key(request, device_id), result)
        return result

    @app.get("/api/device/bot/logs")
    async def device_bot_logs(request: Request, device_id: str = Header(None, alias="X-Device-Id")):
        cached = await _poll_check(request, device_id)
        if cached is not None:
            return cached
        if not _db_ok():
            return _no_db()
        did = device_id or "unknown"
        if bot_pool is None:
            return JSONResponse(status_code=503, content={"error": "Bot pool not available"})
        dev = await get_device(did)
        if not dev:
            return {"logs": []}
        accounts = dev.get("accounts", [])
        if not accounts:
            return {"logs": []}
        acct = _pick_account(dev)
        logs = bot_pool.get_logs(_acct_key(acct))
        result = {"logs": logs}
        _poll_store(_poll_rate_key(request, device_id), result)
        return result

    @app.get("/api/device/bot/connection-status")
    async def device_bot_connection_status(device_id: str = Header(None, alias="X-Device-Id")):
        """Lightweight connection check — no Capital.com calls, reads bot state only."""
        did = device_id or "unknown"
        if bot_pool is None:
            return {"connected": False, "connecting": False, "error": "Bot pool not available", "broker": "Capital.com"}
        dev = await get_device(did)
        if not dev or not dev.get("accounts"):
            return {"connected": False, "connecting": False, "error": "No account configured", "broker": "Capital.com"}
        acct = _pick_account(dev)
        bot_key = _acct_key(acct)
        running = await asyncio.to_thread(bot_pool.is_running, bot_key)
        state = await asyncio.to_thread(bot_pool.get_state, bot_key)
        if not running:
            err = None
            if isinstance(state, dict):
                bot_data = state.get("bot") or {}
                account = state.get("account") or {}
                if state.get("error") == "init_failed" or bot_data.get("state") == "STOPPED":
                    err = account.get("error") or state.get("error") or "Bot could not start. Please try again."
                    if err == "init_failed":
                        err = "Bot could not start. Please check your credentials and try again."
            return {"connected": False, "connecting": False, "waiting_for_funds": False, "error": err, "broker": "Capital.com"}
        if state is None:
            return {"connected": False, "connecting": True, "waiting_for_funds": False, "error": None, "broker": "Capital.com"}
        account = state.get("account") or {}
        has_error = account.get("error") is not None
        bot_data = state.get("bot") or {}
        bot_state = bot_data.get("state", "")
        if has_error:
            return {"connected": False, "connecting": False, "waiting_for_funds": False, "error": account.get("error", "Connection lost"), "broker": "Capital.com"}
        if bot_state in ("STOPPED",):
            return {"connected": False, "connecting": False, "waiting_for_funds": False, "error": "Bot stopped", "broker": "Capital.com"}
        if bot_state == "CONNECTING":
            return {"connected": False, "connecting": True, "waiting_for_funds": False, "error": None, "broker": "Capital.com"}
        return {
            "connected": True,
            "connecting": False,
            "waiting_for_funds": bot_state == "WAITING_FOR_FUNDS",
            "balance": account.get("balance", 0),
            "min_balance": cfg.MIN_BALANCE,
            "demo": bool(bot_data.get("is_demo", acct.get("demo", True))),
            "error": None,
            "broker": "Capital.com",
        }

    # ── Device Bot Config ───────────────────────────────────────
    @app.get("/api/device/bot/config")
    async def device_bot_config(device_id: str = Header(None, alias="X-Device-Id")):
        did = device_id or "unknown"
        dev = await get_device(did)
        acct = _pick_account(dev)
        bot_key = _acct_key(acct) if dev and dev.get("accounts") and acct else None
        if bot_key and bot_pool and bot_pool.is_running(bot_key):
            bot_config = bot_pool.get_bot_config(bot_key)
            if bot_config:
                return bot_config
        return {
            "LOT_MULTIPLIER": str(cfg.LOT_MULTIPLIER),
            "MAX_SPREAD_PIPS": str(cfg.MAX_SPREAD_PIPS),
            "MIN_BALANCE": str(cfg.MIN_BALANCE),
            "MAX_LOT": str(cfg.MAX_LOT),
            "LOT_SIZE": str(cfg.LOT_SIZE),
        }

    @app.post("/api/device/bot/config")
    async def device_bot_config_update(data: dict, device_id: str = Header(None, alias="X-Device-Id")):
        if bot_pool is None:
            return JSONResponse(status_code=503, content={"error": "Bot pool not available"})
        did = device_id or "unknown"
        dev = await get_device(did)
        if not dev or not dev.get("accounts"):
            return JSONResponse(status_code=400, content={"error": "No accounts"})
        acct = _pick_account(dev)
        bot_key = _acct_key(acct)
        # Normalize env-var style keys to the format update_settings expects
        KEY_MAP = {
            "LOT_MULTIPLIER": "lot_multiplier",
            "MAX_SPREAD_PIPS": "max_spread_pips",
        }
        normalized = {}
        for k, v in data.items():
            target = KEY_MAP.get(k, k)
            try:
                normalized[target] = float(v)
            except (ValueError, TypeError):
                normalized[target] = v
        if bot_pool.is_running(bot_key):
            bot_pool.update_settings(bot_key, normalized)
        else:
            bot_pool.add_log(bot_key, "Config saved (bot not running, settings will apply on next start)", "INFO")
        return {"success": True, "message": "Config updated"}

    # ── Device Bot Trades ───────────────────────────────────────
    @app.get("/api/device/bot/trades")
    async def device_bot_trades(
        request: Request,
        device_id: str = Header(None, alias="X-Device-Id"),
        since: Optional[str] = Query(None),
        before: Optional[str] = Query(None),
        limit: int = Query(200, ge=1, le=1000),
    ):
        cached = await _poll_check(request, device_id)
        if cached is not None:
            return cached
        if not _db_ok():
            return _no_db()
        did = device_id or "unknown"
        dev = await get_device(did)
        if not dev or not dev.get("accounts"):
            return {"trades": [], "cursor": since or ""}
        acct = _pick_account(dev)
        hist_ident = _acct_key(acct)
        state = await asyncio.to_thread(bot_pool.get_state, hist_ident) if bot_pool is not None else None
        state = state or {}
        bot_data = state.get("bot") or {}
        acct_data = state.get("account") or {}
        balance = acct_data.get("balance", 0) if isinstance(acct_data, dict) else 0
        signal = bot_data.get("signal", {}) or {}
        pm = bot_data.get("positions") or {}
        positions = pm.get("positions", []) if isinstance(pm, dict) else []
        memory_closed = bot_data.get("closed_trades") or []

        db_items = []
        try:
            rows = await db_mod.fetch_all(
                """SELECT ticket,symbol,direction,volume,entry_price,exit_price,profit,swap,opened_at,closed_at,exit_reason,score,balance
                   FROM trade_history WHERE identifier = :id ORDER BY closed_at DESC LIMIT 2000""",
                {"id": hist_ident},
            ) or []
            for r in rows:
                d = dict(r)
                d["type"] = d.get("direction")
                d["estimated"] = False
                db_items.append(d)
        except Exception as exc:
            logger.warning("Failed to load trade_history for %s: %s", hist_ident, exc)

        closed = _dedup_closed_by_ticket([*db_items, *memory_closed])
        if since:
            since_norm = _norm_ts(since)
            closed = [t for t in closed if _norm_ts(t.get("closed_at")) > since_norm]
        if before:
            before_norm = _norm_ts(before)
            closed = [t for t in closed if _norm_ts(t.get("closed_at")) < before_norm]
        closed.sort(key=lambda t: _norm_ts(t.get("closed_at")), reverse=True)
        if before or not since:
            closed = closed[:limit]

        closed_ticket_ids = {str(t.get("ticket")) for t in closed}
        trades = []
        if not before:
            for pos in positions:
                tid_str = str(pos.get("ticket") or "")
                if tid_str and tid_str in closed_ticket_ids:
                    continue
                opened_iso = _norm_ts(pos.get("time") or pos.get("entry_time") or pos.get("opened_at"))
                trades.append({
                    "entry_time": opened_iso,
                    "direction": pos.get("type", "BUY"),
                    "lot": pos.get("volume", 0),
                    "entry_price": pos.get("price_open", 0),
                    "current_price": pos.get("price_current", 0),
                    "exit_time": None,
                    "exit_price": None,
                    "pnl": pos.get("profit", 0),
                    "ticket": str(pos.get("ticket", "")),
                    "symbol": pos.get("_symbol_code") or pos.get("symbol", ""),
                    "score": signal.get("score", 0),
                    "exit_reason": "",
                    "balance": balance,
                    "estimated": False,
                })
        for t in closed:
            closed_at = t.get("closed_at") or t.get("exit_time") or ""
            trades.append({
                "entry_time": t.get("entry_time") or t.get("opened_at") or "",
                "direction": t.get("direction") or t.get("type", "BUY"),
                "lot": t.get("volume", 0),
                "entry_price": t.get("entry_price", 0),
                "current_price": None,
                "exit_time": closed_at,
                "exit_price": t.get("exit_price", 0),
                "pnl": t.get("profit", 0),
                "ticket": str(t.get("ticket", "")),
                "symbol": t.get("symbol", ""),
                "score": t.get("score", 0),
                "exit_reason": t.get("exit_reason", ""),
                "balance": t.get("balance", 0),
                "estimated": bool(t.get("estimated", False)),
            })
        ret_ts = [_norm_ts(t.get("closed_at")) for t in closed if _norm_ts(t.get("closed_at"))]
        if before:
            cursor = min(ret_ts) if ret_ts else _norm_ts(before)
        else:
            cursor = _norm_ts(since) if since else ""
            for ts in ret_ts:
                if ts > cursor:
                    cursor = ts
        result = {"trades": trades, "cursor": cursor, "server_time": datetime.utcnow().isoformat() + "Z"}
        _poll_store(_poll_rate_key(request, device_id), result)
        return result

    # ── helpers ──

    def _monthly_breakdown(closed_trades, start_bal):
        if not closed_trades:
            return []
        from collections import OrderedDict
        monthly = OrderedDict()
        running = start_bal
        for t in closed_trades:
            closed_at = t.get("closed_at", "")
            month_key = closed_at[:7] if len(closed_at) >= 7 else ""
            if not month_key:
                continue
            if month_key not in monthly:
                monthly[month_key] = {"pnl": 0.0, "wins": 0, "total": 0, "start_bal": running}
            pnl = t.get("profit", 0) or 0
            monthly[month_key]["pnl"] += pnl
            monthly[month_key]["total"] += 1
            if pnl > 0:
                monthly[month_key]["wins"] += 1
            running += pnl
        result = []
        for mk, v in monthly.items():
            wr = round(v["wins"] / v["total"] * 100, 1) if v["total"] > 0 else 0
            result.append({"month": mk, "trades": v["total"], "pnl": round(v["pnl"], 2), "wr": wr})
        return result

    def _daily_breakdown(closed_trades):
        if not closed_trades:
            return []
        from collections import OrderedDict
        daily = OrderedDict()
        for t in closed_trades:
            closed_at = t.get("closed_at", "")
            day_key = closed_at[:10] if len(closed_at) >= 10 else ""
            if not day_key:
                continue
            if day_key not in daily:
                daily[day_key] = {"pnl": 0.0, "wins": 0, "total": 0}
            pnl = t.get("profit", 0) or 0
            daily[day_key]["pnl"] += pnl
            daily[day_key]["total"] += 1
            if pnl > 0:
                daily[day_key]["wins"] += 1
        result = []
        for dk, v in daily.items():
            wr = round(v["wins"] / v["total"] * 100, 1) if v["total"] > 0 else 0
            result.append({"date": dk, "trades": v["total"], "pnl": round(v["pnl"], 2), "wr": wr})
        return result

    # ── Deposit / withdrawal separation ─────────────────────────
    def _parse_dt(s) -> Optional[datetime]:
        if not s:
            return None
        try:
            raw = str(s).strip()
            if raw.endswith(("Z", "z")):
                raw = raw[:-1] + "+00:00"
            dt = datetime.fromisoformat(raw)
            if dt.tzinfo is not None:
                dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
            return dt
        except Exception:
            return None

    async def _net_deposits_for(ident: str, from_dt: datetime, to_dt: datetime) -> float:
        """Funding total over [from_dt, to_dt] via the shared funding cache.

        Returns 0.0 when unknown so display never breaks; billing uses the
        stricter ``funding.net_deposits`` directly and falls back to its stored
        value instead of treating an unknown as zero.
        """
        try:
            value = await funding.net_deposits(ident, from_dt, to_dt)
            return float(value) if value is not None else 0.0
        except Exception:
            return 0.0

    # ── Device Bot Performance ──────────────────────────────────
    @app.get("/api/device/bot/performance")
    async def device_bot_performance(
        request: Request,
        period: str = Query("all"),
        device_id: str = Header(None, alias="X-Device-Id"),
    ):
        cached = await _poll_check(request, device_id)
        if cached is not None:
            return cached
        rk = _poll_rate_key(request, device_id)

        def _ok(res):
            _poll_store(rk, res)
            return res

        if not _db_ok():
            return _no_db()
        did = device_id or "unknown"
        dev = await get_device(did)
        if not dev or not dev.get("accounts"):
            return _ok({"trades": 0, "period": period})
        acct = _pick_account(dev)
        hist_ident = _acct_key(acct)
        ident = str(acct.get("identifier") or "") or hist_ident
        state = {}
        if bot_pool is not None:
            state = (await asyncio.to_thread(bot_pool.get_state, hist_ident)) or {}
        bot_data = state.get("bot") or {}
        account = state.get("account") or {}
        balance = account.get("balance", 0) or 0
        starting = bot_data.get("starting_balance", 0) or 0

        closed = list(bot_data.get("closed_trades", []) or [])
        try:
            rows = await db_mod.fetch_all(
                """SELECT ticket,symbol,direction,volume,entry_price,exit_price,profit,swap,opened_at,closed_at,exit_reason,score,balance
                   FROM trade_history WHERE identifier = :id ORDER BY closed_at ASC LIMIT 10000""",
                {"id": hist_ident},
            )
            db_items = []
            for r in rows or []:
                d = dict(r)
                d["estimated"] = False
                if not d.get("type"):
                    d["type"] = d.get("direction")
                db_items.append(d)
            closed = _dedup_closed_by_ticket([*db_items, *closed])
        except Exception:
            closed = _dedup_closed_by_ticket(closed)
        if not closed:
            return _ok({"trades": 0, "period": period})
        sorted_all = sorted(closed, key=lambda t: _parse_dt(t.get("closed_at") or t.get("exit_time")) or datetime.min)
        if not balance:
            balance = float(sorted_all[-1].get("balance", 0) or 0)
        now = datetime.utcnow()
        period = (period or "all").strip().lower()
        deltas = {"24h": timedelta(hours=24), "7d": timedelta(days=7), "30d": timedelta(days=30), "90d": timedelta(days=90)}
        from_dt = None
        if period == "today":
            from_dt = now.replace(hour=0, minute=0, second=0, microsecond=0)
        elif period in deltas:
            from_dt = now - deltas[period]
        elif period == "ytd":
            from_dt = datetime(now.year, 1, 1)
        elif period != "all":
            period = "all"
        if from_dt is not None:
            sorted_closed = []
            for t in sorted_all:
                tdt = _parse_dt(t.get("closed_at") or t.get("exit_time") or "")
                if tdt is not None and tdt >= from_dt:
                    sorted_closed.append(t)
        else:
            sorted_closed = sorted_all
        if not sorted_closed:
            return _ok({
                "trades": 0, "period": period,
                "net_pnl": 0, "win_rate": 0, "profit_factor": 0,
                "monthly": [], "daily": [],
            })
        wins = sum(1 for t in sorted_closed if (t.get("profit") or 0) > 0)
        losses = sum(1 for t in sorted_closed if (t.get("profit") or 0) <= 0)
        total = wins + losses
        gross_profit = sum(t.get("profit", 0) for t in sorted_closed if (t.get("profit") or 0) > 0)
        gross_loss = abs(sum(t.get("profit", 0) for t in sorted_closed if (t.get("profit") or 0) < 0))
        net_pnl = gross_profit - gross_loss
        win_rate = round(wins / total * 100, 1) if total > 0 else 0
        profit_factor = round(gross_profit / gross_loss, 2) if gross_loss > 0 else (round(gross_profit, 2) if gross_profit > 0 else 0)
        avg_win = round(gross_profit / wins, 2) if wins > 0 else 0
        avg_loss = round(gross_loss / losses, 2) if losses > 0 else 0

        # Strip funding events out of the balance difference so a deposit does
        # not read as profit (and is never charged the performance fee).
        dep_from = from_dt or (datetime.utcnow() - timedelta(days=30))
        if from_dt is None and sorted_all:
            fd = _parse_dt(sorted_all[0].get("closed_at", ""))
            if fd:
                dep_from = fd
        try:
            net_dep = await _net_deposits_for(ident, dep_from, now)
        except Exception:
            net_dep = 0.0
        if from_dt is not None:
            lifetime_profit = sum(float(t.get("profit") or 0) for t in sorted_all)
            dep_from_all = _parse_dt(sorted_all[0].get("closed_at") or "") or (now - timedelta(days=365))
            try:
                net_dep_all = await _net_deposits_for(ident, dep_from_all, now)
            except Exception:
                net_dep_all = net_dep
            starting = balance - lifetime_profit - net_dep_all
            first_period = sorted_closed[0]
            if starting <= 0 and first_period.get("balance"):
                starting = float(first_period.get("balance", 0) or 0) - float(first_period.get("profit", 0) or 0)
            ending_balance = starting + net_pnl + net_dep
        else:
            starting = bot_data.get("starting_balance", 0) or 0
            if not starting and sorted_all:
                starting = float(sorted_all[0].get("balance", 0) or 0) - float(sorted_all[0].get("profit", 0) or 0)
            ending_balance = balance

        max_dd = 0.0
        running = starting
        peak = starting
        for t in sorted_closed:
            running += float(t.get("profit") or 0)
            if running > peak:
                peak = running
            dd = peak - running
            if dd > max_dd:
                max_dd = dd

        result = {
            "period": period,
            "trades": total,
            "wins": wins,
            "losses": losses,
            "win_rate": win_rate,
            "gross_profit": round(gross_profit, 2),
            "gross_loss": round(gross_loss, 2),
            "net_pnl": round(net_pnl, 2),
            "profit_factor": profit_factor,
            "avg_win": avg_win,
            "avg_loss": avg_loss,
            "max_dd": round(max_dd, 2),
            "starting_balance": round(starting, 2),
            "ending_balance": round(ending_balance, 2),
            "return_pct": round((net_pnl / starting * 100) if starting > 0 else 0, 2),
            "monthly": _monthly_breakdown(sorted_closed, starting),
            "daily": _daily_breakdown(sorted_closed),
        }
        result["net_deposits"] = round(net_dep, 2)
        result["deposits"] = round(net_dep, 2) if net_dep > 0 else 0.0
        result["withdrawals"] = round(-net_dep, 2) if net_dep < 0 else 0.0
        result["trading_pnl"] = round(net_pnl if from_dt is not None else (balance - starting) - net_dep, 2)
        return _ok(result)

    # ── Device Bot Equity Curve ─────────────────────────────────
    @app.get("/api/device/bot/equity_curve")
    async def device_equity_curve(request: Request, period: str = "all", device_id: str = Header(None, alias="X-Device-Id")):
        cached = await _poll_check(request, device_id)
        if cached is not None:
            return cached
        rk = _poll_rate_key(request, device_id)

        def _ok(res):
            _poll_store(rk, res)
            return res

        if not _db_ok():
            return _no_db()
        did = device_id or "unknown"
        dev = await get_device(did)
        if not dev or not dev.get("accounts"):
            return _ok({"points": []})
        acct = _pick_account(dev)
        hist_ident = _acct_key(acct)
        ident = str(acct.get("identifier") or "") or hist_ident
        state = {}
        if bot_pool is not None:
            state = (await asyncio.to_thread(bot_pool.get_state, hist_ident)) or {}
        bot_data = (state.get("bot") or {}) if isinstance(state, dict) else {}
        account = (state.get("account") or {}) if isinstance(state, dict) else {}
        starting = bot_data.get("starting_balance", 0) or 0
        balance = account.get("balance", 0) or 0
        now = datetime.utcnow()

        def _zts(v):
            if isinstance(v, datetime):
                dt = v.astimezone(timezone.utc).replace(tzinfo=None) if v.tzinfo is not None else v
                return dt.isoformat() + "Z"
            s = str(v or "").strip()
            if not s:
                return now.isoformat() + "Z"
            if s.endswith(("Z", "z")):
                s = s[:-1]
            if " " in s and "T" not in s:
                s = s.replace(" ", "T", 1)
            return s + "Z"

        snap_rows = []
        try:
            snap_rows = await db_mod.fetch_all(
                "SELECT ts,balance,equity FROM equity_snapshots WHERE identifier = :id ORDER BY ts ASC",
                {"id": hist_ident},
            ) or []
        except Exception:
            snap_rows = []

        def _bucket_points(rows):
            pts = []
            if period == "yearly":
                year_start = datetime(now.year, 1, 1)
                bucket = {}
                first_before = None
                for r in rows:
                    d = dict(r)
                    ts = _parse_dt(d.get("ts"))
                    if not ts:
                        continue
                    val = d.get("equity") if d.get("equity") is not None else d.get("balance")
                    if ts < year_start:
                        first_before = (ts, val); continue
                    bucket[ts.strftime("%Y-%m")] = (ts, val)
                if first_before:
                    pts.append({"time": _zts(year_start), "balance": round(float(first_before[1] or 0), 2)})
                elif bucket:
                    pts.append({"time": _zts(year_start), "balance": round(float(next(iter(bucket.values()))[1] or 0), 2)})
                for k in sorted(bucket.keys()):
                    ts, val = bucket[k]
                    pts.append({"time": _zts(datetime(ts.year, ts.month, 1)), "balance": round(float(val or 0), 2)})
            elif period == "monthly":
                month_start = datetime(now.year, now.month, 1)
                bucket = {}
                first_before = None
                for r in rows:
                    d = dict(r)
                    ts = _parse_dt(d.get("ts"))
                    if not ts:
                        continue
                    val = d.get("equity") if d.get("equity") is not None else d.get("balance")
                    if ts < month_start:
                        first_before = (ts, val); continue
                    bucket[ts.strftime("%Y-%m-%d")] = (ts, val)
                if first_before:
                    pts.append({"time": _zts(month_start), "balance": round(float(first_before[1] or 0), 2)})
                for k in sorted(bucket.keys()):
                    ts, val = bucket[k]
                    pts.append({"time": _zts(datetime(ts.year, ts.month, ts.day)), "balance": round(float(val or 0), 2)})
            elif period in ("today", "24h"):
                from_dt = (now.replace(hour=0, minute=0, second=0, microsecond=0)
                           if period == "today" else now - timedelta(hours=24))
                raw_pts = []
                first_before = None
                for r in rows:
                    d = dict(r)
                    ts = _parse_dt(d.get("ts"))
                    if not ts:
                        continue
                    val = d.get("equity") if d.get("equity") is not None else d.get("balance")
                    if ts < from_dt:
                        first_before = (ts, val)
                        continue
                    raw_pts.append((ts, val))
                if first_before and raw_pts:
                    pts.append({"time": _zts(first_before[0]), "balance": round(float(first_before[1] or 0), 2)})
                for ts, val in raw_pts:
                    pts.append({"time": _zts(ts), "balance": round(float(val or 0), 2)})
            else:
                bucket = {}
                for r in rows:
                    d = dict(r)
                    ts = _parse_dt(d.get("ts"))
                    if not ts:
                        continue
                    val = d.get("equity") if d.get("equity") is not None else d.get("balance")
                    bucket[ts.strftime("%Y-%m-%d")] = (ts, val)
                for k in sorted(bucket.keys()):
                    ts, val = bucket[k]
                    pts.append({"time": _zts(ts), "balance": round(float(val or 0), 2)})
            return pts

        points = _bucket_points(snap_rows) if snap_rows else []
        if points:
            live_val = account.get("equity") or balance
            if live_val:
                points.append({"time": _zts(now), "balance": round(float(live_val), 2)})
            points.sort(key=lambda p: _parse_dt(p.get("time")) or datetime.min)
            dedup = []
            seen = set()
            for pt in points:
                k = pt.get("time")
                if k in seen:
                    dedup[-1] = pt
                    continue
                seen.add(k); dedup.append(pt)
            result = {"points": dedup[-2000:]}
            return _ok(result)

        closed = bot_data.get("closed_trades", []) or []
        try:
            rows = await db_mod.fetch_all(
                "SELECT ticket,profit,closed_at,balance FROM trade_history WHERE identifier = :id ORDER BY closed_at ASC LIMIT 5000",
                {"id": hist_ident},
            ) or []
            db_items = []
            for r in rows:
                d = dict(r)
                d["estimated"] = False
                db_items.append(d)
            closed = _dedup_closed_by_ticket([*db_items, *closed])
        except Exception:
            closed = _dedup_closed_by_ticket(closed)

        sorted_closed = sorted(closed, key=lambda t: _parse_dt(t.get("closed_at") or t.get("exit_time")) or datetime.min)
        if (not sorted_closed or starting <= 0) and balance > 0:
            result = {"points": [{"time": _zts(now), "balance": round(float(balance), 2)}]}
            return _ok(result)
        if not sorted_closed or starting <= 0:
            return _ok({"points": []})

        dep_from_eq = now - timedelta(days=30)
        fd = _parse_dt(sorted_closed[0].get("closed_at", ""))
        if fd:
            dep_from_eq = fd
        try:
            eq_deposits = await _net_deposits_for(ident, dep_from_eq, now)
        except Exception:
            eq_deposits = 0.0
        live_equity = (balance - eq_deposits) if balance else 0

        if period == "yearly":
            year_start = datetime(now.year, 1, 1)
            year_start_str = year_start.strftime("%Y-%m-%d")
            balance_at_start = starting
            for t in sorted_closed:
                ca = t.get("closed_at", "")
                if ca and ca[:10] < year_start_str:
                    balance_at_start += float(t.get("profit", 0) or 0)
            monthly = {}
            running = starting
            for t in sorted_closed:
                ca = t.get("closed_at", "")
                if not ca:
                    continue
                running += float(t.get("profit", 0) or 0)
                monthly[ca[:7]] = round(running, 2)
            points.append({"time": _zts(year_start), "balance": round(balance_at_start, 2)})
            for m in sorted(monthly.keys()):
                dt = datetime.fromisoformat(m + "-01")
                if dt >= year_start:
                    points.append({"time": _zts(dt), "balance": monthly[m]})
        elif period == "monthly":
            month_start = datetime(now.year, now.month, 1)
            month_start_str = month_start.strftime("%Y-%m-%d")
            balance_at_start = starting
            for t in sorted_closed:
                ca = t.get("closed_at", "")
                if ca and ca[:10] < month_start_str:
                    balance_at_start += float(t.get("profit", 0) or 0)
            running = starting
            daily = {}
            for t in sorted_closed:
                ca = t.get("closed_at", "")
                if not ca:
                    continue
                running += float(t.get("profit", 0) or 0)
                day_key = ca[:10]
                if day_key >= month_start_str:
                    daily[day_key] = round(running, 2)
            if daily and min(daily.keys()) > month_start_str:
                points.append({"time": _zts(month_start), "balance": round(balance_at_start, 2)})
            for d in sorted(daily.keys()):
                points.append({"time": d + "T00:00:00Z", "balance": daily[d]})
        elif period in ("today", "24h"):
            from_dt = (now.replace(hour=0, minute=0, second=0, microsecond=0)
                       if period == "today" else now - timedelta(hours=24))
            running = float(starting)
            anchor_added = False
            for t in sorted_closed:
                dt = _parse_dt(t.get("closed_at") or t.get("exit_time"))
                prof = float(t.get("profit", 0) or 0)
                running += prof
                if dt is None or dt < from_dt:
                    continue
                if not anchor_added:
                    points.append({"time": _zts(from_dt), "balance": round(running - prof, 2)})
                    anchor_added = True
                points.append({"time": _zts(t.get("closed_at", "")), "balance": round(running, 2)})
        else:
            points.append({"time": _zts(sorted_closed[0].get("closed_at", "")), "balance": round(starting, 2)})
            running = starting
            for t in sorted_closed:
                running += float(t.get("profit", 0) or 0)
                points.append({"time": _zts(t.get("closed_at", "")), "balance": round(running, 2)})
        if live_equity > 0:
            points.append({"time": _zts(now), "balance": round(live_equity, 2)})

        points.sort(key=lambda p: _parse_dt(p.get("time")) or datetime.min)
        result = {"points": points[-2000:]}
        return _ok(result)

    @app.post("/api/device/trades/close_all")
    async def device_close_all(device_id: str = Header(None, alias="X-Device-Id")):
        if not _db_ok():
            return _no_db()
        did = device_id or "unknown"
        if bot_pool is None:
            return JSONResponse(status_code=503, content={"error": "Bot pool not available"})
        dev = await get_device(did)
        if not dev or not dev.get("accounts"):
            return JSONResponse(status_code=400, content={"error": "No accounts"})
        acct = _pick_account(dev)
        count = await bot_pool.emergency_close(_acct_key(acct))
        return {"message": f"Closed {count} position(s)", "closed_count": count}

    @app.get("/api/device/subscription")
    async def device_subscription(request: Request, device_id: str = Header(None, alias="X-Device-Id")):
        if not _db_ok():
            return _no_db()
        did = device_id or "unknown"
        dev = await get_device(did)
        if not dev or not dev.get("accounts"):
            return {"error": "No accounts", "trial_active": False, "can_trade": True, "demo": True, "is_new": True}
        acct = _pick_account(dev)
        ident = acct["identifier"]
        demo = bool(acct.get("demo", True))
        bot_key = _acct_key(acct)
        bal = 0.0
        if bot_pool:
            state = bot_pool.get_state(bot_key)
            if state and state.get("account") and not state["account"].get("error"):
                bal = state["account"].get("balance", 0)
        sub = await get_subscription(ident, bal, demo=demo)
        sub["demo"] = demo
        if not demo:
            await _push_live_subscription_notice(ident, sub)
        return sub

    @app.post("/api/device/subscription/check")
    async def device_subscription_check(device_id: str = Header(None, alias="X-Device-Id")):
        return await device_subscription(None, device_id=device_id)

    # ── Paystack Payment ─────────────────────────────────────────
    @app.post("/api/payment/initialize")
    async def payment_initialize(data: PaystackInitRequest, device_id: str = Header(None, alias="X-Device-Id")):
        if not _db_ok():
            return _no_db()
        did = device_id or "unknown"
        dev = await get_device(did)
        if not dev or not dev.get("accounts"):
            return JSONResponse(status_code=400, content={"error": "No accounts found"})
        acct = _pick_account(dev)
        ident = str((acct or {}).get("identifier") or "")
        demo = bool(acct.get("demo", True))
        if demo:
            return JSONResponse(status_code=400, content={"error": "Demo accounts are free and unlimited"})
        bot_key = _acct_key(acct)
        bal = 0.0
        if bot_pool:
            state = bot_pool.get_state(bot_key)
            if state and state.get("account") and not state["account"].get("error"):
                bal = state["account"].get("balance", 0)
        sub = await get_subscription(ident, bal, demo=demo)
        due = float(sub.get("unpaid_fees", 0) or 0) or float(sub.get("due_amount", 0) or 0)
        if due <= 0:
            return JSONResponse(status_code=400, content={"error": "No payment is due right now"})
        due_kobo = int(round(due * cfg.USD_TO_NGN_RATE * 100))
        if due_kobo < 5000:
            due_kobo = 5000
        if bot_pool:
            bot_pool.add_log(bot_key, f"Initializing payment of ₦{due_kobo/100:.2f}...", "INFO")
        result = await initialize_payment(data.email, due_kobo, metadata={"identifier": ident}, channels=data.channels)
        if result is None:
            if bot_pool:
                bot_pool.add_log(bot_key, "Payment gateway error", "ERROR")
            return JSONResponse(status_code=500, content={"error": "Payment gateway error"})
        if bot_pool:
            bot_pool.add_log(bot_key, "Payment link generated", "INFO")
        return {
            "authorization_url": result.get("authorization_url"),
            "reference": result.get("reference"),
            "access_code": result.get("access_code"),
        }

    @app.post("/api/payment/verify")
    async def payment_verify(data: dict):
        ref = data.get("reference", "")
        result = await verify_payment(ref)
        if result is None:
            return JSONResponse(status_code=400, content={"error": "Payment verification failed"})
        if result.get("error") == "already_processed":
            if bot_pool:
                bot_pool.add_log(ref[:12], "Duplicate verify call ignored (already processed).", "INFO")
            return {"message": "Already verified", "data": result}
        ident = result.get("identifier", "")
        amount = result.get("amount", 0)
        if bot_pool and ident:
            acct = await get_account_by_identifier(ident)
            bot_pool.add_log(_acct_key(acct), f"Payment verified (${float(result.get('amount_usd', 0) or 0):.2f}). Subscription active for 30 more days.", "INFO")
        await _restore_bot_after_payment(ident)
        return {"message": "Payment verified", "data": result}

    @app.post("/api/payment/paystack/webhook")
    async def paystack_webhook(request: Request):
        body = await request.body()
        sig = request.headers.get("x-paystack-signature", "")
        if not verify_paystack_webhook(body, sig):
            return JSONResponse(status_code=401, content={"error": "Invalid signature"})
        payload = json.loads(body)
        event = payload.get("event", "")
        data = payload.get("data", {})
        ok = await process_paystack_webhook(event, data)
        if ok:
            meta = (data.get("metadata") or {}) if isinstance(data, dict) else {}
            ident = meta.get("identifier", "")
            if ident:
                await _restore_bot_after_payment(ident)
        return {"ok": ok}


    # ── Deploy safety check ─────────────────────────────────────
    @app.get("/api/deploy/check")
    async def deploy_check():
        """Check if it's safe to deploy/restart the server.

        Returns open trade counts per bot. Deploy is safe when all bots
        have zero open positions (no risk of orphaned trades during restart).
        """
        if bot_pool is None:
            return {"safe": True, "bots": [], "message": "No bot pool — nothing to protect"}
        open_bots = []
        total_open = 0
        for ident in list(bot_pool._bots.keys()):
            try:
                state = await asyncio.to_thread(bot_pool.get_state, ident)
                if state is None:
                    continue
                bot_data = state.get("bot") or {}
                positions = bot_data.get("positions") or {}
                open_count = positions.get("open_count", 0)
                total_open += open_count
                if open_count > 0:
                    open_bots.append({
                        "identifier": ident,
                        "open_positions": open_count,
                        "state": bot_data.get("state", "UNKNOWN"),
                        "symbol": bot_data.get("symbol", ""),
                    })
            except Exception:
                pass
        safe = total_open == 0
        return {
            "safe": safe,
            "total_open_positions": total_open,
            "bots_with_positions": open_bots,
            "message": "Deploy safe — no open trades" if safe else f"BLOCKED — {total_open} open position(s) across {len(open_bots)} bot(s)",
        }

    return app
