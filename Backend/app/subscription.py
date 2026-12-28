import asyncio
import hashlib
import hmac
import json
import logging
import os
import secrets
import time
import uuid
from datetime import datetime, timedelta
from typing import Optional, Dict, List, Any

import httpx

from app import database as db_mod
from app import email_service
from app import funding
from app import identity
import config as cfg

logger = logging.getLogger("GoldScalper")

PAYSTACK_SECRET = os.getenv("PAYSTACK_SECRET_KEY", "")

_firebase_app = None

def _get_firebase_app():
    global _firebase_app
    if _firebase_app is not None:
        return _firebase_app
    try:
        import firebase_admin
        from firebase_admin import credentials
        cred_json_str = os.getenv("FIREBASE_CREDENTIALS_JSON", "")
        cred_path = os.getenv("FIREBASE_CREDENTIALS", "")
        if cred_json_str:
            import tempfile
            cred_data = json.loads(cred_json_str)
            with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
                json.dump(cred_data, f)
                f.flush()
                cred = credentials.Certificate(f.name)
                _firebase_app = firebase_admin.initialize_app(cred)
            os.unlink(f.name)
            logger.info("Firebase Admin initialized from env var")
        elif cred_path and os.path.exists(cred_path):
            cred = credentials.Certificate(cred_path)
            _firebase_app = firebase_admin.initialize_app(cred)
            logger.info("Firebase Admin initialized from %s", cred_path)
        elif firebase_admin._DEFAULT_APP_NAME not in firebase_admin._apps:
            _firebase_app = firebase_admin.initialize_app()
            logger.info("Firebase Admin initialized with default credentials")
        else:
            _firebase_app = firebase_admin.get_app()
    except Exception as e:
        logger.warning("Firebase Admin init failed: %s", e)
        _firebase_app = None
    return _firebase_app


async def _send_fcm_push(identifier: str, title: str, body: str, data: Optional[Dict] = None):
    try:
        app = _get_firebase_app()
        if app is None:
            return
        from firebase_admin import messaging as fcm
        rows = await db_mod.fetch_all(
            """SELECT f.fcm_token FROM fcm_tokens f
               JOIN accounts a ON a.device_id = f.device_id
               WHERE a.identifier = :ident OR a.client_id = :ident""",
            {"ident": identifier},
        )
        if not rows:
            return
        tokens = [r["fcm_token"] for r in rows if r.get("fcm_token")]
        if not tokens:
            return
        message = fcm.MulticastMessage(
            notification=fcm.Notification(title=title, body=body),
            data={k: str(v) for k, v in (data or {}).items()},
            tokens=tokens,
        )
        response = fcm.send_each(message)
        logger.info("FCM push sent: %d success, %d failed out of %d",
                     response.success_count, response.failure_count, len(tokens))
    except Exception as e:
        logger.debug("FCM push failed: %s", e)


# ── Device tracking (async DB) ──────────────────────────────────

_device_cache: Dict[str, Dict] = {}
_device_cache_ts: Dict[str, float] = {}
_DEVICE_CACHE_TTL = 5.0


def _invalidate_device_cache(device_id: Optional[str] = None) -> None:
    if device_id is None:
        _device_cache.clear()
        _device_cache_ts.clear()
        return
    _device_cache.pop(device_id, None)
    _device_cache_ts.pop(device_id, None)


async def _cached_device(device_id: str, force: bool = False) -> Optional[Dict]:
    now = time.time()
    if not force:
        cached = _device_cache.get(device_id)
        ts = _device_cache_ts.get(device_id, 0)
        if cached is not None and now - ts < _DEVICE_CACHE_TTL:
            return cached
    row = await db_mod.fetch_one(
        "SELECT * FROM devices WHERE device_id = :did", {"did": device_id}
    )
    if row is None:
        _invalidate_device_cache(device_id)
        return None
    rows = await db_mod.fetch_all(
        "SELECT * FROM accounts WHERE device_id = :did ORDER BY active DESC, (account_id IS NOT NULL) DESC, account_id DESC, identifier DESC",
        {"did": device_id},
    )
    data = dict(row) | {"accounts": [dict(a) for a in rows]}
    _device_cache[device_id] = data
    _device_cache_ts[device_id] = now
    return data


async def ensure_device(device_id: str) -> Dict:
    row = await db_mod.fetch_one(
        "SELECT * FROM devices WHERE device_id = :did", {"did": device_id}
    )
    if row:
        account_rows = await db_mod.fetch_all(
            "SELECT * FROM accounts WHERE device_id = :did ORDER BY active DESC, (account_id IS NOT NULL) DESC, account_id DESC, identifier DESC",
            {"did": device_id},
        )
        _invalidate_device_cache(device_id)
        return dict(row) | {"accounts": [dict(a) for a in account_rows]}

    now = datetime.utcnow().isoformat()
    await db_mod.execute(
        "INSERT INTO devices (device_id, first_seen) VALUES (:did, :fs)",
        {"did": device_id, "fs": now},
    )
    _invalidate_device_cache(device_id)
    return {"device_id": device_id, "first_seen": now, "accounts": []}


async def get_device(device_id: str, force: bool = False) -> Optional[Dict]:
    return await _cached_device(device_id, force=force)


async def get_accounts(device_id: str) -> List[Dict]:
    rows = await db_mod.fetch_all(
        "SELECT * FROM accounts WHERE device_id = :did ORDER BY active DESC, (account_id IS NOT NULL) DESC, account_id DESC, identifier DESC",
        {"did": device_id},
    )
    out = [dict(r) for r in rows]
    for a in out:
        if not a.get("account_id") and a.get("identifier"):
            aid = await ensure_account_id(a["identifier"], device_id=device_id)
            if aid:
                a["account_id"] = aid
    return out


async def add_account(device_id: str, api_key: str, identifier: str, password: str,
                      demo: bool = True, client_id: Optional[str] = None) -> bool:
    _device_cache.pop(device_id, None)
    ident = (identifier or "").strip().lower()
    cid = (client_id or "").strip() or None
    if not ident:
        return False
    await ensure_device(device_id)

    same_row = await db_mod.fetch_one(
        "SELECT * FROM accounts WHERE device_id = :did AND identifier = :id LIMIT 1",
        {"did": device_id, "id": ident},
    )
    if same_row is not None:
        source = same_row
    elif cid:
        source = await db_mod.fetch_one(
            """SELECT * FROM accounts
               WHERE identifier = :id OR client_id = :cid
               ORDER BY CASE WHEN identifier = :id THEN 0 ELSE 1 END, active DESC
               LIMIT 1""",
            {"id": ident, "cid": cid},
        )
    else:
        source = await db_mod.fetch_one(
            """SELECT * FROM accounts
               WHERE identifier = :id
               ORDER BY active DESC
               LIMIT 1""",
            {"id": ident},
        )

    account_id = (source.get("account_id") if source else None) or None
    cid = cid or ((source.get("client_id") if source else None) or None)
    active = int((source.get("active", 0) if source else 0) or 0)
    if same_row is not None:
        active = int(same_row.get("active", 0) or 0)

    if not account_id:
        for _ in range(20):
            candidate = generate_account_id()
            exists = await db_mod.fetch_one("SELECT 1 FROM accounts WHERE account_id = :aid LIMIT 1", {"aid": candidate})
            if not exists:
                account_id = candidate
                break
        if not account_id:
            account_id = generate_account_id()

    await db_mod.execute(
        """INSERT INTO accounts (device_id, api_key, identifier, password, demo, active, account_id, client_id)
           VALUES (:did, :ak, :id, :pw, :dm, :act, :aid, :cid)
           ON CONFLICT (device_id, identifier)
           DO UPDATE SET api_key = EXCLUDED.api_key,
                         password = EXCLUDED.password,
                         demo = EXCLUDED.demo,
                         active = CASE WHEN accounts.active = 1 THEN 1 ELSE EXCLUDED.active END,
                         account_id = COALESCE(accounts.account_id, EXCLUDED.account_id),
                         client_id = COALESCE(EXCLUDED.client_id, accounts.client_id)""",
        {"did": device_id, "ak": api_key, "id": ident, "pw": password,
         "dm": int(demo), "act": active, "aid": account_id, "cid": cid},
    )

    if cid:
        try:
            await db_mod.execute(
                """UPDATE accounts SET client_id = :cid,
                          account_id = COALESCE(account_id, :aid)
                   WHERE identifier = :id OR client_id = :cid""",
                {"cid": cid, "aid": account_id, "id": ident},
            )
        except Exception:
            pass
    identity.invalidate(ident)
    if cid:
        identity.invalidate(cid)
    await ensure_account_id(ident, device_id=device_id, client_id=cid)
    _device_cache.pop(device_id, None)
    return True


async def detach_account(device_id: str, identifier: str) -> bool:
    """Detach account from a device without deleting credentials or stopping bot.

    This is used for logout/disconnect on one device while keeping the account
    restorable by email and keeping active/running state intact.
    """
    _device_cache.pop(device_id, None)
    ident = (identifier or "").strip().lower()
    row = await db_mod.fetch_one(
        "SELECT * FROM accounts WHERE device_id = :did AND identifier = :id LIMIT 1",
        {"did": device_id, "id": ident},
    )
    if row is None:
        return False

    detached_device = f"detached:{ident}"
    # Keep a single detached credentials row per identifier for future restore.
    existing_detached = await db_mod.fetch_one(
        "SELECT 1 FROM accounts WHERE device_id = :did AND identifier = :id LIMIT 1",
        {"did": detached_device, "id": ident},
    )
    if existing_detached is None:
        await db_mod.execute(
            """INSERT INTO accounts (device_id, api_key, identifier, password, demo, active, account_id, client_id)
               VALUES (:ndid, :ak, :id, :pw, :dm, :act, :aid, :cid)""",
            {"ndid": detached_device, "ak": row.get("api_key"), "id": ident,
             "pw": row.get("password"), "dm": int(row.get("demo", True)),
             "act": int(row.get("active", 0) or 0), "aid": row.get("account_id"),
             "cid": row.get("client_id")},
        )
    else:
        await db_mod.execute(
            """UPDATE accounts
               SET api_key = :ak, password = :pw, demo = :dm,
                   active = CASE WHEN active = 1 THEN 1 ELSE :act END,
                   account_id = COALESCE(account_id, :aid),
                   client_id = COALESCE(:cid, client_id)
               WHERE device_id = :ndid AND identifier = :id""",
            {"ndid": detached_device, "ak": row.get("api_key"), "id": ident,
             "pw": row.get("password"), "dm": int(row.get("demo", True)),
             "act": int(row.get("active", 0) or 0), "aid": row.get("account_id"),
             "cid": row.get("client_id")},
        )

    await db_mod.execute(
        "DELETE FROM accounts WHERE device_id = :did AND identifier = :id",
        {"did": device_id, "id": ident},
    )
    identity.invalidate(ident)
    return True


async def remove_account(device_id: str, identifier: str) -> bool:
    # Backward-compatible name; now detaches instead of deleting credentials.
    return await detach_account(device_id, identifier)


async def set_account_active(identifier: str, active: bool,
                             demo: Optional[bool] = None):
    ident = (identifier or "").strip().lower()
    if active and demo is not None:
        await db_mod.execute(
            "UPDATE accounts SET active = 0 WHERE identifier = :id AND demo != :dm",
            {"id": ident, "dm": int(bool(demo))},
        )
        await db_mod.execute(
            "UPDATE accounts SET active = :act WHERE identifier = :id AND demo = :dm",
            {"act": int(active), "id": ident, "dm": int(bool(demo))},
        )
    else:
        await db_mod.execute(
            "UPDATE accounts SET active = :act WHERE identifier = :id",
            {"act": int(active), "id": ident},
        )
    _invalidate_device_cache()


async def get_account_by_identifier(identifier: str) -> Optional[Dict]:
    ident = (identifier or "").strip().lower()
    row = await db_mod.fetch_one(
        """SELECT api_key, identifier, password, demo, active, account_id, client_id, device_id
           FROM accounts
           WHERE identifier = :id OR client_id = :id
           ORDER BY CASE WHEN identifier = :id THEN 0 ELSE 1 END,
                    CASE WHEN device_id LIKE 'detached:%' THEN 1 ELSE 0 END,
                    active DESC,
                    (client_id IS NOT NULL AND client_id <> '') DESC
           LIMIT 1""",
        {"id": ident},
    )
    return dict(row) if row else None


async def get_account_by_client_id(client_id: str) -> Optional[Dict]:
    cid = (client_id or "").strip()
    if not cid:
        return None
    row = await db_mod.fetch_one(
        """SELECT api_key, identifier, password, demo, active, account_id, client_id, device_id
           FROM accounts
           WHERE client_id = :cid
           ORDER BY CASE WHEN active = 1 THEN 0 ELSE 1 END,
                    CASE WHEN device_id LIKE 'detached:%' THEN 1 ELSE 0 END
           LIMIT 1""",
        {"cid": cid},
    )
    return dict(row) if row else None


async def update_credentials_by_client_id(client_id: str, api_key: str,
                                          password: str, demo: bool) -> None:
    cid = (client_id or "").strip()
    if not cid:
        return
    await db_mod.execute(
        """UPDATE accounts SET api_key = :ak, password = :pw, demo = :dm
           WHERE client_id = :cid""",
        {"ak": api_key, "pw": password, "dm": int(demo), "cid": cid},
    )
    _invalidate_device_cache()
    identity.invalidate(cid)


async def delete_device_account(device_id: str, identifier: str) -> None:
    ident = (identifier or "").strip().lower()
    if not ident:
        return
    await db_mod.execute(
        "DELETE FROM accounts WHERE device_id = :did AND identifier = :id",
        {"did": device_id, "id": ident},
    )
    _invalidate_device_cache(device_id)
    identity.invalidate(ident)


async def get_active_accounts() -> List[Dict]:
    rows = await db_mod.fetch_all(
        """SELECT DISTINCT identifier, api_key, password, demo, account_id, client_id, device_id
           FROM accounts WHERE active = 1
           ORDER BY CASE WHEN device_id LIKE 'detached:%' THEN 1 ELSE 0 END,
                    CASE WHEN client_id IS NULL OR client_id = '' THEN 1 ELSE 0 END,
                    identifier DESC"""
    )
    return [dict(r) for r in rows]


async def restore_device_by_capital_id(identifier: str, new_device_id: str,
                                       client_id: Optional[str] = None) -> Optional[Dict]:
    _device_cache.pop(new_device_id, None)
    cid = (client_id or "").strip() or None
    ident = (identifier or "").strip().lower()
    if not ident:
        return None

    if cid:
        source = await db_mod.fetch_one(
            """SELECT device_id, api_key, identifier, password, demo, active, account_id, client_id
               FROM accounts
               WHERE identifier = :id OR client_id = :cid
                ORDER BY CASE WHEN identifier = :id THEN 0 ELSE 1 END,
                         CASE WHEN device_id = :ndid THEN 0 ELSE 1 END,
                        active DESC,
                        (account_id IS NOT NULL) DESC,
                        account_id DESC,
                         identifier DESC
                LIMIT 1""",
            {"id": ident, "cid": cid, "ndid": new_device_id},
        )
    else:
        source = await db_mod.fetch_one(
            """SELECT device_id, api_key, identifier, password, demo, active, account_id, client_id
               FROM accounts
               WHERE identifier = :id
                ORDER BY CASE WHEN device_id = :ndid THEN 0 ELSE 1 END,
                        active DESC,
                        (account_id IS NOT NULL) DESC,
                        account_id DESC,
                         identifier DESC
                LIMIT 1""",
            {"id": ident, "ndid": new_device_id},
        )
    if source is None:
        return None

    await ensure_device(new_device_id)
    current = await db_mod.fetch_one(
        "SELECT * FROM accounts WHERE device_id = :ndid AND identifier = :id LIMIT 1",
        {"ndid": new_device_id, "id": ident},
    )

    account_id = (source.get("account_id") or (current or {}).get("account_id"))
    if not account_id:
        for _ in range(20):
            candidate = generate_account_id()
            exists = await db_mod.fetch_one(
                "SELECT 1 FROM accounts WHERE account_id = :aid LIMIT 1", {"aid": candidate}
            )
            if not exists:
                account_id = candidate
                break
        if not account_id:
            account_id = generate_account_id()

    cid = cid or source.get("client_id") or ((current or {}).get("client_id"))
    active = int(source.get("active", 0) or 0)
    if current is not None:
        active = int(current.get("active", 0) or 0) or active

    await db_mod.execute(
        """INSERT INTO accounts (device_id, api_key, identifier, password, demo, active, account_id, client_id)
           VALUES (:ndid, :ak, :id, :pw, :dm, :act, :aid, :cid)
           ON CONFLICT (device_id, identifier)
           DO UPDATE SET api_key = EXCLUDED.api_key,
                         password = EXCLUDED.password,
                         demo = EXCLUDED.demo,
                         active = CASE WHEN accounts.active = 1 THEN 1 ELSE EXCLUDED.active END,
                         account_id = COALESCE(accounts.account_id, EXCLUDED.account_id),
                         client_id = COALESCE(EXCLUDED.client_id, accounts.client_id)""",
        {"ndid": new_device_id, "ak": source["api_key"], "id": ident,
         "pw": source["password"], "dm": int(source.get("demo", True)),
         "act": active, "aid": account_id, "cid": cid},
    )

    if cid:
        try:
            await db_mod.execute(
                """UPDATE accounts SET client_id = :cid,
                          account_id = COALESCE(account_id, :aid)
                   WHERE identifier = :id OR client_id = :cid""",
                {"cid": cid, "aid": account_id, "id": ident},
            )
        except Exception:
            pass

    identity.invalidate(ident)
    if cid:
        identity.invalidate(cid)
    _device_cache.pop(new_device_id, None)
    return await get_device(new_device_id, force=True)


# ── Subscription / Trial / 30-Day Profit Tracking ─────────────────

PERIOD_DAYS = 30
TRIAL_TRADE_DAYS_REQUIRED = 30
# Legacy alias (calendar-based trials created before trade-day mode).
TRIAL_BUSINESS_DAYS = 30


def _add_business_days(start: datetime, days: int) -> datetime:
    d = start
    added = 0
    while added < days:
        d += timedelta(days=1)
        if d.weekday() < 5:
            added += 1
    return d


def _business_days_remaining(end: datetime, now: datetime) -> int:
    if now >= end:
        return 0
    cur = now.replace(hour=0, minute=0, second=0, microsecond=0)
    end_day = end.replace(hour=0, minute=0, second=0, microsecond=0)
    count = 0
    while cur < end_day:
        cur += timedelta(days=1)
        if cur.weekday() < 5:
            count += 1
    return max(count, 0)


async def _get_sub_record(identifier: str) -> Optional[Dict]:
    identifier = await identity.canonicalize(identifier)
    row = await db_mod.fetch_one(
        "SELECT * FROM subscriptions WHERE identifier = :id", {"id": identifier}
    )
    if row is None:
        return None
    record = dict(row)
    period_rows = await db_mod.fetch_all(
        "SELECT * FROM monthly_periods WHERE identifier = :id ORDER BY period_start",
        {"id": identifier},
    )
    record["monthly_periods"] = [dict(p) for p in period_rows]
    return record


async def _save_sub_record(record: Dict):
    ident = record["identifier"]
    await db_mod.execute(
        """INSERT INTO subscriptions (identifier, first_connected_at, trial_end, subscribed, subscription_end, paid_amount)
           VALUES (:id, :fca, :te, :sub, :se, :pa)
           ON CONFLICT (identifier)
           DO UPDATE SET first_connected_at = :fca2, trial_end = :te2, subscribed = :sub2,
                         subscription_end = :se2, paid_amount = :pa2""",
        {"id": ident, "fca": record.get("first_connected_at"), "te": record.get("trial_end"),
         "sub": int(record.get("subscribed", False)), "se": record.get("subscription_end"),
         "pa": record.get("paid_amount", 0.0),
         "fca2": record.get("first_connected_at"), "te2": record.get("trial_end"),
         "sub2": int(record.get("subscribed", False)), "se2": record.get("subscription_end"),
         "pa2": record.get("paid_amount", 0.0)},
    )

    for p in record.get("monthly_periods", []):
        await db_mod.execute(
            """INSERT INTO monthly_periods (identifier, period_start, period_end, starting_balance,
               ending_balance, net_deposits, cumulative_profit, fee_15pct, fee_paid, paid_at)
               VALUES (:id, :ps, :pe, :sb, :eb, :nd, :cp, :fp, :fpd, :pa)
               ON CONFLICT (identifier, period_start)
               DO UPDATE SET period_end = :pe2, ending_balance = :eb2, net_deposits = :nd2,
                             cumulative_profit = :cp2, fee_15pct = :fp2, fee_paid = :fpd2,
                             paid_at = :pa2""",
            {"id": ident, "ps": p["period_start"], "pe": p.get("period_end"),
             "sb": p.get("starting_balance"), "eb": p.get("ending_balance"),
             "nd": p.get("net_deposits", 0.0),
             "cp": p.get("cumulative_profit", 0.0), "fp": p.get("fee_15pct", 0.0),
             "fpd": int(p.get("fee_paid", False)), "pa": p.get("paid_at"),
             "pe2": p.get("period_end"), "eb2": p.get("ending_balance"),
             "nd2": p.get("net_deposits", 0.0),
             "cp2": p.get("cumulative_profit", 0.0), "fp2": p.get("fee_15pct", 0.0),
             "fpd2": int(p.get("fee_paid", False)), "pa2": p.get("paid_at")},
        )


async def _ensure_current_period(
    record: Dict,
    current_balance: float,
    deposit_fetcher=None,
    now: Optional[datetime] = None,
):
    """Maintain the rolling 30-day billing periods.

    Profit is measured as ``balance change minus net external funding`` so a
    deposit/withdrawal never inflates or deflates the 15% fee.  When a period
    boundary is reached the old period is finalised using funding since its own
    start, and the new period restarts from the balance observed *now* — the
    detection moment — so no window is counted twice.
    """
    now = now or datetime.utcnow()
    periods = record.setdefault("monthly_periods", [])

    async def _dep(start: datetime, end: datetime, fallback: float) -> float:
        if deposit_fetcher is None:
            return fallback
        try:
            value = await deposit_fetcher(start, end)
            return float(value) if value is not None else fallback
        except Exception:
            return fallback

    if not periods:
        fc = record.get("first_connected_at")
        period_start = datetime.fromisoformat(fc) if fc else now
        periods.append({
            "period_start": period_start.isoformat(),
            "period_end": None,
            "starting_balance": current_balance,
            "ending_balance": None,
            "net_deposits": 0.0,
            "cumulative_profit": 0.0,
            "fee_15pct": 0.0,
            "fee_paid": False,
            "paid_at": None,
        })
        return

    current = periods[-1]
    period_start = datetime.fromisoformat(current["period_start"])
    prev_dep = float(current.get("net_deposits") or 0.0)

    # A record created without a real starting balance (e.g. restored at startup
    # with balance 0) would make the whole existing equity look like profit.
    # Anchor the baseline to the first balance we actually observe; funding
    # before that moment is capital, never trading profit.
    if not current.get("starting_balance") or float(current.get("starting_balance") or 0) <= 0:
        current["starting_balance"] = current_balance
        current["net_deposits"] = 0.0
        current["cumulative_profit"] = 0.0
        current["fee_15pct"] = 0.0
        return

    if now >= period_start + timedelta(days=PERIOD_DAYS):
        dep = await _dep(period_start, now, prev_dep)
        current["period_end"] = now.isoformat()
        current["ending_balance"] = current_balance
        current["net_deposits"] = round(dep, 2)
        profit = (current_balance - current["starting_balance"]) - dep
        current["cumulative_profit"] = round(profit, 2)
        current["fee_15pct"] = round(profit * 0.15, 2) if profit > 0 else 0.0

        periods.append({
            "period_start": now.isoformat(),
            "period_end": None,
            "starting_balance": current_balance,
            "ending_balance": None,
            "net_deposits": 0.0,
            "cumulative_profit": 0.0,
            "fee_15pct": 0.0,
            "fee_paid": False,
            "paid_at": None,
        })
    else:
        dep = await _dep(period_start, now, prev_dep)
        current["net_deposits"] = round(dep, 2)
        profit = (current_balance - current["starting_balance"]) - dep
        current["cumulative_profit"] = round(profit, 2)
        current["fee_15pct"] = round(profit * 0.15, 2) if profit > 0 else 0.0


async def record_trade_day(identifier: str, when: Optional[datetime] = None) -> int:
    """Record that a live trade was placed on this UTC day. Returns total qualifying days."""
    identifier = await identity.canonicalize(identifier)
    dt = when or datetime.utcnow()
    day = dt.date().isoformat()
    now = dt.isoformat()
    try:
        await db_mod.execute(
            """INSERT INTO trial_trade_days (identifier, day, placed_at)
               VALUES (:id, :day, :ts)
               ON CONFLICT (identifier, day) DO NOTHING""",
            {"id": identifier, "day": day, "ts": now},
        )
    except Exception:
        pass
    return await get_trial_trade_day_count(identifier)


async def get_trial_trade_day_count(identifier: str) -> int:
    identifier = await identity.canonicalize(identifier)
    row = await db_mod.fetch_one(
        "SELECT COUNT(*) AS c FROM trial_trade_days WHERE identifier = :id",
        {"id": identifier},
    )
    if not row:
        return 0
    return int(row.get("c") or 0)


async def start_trial(identifier: str, balance: float) -> bool:
    """Create the live trial record if none exists.

    Live trial = 30 qualifying trading days. A day counts only when the bot
    places at least one live trade on that account (recorded via
    record_trade_day). Trial end is dynamic (no fixed calendar end).
    Returns True when a new trial was actually created. Demo accounts are
    free/unlimited and never get a trial record.
    """
    identifier = await identity.canonicalize(identifier)
    existing = await _get_sub_record(identifier)
    if existing:
        return False
    now = datetime.utcnow()
    record = {
        "identifier": identifier,
        "first_connected_at": now.isoformat(),
        "trial_end": None,
        "subscribed": False,
        "subscription_end": None,
        "paid_amount": 0.0,
        "monthly_periods": [
            {
                "period_start": now.isoformat(),
                "period_end": None,
                "starting_balance": balance,
                "ending_balance": None,
                "net_deposits": 0.0,
                "cumulative_profit": 0.0,
                "fee_15pct": 0.0,
                "fee_paid": False,
                "paid_at": None,
            }
        ],
    }
    await _save_sub_record(record)
    return True


async def get_subscription(identifier: str, current_balance: float = 0.0, demo: bool = False) -> Dict:
    identifier = await identity.canonicalize(identifier)
    record = await _get_sub_record(identifier)
    now = datetime.utcnow()

    empty = {
        "trial_active": False,
        "trial_end": None,
        "subscribed": False,
        "subscription_end": None,
        "due_amount": 0.0,
        "unpaid_fees": 0.0,
        "days_remaining": 0,
        "can_trade": True,
        "is_new": True,
        "monthly_periods": [],
        "current_month_profit": 0.0,
        "current_month_fee": 0.0,
        "demo": bool(demo),
        "trial_trade_days_used": 0,
        "trial_trade_days_required": TRIAL_TRADE_DAYS_REQUIRED,
        "trial_mode": "trade_days",
    }

    # Demo accounts are free and unlimited - never gated by trial/fees.
    if demo:
        return {
            **empty,
            "is_new": record is None,
            "demo": True,
            "can_trade": True,
            "trial_active": False,
            "trial_end": None,
            "subscribed": False,
            "subscription_end": None,
            "monthly_periods": [],
            "current_month_profit": 0.0,
            "current_month_fee": 0.0,
            "unpaid_fees": 0.0,
            "due_amount": 0.0,
            "total_pnl": 0.0,
            "total_deposits": 0.0,
        }

    if record is None:
        return empty

    if current_balance > 0:
        async def _deposit_fetcher(start: datetime, end: datetime):
            return await funding.net_deposits(identifier, start, end)

        await _ensure_current_period(record, current_balance, _deposit_fetcher)
        await _save_sub_record(record)

    periods = record.get("monthly_periods", [])
    current = periods[-1] if periods else {}

    due = 0.0
    if record.get("trial_end"):
        trial_end_dt = datetime.fromisoformat(record["trial_end"])
        if now >= trial_end_dt:
            for p in periods:
                if p.get("period_end") and not p.get("fee_paid") and p.get("fee_15pct", 0) > 0:
                    due += p["fee_15pct"]
            due = round(due, 2)

    if record.get("subscribed") and record.get("subscription_end"):
        sub_end_dt = datetime.fromisoformat(record["subscription_end"])
        if now < sub_end_dt:
            dr = (sub_end_dt - now).days
            return {
                "trial_active": False,
                "trial_end": record.get("trial_end"),
                "subscribed": True,
                "subscription_end": record["subscription_end"],
                "due_amount": due,
                "unpaid_fees": due,
                "days_remaining": dr,
                "can_trade": True,
                "is_new": False,
                "monthly_periods": periods,
                "current_month_profit": current.get("cumulative_profit", 0.0),
                "current_month_fee": current.get("fee_15pct", 0.0),
                "demo": False,
                "trial_trade_days_used": 0,
                "trial_trade_days_required": TRIAL_TRADE_DAYS_REQUIRED,
                "trial_mode": "subscription",
            }

    trial_end_str = record.get("trial_end")
    if trial_end_str:
        trial_end_dt = datetime.fromisoformat(trial_end_str)
        if now < trial_end_dt:
            dr = _business_days_remaining(trial_end_dt, now)
            return {
                "trial_active": True,
                "trial_end": trial_end_str,
                "subscribed": False,
                "subscription_end": None,
                "due_amount": 0.0,
                "unpaid_fees": 0.0,
                "days_remaining": dr,
                "can_trade": True,
                "is_new": False,
                "monthly_periods": periods,
                "current_month_profit": current.get("cumulative_profit", 0.0),
                "current_month_fee": current.get("fee_15pct", 0.0),
                "demo": False,
                "trial_mode": "calendar",
            }

    # Trade-day trial: a day counts only when bot placed >=1 live trade.
    used_days = await get_trial_trade_day_count(identifier)
    remaining_days = max(TRIAL_TRADE_DAYS_REQUIRED - used_days, 0)
    if remaining_days > 0:
        return {
            "trial_active": True,
            "trial_end": None,
            "subscribed": False,
            "subscription_end": None,
            "due_amount": 0.0,
            "unpaid_fees": 0.0,
            "days_remaining": remaining_days,
            "can_trade": True,
            "is_new": False,
            "monthly_periods": periods,
            "current_month_profit": current.get("cumulative_profit", 0.0),
            "current_month_fee": current.get("fee_15pct", 0.0),
            "demo": False,
            "trial_trade_days_used": used_days,
            "trial_trade_days_required": TRIAL_TRADE_DAYS_REQUIRED,
            "trial_mode": "trade_days",
        }

    return {
        "trial_active": False,
        "trial_end": record.get("trial_end"),
        "subscribed": record.get("subscribed", False),
        "subscription_end": record.get("subscription_end"),
        "due_amount": due,
        "unpaid_fees": due,
        "days_remaining": 0,
        "can_trade": due == 0.0,
        "is_new": False,
        "monthly_periods": periods,
        "current_month_profit": current.get("cumulative_profit", 0.0),
        "current_month_fee": current.get("fee_15pct", 0.0),
        "demo": False,
        "trial_trade_days_used": used_days,
        "trial_trade_days_required": TRIAL_TRADE_DAYS_REQUIRED,
        "trial_mode": "trade_days",
    }


async def can_start_live(identifier: str, current_balance: float = 0.0, demo: bool = False) -> bool:
    sub = await get_subscription(identifier, current_balance, demo=demo)
    return sub["can_trade"]


# ── Paystack ──────────────────────────────────────────────────────

PAYSTACK_BASE = "https://api.paystack.co"


def _paystack_headers() -> Dict:
    return {
        "Authorization": f"Bearer {PAYSTACK_SECRET}",
        "Content-Type": "application/json",
    }


def verify_paystack_webhook(body: bytes, signature: str) -> bool:
    if not PAYSTACK_SECRET or not signature:
        return False
    expected = hmac.new(PAYSTACK_SECRET.encode(), body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, signature)


async def _is_payment_processed(reference: str) -> bool:
    ref = (reference or "").strip()
    if not ref:
        return False
    row = await db_mod.fetch_one(
        "SELECT ref_key FROM processed_payments WHERE ref_key = :ref LIMIT 1",
        {"ref": ref},
    )
    return row is not None


async def _mark_payment_processed(reference: str, identifier: str, gateway: str, amount: float):
    ref = (reference or "").strip()
    if not ref:
        return
    await db_mod.execute(
        """INSERT INTO processed_payments (ref_key, identifier, gateway, amount, processed_at)
           VALUES (:ref, :id, :gw, :amt, :ts)
           ON CONFLICT (ref_key) DO NOTHING""",
        {
            "ref": ref,
            "id": (identifier or "").strip().lower(),
            "gw": gateway,
            "amt": float(amount or 0),
            "ts": datetime.utcnow().isoformat(),
        },
    )


async def initialize_payment(email: str, amount_kobo: int, metadata: Dict = None, channels: List[str] = None, currency: str = "NGN") -> Optional[Dict]:
    if not PAYSTACK_SECRET:
        return None
    try:
        body = {"email": email, "amount": amount_kobo, "currency": currency}
        if metadata:
            body["metadata"] = metadata
        if channels:
            body["channels"] = channels
        async with httpx.AsyncClient(timeout=15) as client:
            r = await client.post(f"{PAYSTACK_BASE}/transaction/initialize", headers=_paystack_headers(), json=body)
        if r.is_success:
            return r.json().get("data")
    except Exception:
        pass
    return None


async def verify_payment(reference: str) -> Optional[Dict]:
    if not PAYSTACK_SECRET:
        return None
    if await _is_payment_processed(reference):
        return {"error": "already_processed"}
    try:
        async with httpx.AsyncClient(timeout=15) as client:
            r = await client.get(f"{PAYSTACK_BASE}/transaction/verify/{reference}", headers=_paystack_headers())
        if not r.is_success:
            return None
        data = r.json().get("data", {})
        if data.get("status") != "success":
            return None
        meta = data.get("metadata", {}) or {}
        identifier = (meta.get("identifier", "") or "").strip().lower()
        amount_raw = float(data.get("amount", 0)) / 100
        currency = str(data.get("currency") or "NGN").upper()
        if currency == "NGN":
            rate = float(getattr(cfg, "USD_TO_NGN_RATE", 1500.0) or 1500.0)
            amount_paid_usd = round(amount_raw / rate, 2) if rate > 0 else round(amount_raw, 2)
        else:
            amount_paid_usd = round(amount_raw, 2)
        amount_paid_ngn = round(amount_raw, 2) if currency == "NGN" else round(amount_paid_usd * float(getattr(cfg, "USD_TO_NGN_RATE", 1500.0) or 1500.0), 2)

        record = await _get_sub_record(identifier) if identifier else None
        if record:
            record["paid_amount"] = round(float(record.get("paid_amount", 0) or 0) + amount_paid_usd, 2)
            record["subscribed"] = True
            existing_end = record.get("subscription_end")
            if existing_end and datetime.fromisoformat(existing_end) > datetime.utcnow():
                record["subscription_end"] = (datetime.fromisoformat(existing_end) + timedelta(days=30)).isoformat()
            else:
                record["subscription_end"] = (datetime.utcnow() + timedelta(days=30)).isoformat()
            remaining = amount_paid_usd
            for p in record.get("monthly_periods", []):
                if not p.get("fee_paid") and p.get("fee_15pct", 0) > 0:
                    if remaining >= float(p["fee_15pct"] or 0):
                        p["fee_paid"] = True
                        p["paid_at"] = datetime.utcnow().isoformat()
                        remaining = round(remaining - float(p["fee_15pct"] or 0), 2)
                    else:
                        break
            await _save_sub_record(record)
            await _mark_payment_processed(reference, identifier, "paystack", amount_paid_usd)
            try:
                await email_service.email_billing_payment_received(
                    identifier, amount_paid_usd, record.get("subscription_end") or "")
            except Exception as e:
                logger.debug("Payment email (paystack) failed: %s", e)

        return {
            "identifier": identifier,
            "amount": amount_paid_ngn,
            "amount_usd": amount_paid_usd,
            "currency": currency,
            "subscription_end": record["subscription_end"] if record else None,
        }
    except Exception:
        pass
    return None


async def process_paystack_webhook(event: str, data: dict) -> bool:
    if event != "charge.success":
        return False
    reference = data.get("reference", "")
    if not reference or await _is_payment_processed(reference):
        return False
    result = await verify_payment(reference)
    return result is not None and "error" not in result




ACCOUNT_ID_PREFIX = "QFX"
ACCOUNT_ID_DIGITS = 11


def generate_account_id() -> str:
    return f"{ACCOUNT_ID_PREFIX}{secrets.randbelow(10 ** ACCOUNT_ID_DIGITS):0{ACCOUNT_ID_DIGITS}d}"


async def ensure_account_id(identifier: str, device_id: Optional[str] = None,
                            client_id: Optional[str] = None) -> Optional[str]:
    ident = (identifier or "").strip().lower()
    if not ident:
        return None
    cid = (client_id or "").strip()
    params = {"id": ident}
    where = "identifier = :id"
    if cid:
        where = "(identifier = :id OR client_id = :cid)"
        params["cid"] = cid
    if device_id:
        params["did"] = device_id
        where += " AND device_id = :did"
    row = await db_mod.fetch_one(
        f"SELECT account_id FROM accounts WHERE {where} AND account_id IS NOT NULL AND account_id != '' LIMIT 1",
        params,
    )
    if row and row.get("account_id"):
        return str(row["account_id"])
    for _ in range(20):
        candidate = generate_account_id()
        exists = await db_mod.fetch_one("SELECT 1 FROM accounts WHERE account_id = :aid LIMIT 1", {"aid": candidate})
        if exists:
            continue
        await db_mod.execute(
            f"UPDATE accounts SET account_id = :aid WHERE {where} AND (account_id IS NULL OR account_id = '')",
            {**params, "aid": candidate},
        )
        row2 = await db_mod.fetch_one(
            f"SELECT account_id FROM accounts WHERE {where} AND account_id = :aid LIMIT 1",
            {**params, "aid": candidate},
        )
        if row2 and row2.get("account_id"):
            return str(row2["account_id"])
    return None
# ── Notifications ────────────────────────────────────────────────

_main_loop = None

def set_main_loop(loop):
    global _main_loop
    _main_loop = loop


def _schedule_on_main(coro):
    """Schedule a coroutine on the main event loop (for cross-thread DB access)."""
    import asyncio
    loop = _main_loop
    if loop is None or loop.is_closed():
        return
    try:
        running_loop = asyncio.get_running_loop()
    except RuntimeError:
        running_loop = None
    if running_loop is loop:
        return None
    return asyncio.run_coroutine_threadsafe(coro, loop)


async def create_notification(identifier: str, ntype: str, title: str, message: str, data: Optional[Dict] = None):
    import asyncio
    identifier = await identity.canonicalize(identifier)
    nid = uuid.uuid4().hex
    values = {
        "nid": nid,
        "ident": identifier,
        "type": ntype,
        "title": title,
        "msg": message,
        "data": json.dumps(data) if data else None,
        "ca": datetime.utcnow().isoformat(),
    }
    sql = """INSERT INTO notifications (id, identifier, type, title, message, data, created_at)
             VALUES (:nid, :ident, :type, :title, :msg, :data, :ca)"""
    try:
        future = _schedule_on_main(db_mod.execute(sql, values))
        if future is not None:
            await asyncio.wrap_future(future)
        else:
            await db_mod.execute(sql, values)
    except Exception as e:
        logger.warning("DB notification insert failed: %s", e)

    # User email prefs gate both channels: allow_push controls FCM, and
    # transactional types (trade + news) are mirrored to email when allowed.
    try:
        prefs = await email_service.get_email_prefs(identifier)
    except Exception:
        prefs = {}
    if prefs.get("allow_push", True):
        try:
            future = _schedule_on_main(_send_fcm_push(identifier, title, message, data))
            if future is None:
                asyncio.create_task(_send_fcm_push(identifier, title, message, data))
        except Exception:
            pass
    if ntype in ("trade_open", "trade_close", "news_alert"):
        try:
            await email_service.email_trade_alert(identifier, title, message)
        except Exception as e:
            logger.debug("Email trade alert mirror failed: %s", e)


async def get_notifications(identifier: str, limit: int = 50) -> List[Dict]:
    identifier = await identity.canonicalize(identifier)
    rows = await db_mod.fetch_all(
        """SELECT id, type, title, message, data, is_read, created_at
           FROM notifications WHERE identifier = :ident
           ORDER BY created_at DESC LIMIT :lim""",
        {"ident": identifier, "lim": limit},
    )
    return [dict(r) for r in rows]


async def mark_notification_read(notification_id: str):
    await db_mod.execute(
        "UPDATE notifications SET is_read = 1 WHERE id = :id",
        {"id": notification_id},
    )


async def mark_all_notifications_read(identifier: str):
    identifier = await identity.canonicalize(identifier)
    await db_mod.execute(
        "UPDATE notifications SET is_read = 1 WHERE identifier = :ident AND is_read = 0",
        {"ident": identifier},
    )


async def get_unread_notification_count(identifier: str) -> int:
    identifier = await identity.canonicalize(identifier)
    row = await db_mod.fetch_one(
        "SELECT COUNT(*) as cnt FROM notifications WHERE identifier = :ident AND is_read = 0",
        {"ident": identifier},
    )
    return row["cnt"] if row else 0
