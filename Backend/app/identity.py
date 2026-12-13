"""Canonical customer identity.

The Capital.com login ``identifier`` (the customer's email) is only a login
credential.  The *customer* is identified by ``clientId`` in the
``POST /api/v1/session`` response — one customer can present several emails /
API keys / demo+live sub-accounts, all of which share the same ``clientId``.

Billing, trial and notification records are keyed by that canonical customer id
so a single customer cannot create several "fresh" trials by re-connecting with
a different email, and so accounts merge cleanly when the customer's email
changes.  ``accounts.identifier`` stays the email (needed to log in / deliver
email); ``accounts.client_id`` carries the canonical key.

Legacy rows written under the email are migrated to the client id the first
time the customer authenticates after this change (see :func:`canonicalize`).
"""

import logging
import time
from typing import Dict, Optional, Tuple

from app import database as db_mod

logger = logging.getLogger("GoldScalper")

_CACHE_TTL = 60.0
_customer_cache: Dict[str, Tuple[str, float]] = {}


def _norm(key: Optional[str]) -> str:
    return (key or "").strip()


def invalidate(key: Optional[str] = None) -> None:
    if key is None:
        _customer_cache.clear()
    else:
        _customer_cache.pop(_norm(key).lower(), None)


async def get_account_row(key: str) -> Optional[Dict]:
    """Look up an account row by canonical client id or by login email."""
    k = _norm(key)
    if not k:
        return None
    row = await db_mod.fetch_one(
        """SELECT * FROM accounts
           WHERE client_id = :k OR identifier = :kl
           ORDER BY CASE WHEN client_id = :k THEN 0 ELSE 1 END
           LIMIT 1""",
        {"k": k, "kl": k.lower()},
    )
    return dict(row) if row is not None else None


async def resolve_customer_id(key: str) -> str:
    """Return the canonical client id for an email or client id.

    Falls back to the (lower-cased) input when no account row is known yet, so
    callers never crash on an unauthenticated key.
    """
    k = _norm(key)
    if not k:
        return k
    row = await get_account_row(k)
    cid = _norm(row.get("client_id")) if row else ""
    if cid:
        return cid
    return k.lower() if "@" in k else k


async def resolve_email(key: str) -> str:
    """Return the delivery email for a customer key (email or client id)."""
    k = _norm(key)
    if not k:
        return k
    row = await get_account_row(k)
    if row and _norm(row.get("identifier")):
        return _norm(row["identifier"]).lower()
    return k


async def canonicalize(key: str) -> str:
    """Resolve ``key`` to the canonical client id and migrate legacy rows.

    This is idempotent and cheap after the first call (short TTL cache).
    """
    k = _norm(key)
    if not k:
        return k

    cached = _customer_cache.get(k.lower())
    if cached and time.time() - cached[1] < _CACHE_TTL:
        return cached[0]

    row = await get_account_row(k)
    cid = _norm(row.get("client_id")) if row else ""
    if not cid:
        return k.lower() if "@" in k else k

    if cid != k and "@" in k:
        await migrate_key(k.lower(), cid)

    _customer_cache[k.lower()] = (cid, time.time())
    _customer_cache[cid.lower()] = (cid, time.time())
    return cid


async def migrate_key(old: str, new: str) -> None:
    """Move legacy email-keyed billing/notification rows onto ``new``."""
    old, new = _norm(old), _norm(new)
    if not old or not new or old == new:
        return

    # subscriptions (PK: identifier)
    try:
        await db_mod.execute(
            """INSERT INTO subscriptions
                   (identifier, first_connected_at, trial_end, subscribed,
                    subscription_end, paid_amount)
               SELECT :new, first_connected_at, trial_end, subscribed,
                      subscription_end, paid_amount
               FROM subscriptions WHERE identifier = :old
               ON CONFLICT (identifier) DO NOTHING""",
            {"old": old, "new": new},
        )
        await db_mod.execute(
            "DELETE FROM subscriptions WHERE identifier = :old", {"old": old}
        )
    except Exception as e:
        logger.debug("identity: subscriptions migrate %s->%s failed: %s", old, new, e)

    # monthly_periods (PK: identifier, period_start)
    try:
        await db_mod.execute(
            """INSERT INTO monthly_periods
                   (identifier, period_start, period_end, starting_balance,
                    ending_balance, net_deposits, cumulative_profit, fee_15pct,
                    fee_paid, paid_at)
               SELECT :new, period_start, period_end, starting_balance,
                      ending_balance, net_deposits, cumulative_profit, fee_15pct,
                      fee_paid, paid_at
               FROM monthly_periods WHERE identifier = :old
               ON CONFLICT (identifier, period_start) DO NOTHING""",
            {"old": old, "new": new},
        )
        await db_mod.execute(
            "DELETE FROM monthly_periods WHERE identifier = :old", {"old": old}
        )
    except Exception as e:
        logger.debug("identity: periods migrate %s->%s failed: %s", old, new, e)

    # notifications (id PK — just re-key the owner)
    try:
        await db_mod.execute(
            "UPDATE notifications SET identifier = :new WHERE identifier = :old",
            {"old": old, "new": new},
        )
    except Exception as e:
        logger.debug("identity: notifications migrate %s->%s failed: %s", old, new, e)

    # email_prefs (PK: identifier) — merge additively
    try:
        await db_mod.execute(
            """INSERT INTO email_prefs
                   (identifier, allow_email, allow_push, allow_marketing, updated_at)
               SELECT :new, allow_email, allow_push, allow_marketing, updated_at
               FROM email_prefs WHERE identifier = :old
               ON CONFLICT (identifier) DO NOTHING""",
            {"old": old, "new": new},
        )
        await db_mod.execute(
            "DELETE FROM email_prefs WHERE identifier = :old", {"old": old}
        )
    except Exception as e:
        logger.debug("identity: email_prefs migrate %s->%s failed: %s", old, new, e)

    # email_log (audit) + processed_payments (audit) — re-key in place
    for table in ("email_log", "processed_payments"):
        try:
            await db_mod.execute(
                f"UPDATE {table} SET identifier = :new WHERE identifier = :old",
                {"old": old, "new": new},
            )
        except Exception as e:
            logger.debug("identity: %s migrate %s->%s failed: %s", table, old, new, e)

    logger.info("identity: migrated legacy records %s -> %s", old, new)
