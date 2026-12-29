import asyncio
import logging
import os
import re
from urllib.parse import quote, unquote, urlsplit, urlunsplit
from databases import Database

logger = logging.getLogger(__name__)

SQLITE_URL = "sqlite+aiosqlite:///./gold_scalper.db"

_env_url = os.getenv("DATABASE_URL", "").strip().strip('"').strip("'")
DB_ENV_PRESENT = bool(_env_url)
LAST_DB_ERROR = ""

DB_TIMEOUT = float(os.getenv("DB_TIMEOUT_SECONDS", "30"))
PG_MIN_SIZE = 1
PG_MAX_SIZE = 3

if _env_url.startswith("postgres://"):
    _env_url = _env_url.replace("postgres://", "postgresql://", 1)
if _env_url.startswith("postgresql://") and "+" not in _env_url:
    _env_url = _env_url.replace("postgresql://", "postgresql+asyncpg://", 1)


def _redact_db_error(value) -> str:
    text = str(value)
    text = re.sub(
        r"(postgres(?:ql)?(?:\+asyncpg)?://)[^:\s/@]+:[^@\s/]+@",
        r"\1***:***@",
        text,
    )
    return text[:500]


SUPABASE_POOLER_REGIONS = (
    "us-east-1",
    "us-east-2",
    "ca-central-1",
    "us-west-1",
    "us-west-2",
    "eu-west-1",
    "eu-west-2",
    "eu-west-3",
    "eu-central-1",
    "eu-north-1",
    "eu-south-1",
    "ap-south-1",
    "ap-southeast-1",
    "ap-southeast-2",
    "ap-northeast-1",
    "ap-northeast-2",
    "sa-east-1",
)

_PARAM_RE = re.compile(r"(?<!:):([A-Za-z_][A-Za-z0-9_]*)")


def to_positional(sql: str, values=None):
    values = values or {}
    mapping = {}
    args = []
    out = []
    i = 0
    n = len(sql)
    while i < n:
        ch = sql[i]
        if ch in ("'", '"'):
            q = ch
            start = i
            i += 1
            while i < n:
                if sql[i] == q:
                    if i + 1 < n and sql[i + 1] == q:
                        i += 2
                        continue
                    i += 1
                    break
                i += 1
            out.append(sql[start:i])
            continue
        if sql.startswith("--", i):
            end = sql.find("\n", i)
            end = n if end == -1 else end
            out.append(sql[i:end])
            i = end
            continue
        if sql.startswith("/*", i):
            end = sql.find("*/", i + 2)
            end = n if end == -1 else end + 2
            out.append(sql[i:end])
            i = end
            continue
        if ch == ":" and not sql.startswith("::", i):
            m = _PARAM_RE.match(sql, i)
            if m:
                name = m.group(1)
                if name not in mapping:
                    mapping[name] = len(args) + 1
                    args.append(values.get(name))
                out.append(f"${mapping[name]}")
                i = m.end()
                continue
        out.append(ch)
        i += 1
    return "".join(out), args


class PgDatabase:
    def __init__(self, url: str):
        self.url = url.replace("postgresql+asyncpg://", "postgresql://", 1)
        self._pool = None

    @property
    def is_connected(self) -> bool:
        return self._pool is not None and not self._pool._closed

    def get_pool(self):
        return self._pool

    async def connect(self):
        if self._pool is not None:
            return
        import asyncpg
        self._pool = await asyncpg.create_pool(
            self.url,
            min_size=PG_MIN_SIZE,
            max_size=PG_MAX_SIZE,
            command_timeout=DB_TIMEOUT,
            timeout=15,
            statement_cache_size=0,
            max_queries=50000,
            max_inactive_connection_lifetime=300,
        )

    async def disconnect(self):
        pool = self._pool
        self._pool = None
        if pool is not None:
            await pool.close()

    async def fetch_one(self, sql, values=None):
        q, args = to_positional(sql, values)
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(q, *args)
        return dict(row) if row is not None else None

    async def fetch_all(self, sql, values=None):
        q, args = to_positional(sql, values)
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(q, *args)
        return [dict(r) for r in rows]

    async def fetch_val(self, sql, values=None, column=0):
        q, args = to_positional(sql, values)
        async with self._pool.acquire() as conn:
            return await conn.fetchval(q, *args, column=column)

    async def execute(self, sql, values=None):
        q, args = to_positional(sql, values)
        async with self._pool.acquire() as conn:
            return await conn.execute(q, *args)


database = Database(SQLITE_URL)

_db_lock = None
_db_locks = {}


def _get_db_lock():
    global _db_lock
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        if _db_lock is None:
            _db_lock = asyncio.Lock()
        return _db_lock
    lk = _db_locks.get(loop)
    if lk is None:
        lk = asyncio.Lock()
        _db_locks[loop] = lk
    if _db_lock is None:
        _db_lock = lk
    return lk


_LOCKED_MARKERS = (
    "already acquired",
    "database is locked",
    "database is busy",
    "busy",
    "deadlock",
)


def _make_database(url: str):
    if url.startswith("postgres"):
        return PgDatabase(url)
    return Database(url)


def _uses_pg() -> bool:
    return isinstance(database, PgDatabase) or str(getattr(database, "url", "")).startswith("postgres")


def get_pool():
    pool = getattr(database, "get_pool", None)
    return pool() if callable(pool) else None


async def _reset_connection():
    global database
    old = database
    if not _env_url:
        try:
            if getattr(old, "is_connected", False):
                await asyncio.wait_for(old.disconnect(), timeout=5)
        except Exception:
            pass
        return
    fresh = _make_database(_env_url)
    try:
        await asyncio.wait_for(fresh.connect(), timeout=15)
        database = fresh
        try:
            if old is not fresh and getattr(old, "is_connected", False):
                await asyncio.wait_for(old.disconnect(), timeout=5)
        except Exception:
            pass
    except Exception:
        try:
            if getattr(fresh, "is_connected", False):
                await asyncio.wait_for(fresh.disconnect(), timeout=5)
        except Exception:
            pass


async def _serialized(coro_factory):
    last_exc = None
    for attempt in (1, 2):
        acquired = False
        lk = None
        try:
            if _uses_pg():
                if not getattr(database, "is_connected", False):
                    await asyncio.wait_for(database.connect(), timeout=15)
                return await asyncio.wait_for(coro_factory(), timeout=DB_TIMEOUT)
            lk = _get_db_lock()
            await asyncio.wait_for(lk.acquire(), timeout=DB_TIMEOUT)
            acquired = True
            return await asyncio.wait_for(coro_factory(), timeout=DB_TIMEOUT)
        except BaseException as e:
            last_exc = e
            msg = str(e).lower()
            retryable = (
                isinstance(e, (asyncio.TimeoutError, TimeoutError, asyncio.CancelledError))
                or "timeout" in msg
                or "cancel" in msg
                or "databasebackend is not running" in msg
                or "is not connected" in msg
                or "connection is closed" in msg
                or "pool is closed" in msg
                or any(m in msg for m in _LOCKED_MARKERS)
            )
            if isinstance(e, asyncio.CancelledError):
                raise
            if attempt == 2 or not retryable:
                raise
            if _uses_pg() and ("closed" in msg or "not connected" in msg or "not running" in msg):
                try:
                    await _reset_connection()
                except Exception:
                    pass
            elif not _uses_pg() and ("databasebackend is not running" in msg or "is not connected" in msg):
                try:
                    await _reset_connection()
                except Exception:
                    pass
        finally:
            if acquired and lk is not None:
                lk.release()
        await asyncio.sleep(0.2)
    if last_exc:
        raise last_exc


async def execute(sql, values=None):
    return await _serialized(lambda: database.execute(sql, values or {}))


async def fetch_one(sql, values=None):
    return await _serialized(lambda: database.fetch_one(sql, values or {}))


async def fetch_all(sql, values=None):
    return await _serialized(lambda: database.fetch_all(sql, values or {}))


async def fetch_val(sql, values=None, column=0):
    return await _serialized(lambda: database.fetch_val(sql, values or {}, column=column))


CREATE_DEVICES = """
CREATE TABLE IF NOT EXISTS devices (
    device_id TEXT PRIMARY KEY,
    first_seen TEXT NOT NULL,
    restored_from TEXT
)
"""

CREATE_ACCOUNTS = """
CREATE TABLE IF NOT EXISTS accounts (
    device_id TEXT NOT NULL,
    api_key TEXT NOT NULL,
    identifier TEXT NOT NULL,
    password TEXT NOT NULL,
    demo INTEGER NOT NULL DEFAULT 1,
    active INTEGER NOT NULL DEFAULT 0,
    account_id TEXT,
    client_id TEXT,
    PRIMARY KEY (device_id, identifier)
)
"""

CREATE_SUBSCRIPTIONS = """
CREATE TABLE IF NOT EXISTS subscriptions (
    identifier TEXT PRIMARY KEY,
    first_connected_at TEXT,
    trial_end TEXT,
    subscribed INTEGER DEFAULT 0,
    subscription_end TEXT,
    paid_amount REAL DEFAULT 0.0
)
"""

CREATE_PERIODS = """
CREATE TABLE IF NOT EXISTS monthly_periods (
    identifier TEXT NOT NULL,
    period_start TEXT NOT NULL,
    period_end TEXT,
    starting_balance REAL,
    ending_balance REAL,
    net_deposits REAL DEFAULT 0.0,
    cumulative_profit REAL DEFAULT 0.0,
    fee_15pct REAL DEFAULT 0.0,
    fee_paid INTEGER DEFAULT 0,
    paid_at TEXT,
    PRIMARY KEY (identifier, period_start)
)
"""

CREATE_PENDING_ORDERS = """
CREATE TABLE IF NOT EXISTS pending_orders (
    order_id TEXT PRIMARY KEY,
    identifier TEXT NOT NULL,
    gateway TEXT NOT NULL,
    created_at TEXT NOT NULL
)
"""

CREATE_PROCESSED_PAYMENTS = """
CREATE TABLE IF NOT EXISTS processed_payments (
    ref_key TEXT PRIMARY KEY,
    identifier TEXT NOT NULL,
    gateway TEXT NOT NULL,
    amount REAL NOT NULL,
    processed_at TEXT NOT NULL
)
"""

CREATE_TRIAL_TRADE_DAYS = """
CREATE TABLE IF NOT EXISTS trial_trade_days (
    identifier TEXT NOT NULL,
    day TEXT NOT NULL,
    placed_at TEXT NOT NULL,
    PRIMARY KEY (identifier, day)
)
"""

CREATE_TRADE_HISTORY = """
CREATE TABLE IF NOT EXISTS trade_history (
    identifier TEXT NOT NULL,
    ticket TEXT NOT NULL,
    symbol TEXT,
    direction TEXT,
    volume REAL,
    entry_price REAL,
    exit_price REAL,
    profit REAL,
    swap REAL,
    opened_at TEXT,
    closed_at TEXT,
    exit_reason TEXT,
    score REAL,
    balance REAL,
    PRIMARY KEY (identifier, ticket, closed_at)
)
"""

CREATE_EQUITY_SNAPSHOTS = """
CREATE TABLE IF NOT EXISTS equity_snapshots (
    identifier TEXT NOT NULL,
    ts TEXT NOT NULL,
    balance REAL NOT NULL,
    equity REAL NOT NULL,
    pnl REAL NOT NULL,
    PRIMARY KEY (identifier, ts)
)
"""

CREATE_NOTIFICATIONS_PG = """
CREATE TABLE IF NOT EXISTS notifications (
    id TEXT PRIMARY KEY,
    identifier TEXT NOT NULL,
    type TEXT NOT NULL,
    title TEXT NOT NULL,
    message TEXT NOT NULL,
    data TEXT,
    is_read INTEGER DEFAULT 0,
    created_at TEXT NOT NULL
)
"""

CREATE_NOTIFICATIONS_SQLITE = """
CREATE TABLE IF NOT EXISTS notifications (
    id TEXT PRIMARY KEY,
    identifier TEXT NOT NULL,
    type TEXT NOT NULL,
    title TEXT NOT NULL,
    message TEXT NOT NULL,
    data TEXT,
    is_read INTEGER DEFAULT 0,
    created_at TEXT NOT NULL
)
"""

CREATE_FCM_TOKENS = """
CREATE TABLE IF NOT EXISTS fcm_tokens (
    device_id TEXT PRIMARY KEY,
    fcm_token TEXT NOT NULL,
    updated_at TEXT NOT NULL
)
"""

# Email delivery prefs, keyed by the broker-verified Capital.com identifier.
# allow_email  -> transactional email mirror of notifications + billing/trade
# allow_push   -> push notifications (FCM + in-app)
# allow_marketing -> occasional promo emails ("opportunities come once in a while")
CREATE_EMAIL_PREFS = """
CREATE TABLE IF NOT EXISTS email_prefs (
    identifier TEXT PRIMARY KEY,
    allow_email INTEGER NOT NULL DEFAULT 0,
    allow_push INTEGER NOT NULL DEFAULT 1,
    allow_marketing INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT
)
"""

CREATE_EMAIL_LOG = """
CREATE TABLE IF NOT EXISTS email_log (
    identifier TEXT NOT NULL,
    email_type TEXT NOT NULL,
    sent_at TEXT NOT NULL
)
"""

CREATE_EMAIL_LOG_INDEX = """
CREATE INDEX IF NOT EXISTS idx_email_log_lookup
ON email_log (identifier, email_type, sent_at)
"""

CREATE_BOT_OPEN_POSITIONS = """
CREATE TABLE IF NOT EXISTS bot_open_positions (
    identifier TEXT NOT NULL,
    ticket TEXT NOT NULL,
    symbol TEXT,
    direction TEXT,
    volume REAL,
    entry_price REAL,
    opened_at TEXT,
    updated_at TEXT,
    PRIMARY KEY (identifier, ticket)
)
"""

ALL_TABLES = [CREATE_DEVICES, CREATE_ACCOUNTS, CREATE_SUBSCRIPTIONS, CREATE_PERIODS, CREATE_PENDING_ORDERS, CREATE_PROCESSED_PAYMENTS, CREATE_TRIAL_TRADE_DAYS, CREATE_TRADE_HISTORY, CREATE_EQUITY_SNAPSHOTS, CREATE_EMAIL_PREFS, CREATE_EMAIL_LOG, CREATE_BOT_OPEN_POSITIONS]
ALL_TABLES_SQLITE = [*ALL_TABLES, CREATE_NOTIFICATIONS_SQLITE, CREATE_FCM_TOKENS, CREATE_EMAIL_LOG_INDEX]
ALL_TABLES_PG = [*ALL_TABLES, CREATE_NOTIFICATIONS_PG, CREATE_FCM_TOKENS, CREATE_EMAIL_LOG_INDEX]


def _build_pooler_url(parts, user: str, host: str, port: int) -> str:
    password = quote(unquote(parts.password or ""), safe="")
    netloc = f"{quote(user, safe='.')}:{password}@{host}:{port}"
    return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))


def _pg_url_candidates(url: str) -> list[str]:
    if not url:
        return []
    parts = urlsplit(url)
    host = (parts.hostname or "").lower()
    user = parts.username or ""
    port = parts.port or 6543
    candidates = [url]
    project = ""
    if host.endswith(".pooler.supabase.com") and user.startswith("postgres."):
        project = user.split(".", 1)[1]
    elif host.startswith("db.") and host.endswith(".supabase.co") and user == "postgres":
        project = host[3:-len(".supabase.co")]
    if project:
        for prefix in ("aws-1", "aws-0"):
            for region in SUPABASE_POOLER_REGIONS:
                candidate = _build_pooler_url(
                    parts,
                    f"postgres.{project}",
                    f"{prefix}-{region}.pooler.supabase.com",
                    port,
                )
                if candidate not in candidates:
                    candidates.append(candidate)
    return candidates


async def _try_pg() -> bool:
    global LAST_DB_ERROR, _env_url
    last_error = ""
    for url in _pg_url_candidates(_env_url):
        test_db = _make_database(url)
        try:
            await asyncio.wait_for(test_db.connect(), timeout=10)
            await asyncio.wait_for(test_db.execute("SELECT 1"), timeout=10)
            _env_url = url
            LAST_DB_ERROR = ""
            return True
        except Exception as exc:
            last_error = f"{urlsplit(url).hostname} failed: {_redact_db_error(exc)}"
        finally:
            try:
                await test_db.disconnect()
            except Exception:
                pass
    LAST_DB_ERROR = last_error or "PostgreSQL connection failed"
    return False


async def _try_sqlite() -> bool:
    try:
        await database.connect()
        for sql in ALL_TABLES_SQLITE:
            await database.execute(sql)
        for _sql in [
            "CREATE INDEX IF NOT EXISTS idx_trial_trade_days_ident ON trial_trade_days(identifier)",
            "CREATE INDEX IF NOT EXISTS idx_trade_history_ident_closed ON trade_history(identifier, closed_at)",
            "CREATE INDEX IF NOT EXISTS idx_equity_snapshots_ident_ts ON equity_snapshots(identifier, ts)",
        ]:
            try:
                await database.execute(_sql)
            except Exception:
                pass
        return True
    except Exception as exc:
        global LAST_DB_ERROR
        LAST_DB_ERROR = _redact_db_error(exc)
        logger.warning("SQLite init failed: %s", LAST_DB_ERROR)
        return False


async def init_db():
    global database, _env_url, LAST_DB_ERROR
    if _env_url:
        ok = await _try_pg()
        if not ok:
            raise RuntimeError(LAST_DB_ERROR or "DATABASE_URL is configured but PostgreSQL connection failed")
        db = _make_database(_env_url)
        await asyncio.wait_for(db.connect(), timeout=15)
        database = db
        for sql in ALL_TABLES_PG:
            try:
                await asyncio.wait_for(db.execute(sql), timeout=DB_TIMEOUT)
            except Exception as exc:
                logger.warning("PG table DDL failed (%s): %s", sql.strip().splitlines()[0] if sql.strip() else "?", _redact_db_error(exc))
        for col_sql in (
            "ALTER TABLE accounts ADD COLUMN IF NOT EXISTS active INTEGER NOT NULL DEFAULT 0",
            "ALTER TABLE accounts ADD COLUMN IF NOT EXISTS account_id TEXT",
            "ALTER TABLE accounts ADD COLUMN IF NOT EXISTS client_id TEXT",
            "ALTER TABLE monthly_periods ADD COLUMN IF NOT EXISTS net_deposits REAL DEFAULT 0.0",
            "CREATE INDEX IF NOT EXISTS idx_accounts_client_id ON accounts(client_id)",
            "CREATE INDEX IF NOT EXISTS idx_trial_trade_days_ident ON trial_trade_days(identifier)",
            "CREATE INDEX IF NOT EXISTS idx_trade_history_ident_closed ON trade_history(identifier, closed_at)",
            "CREATE INDEX IF NOT EXISTS idx_equity_snapshots_ident_ts ON equity_snapshots(identifier, ts)",
            "CREATE INDEX IF NOT EXISTS idx_bot_open_pos_ident ON bot_open_positions(identifier)",
            "ALTER PUBLICATION supabase_realtime ADD TABLE notifications",
            "ALTER TABLE notifications ENABLE ROW LEVEL SECURITY",
            """DO $$ BEGIN
                CREATE POLICY IF NOT EXISTS "anon_read_notifications"
                ON notifications FOR SELECT
                USING (true);
            EXCEPTION WHEN duplicate_object THEN NULL;
            END $$;""",
        ):
            try:
                await asyncio.wait_for(db.execute(col_sql), timeout=DB_TIMEOUT)
            except Exception as exc:
                logger.warning("PG migration/DDL step skipped: %s", _redact_db_error(exc))
        return
    if os.getenv("RENDER") and not _env_url:
        LAST_DB_ERROR = "DATABASE_URL is missing on Render"
        raise RuntimeError(LAST_DB_ERROR)
    if not await _try_sqlite():
        raise RuntimeError(LAST_DB_ERROR or "SQLite connection failed")
    LAST_DB_ERROR = ""
    for col in ["active"]:
        try:
            await database.execute(f"ALTER TABLE accounts ADD COLUMN {col} INTEGER NOT NULL DEFAULT 0")
        except Exception:
            pass
    try:
        await database.execute("ALTER TABLE accounts ADD COLUMN account_id TEXT")
    except Exception:
        pass
    try:
        await database.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_accounts_account_id ON accounts(account_id)")
    except Exception:
        pass
    try:
        await database.execute("CREATE INDEX IF NOT EXISTS idx_accounts_identifier ON accounts(identifier)")
    except Exception:
        pass
    try:
        await database.execute("ALTER TABLE accounts ADD COLUMN client_id TEXT")
    except Exception:
        pass
    try:
        await database.execute("CREATE INDEX IF NOT EXISTS idx_accounts_client_id ON accounts(client_id)")
    except Exception:
        pass
    try:
        await database.execute("ALTER TABLE monthly_periods ADD COLUMN net_deposits REAL DEFAULT 0.0")
    except Exception:
        pass
    for _sql in [
        "CREATE INDEX IF NOT EXISTS idx_trial_trade_days_ident ON trial_trade_days(identifier)",
        "CREATE INDEX IF NOT EXISTS idx_trade_history_ident_closed ON trade_history(identifier, closed_at)",
        "CREATE INDEX IF NOT EXISTS idx_equity_snapshots_ident_ts ON equity_snapshots(identifier, ts)",
        "CREATE INDEX IF NOT EXISTS idx_bot_open_pos_ident ON bot_open_positions(identifier)",
    ]:
        try:
            await database.execute(_sql)
        except Exception:
            pass
