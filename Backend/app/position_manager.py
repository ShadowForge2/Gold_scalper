import asyncio
import logging
import time
from typing import List, Dict, Optional, Any, Set
from datetime import datetime, timedelta, timezone
import config as cfg

logger = logging.getLogger(__name__)

_GENERIC_REASONS = {
    "", "closed", "position_closed", "external_close", "grace_timeout",
    "engine_missing", "broker_closed", "closed_verified_absent", "position_closed_externally",
}
_BROKER_REASONS = {"take_profit", "stop_loss", "close_out", "stop_out", "trail"}
_EPIC_FALLBACK = {
    "GOLD": "XAUUSD", "SILVER": "XAGUSD", "XAUUSD": "XAUUSD", "XAGUSD": "XAGUSD",
    "US30": "US30", "US100": "US100", "US500": "US500", "DE40": "DE40",
    "GER40": "DE40", "J225": "JP225", "JP225": "JP225", "NAS100": "US100",
    "SPX500": "US500", "US30.cash": "US30",
}


def _parse_dt(value) -> Optional[datetime]:
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        dt = value
    else:
        s = str(value).strip()
        if s.endswith("Z") or s.endswith("z"):
            s = s[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(s)
        except ValueError:
            for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y/%m/%d %H:%M:%S"):
                try:
                    dt = datetime.strptime(s[:19], fmt)
                    break
                except ValueError:
                    continue
            else:
                return None
    if dt.tzinfo is not None:
        dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
    return dt


def _norm_iso(value) -> str:
    dt = _parse_dt(value)
    return dt.isoformat() if dt is not None else ""


def _bare(ticket) -> str:
    s = str(ticket or "").strip()
    return s[2:] if s[:2].lower() == "p_" else s


class PositionManager:
    def __init__(self, client: Any, owner_identifier: Optional[str] = None):
        self.client = client
        self.magic = cfg.MAGIC_NUMBER
        self.owner_identifier = owner_identifier
        self.open_positions: List[Dict] = []
        self.event_pnl: float = 0.0
        self.daily_pnl: float = 0.0
        self.in_event: bool = False
        self.open_count: int = 0
        self._closed_tickets: Dict[str, float] = {}
        self._booked_tickets: Dict[str, float] = {}
        self.closed_history: List[Dict] = []
        self._event_start_ts: Optional[float] = None
        self._db_today_realized: float = 0.0
        self._db_today_date: Optional[str] = None
        self._db_today_loaded_at: float = 0.0
        self._db_today_loading: bool = False

        self._closed_by_ticket: Dict[str, Dict] = {}
        self._owned_tickets: Set[str] = set()
        self._persisted_open: Dict[str, tuple] = {}
        self.trades_version: int = 0
        self.last_trade_event_at: Optional[str] = None
        self.stale: bool = False
        self._known_profit_by_ticket: Dict[str, float] = {}
        self._reconcile_attempts: Dict[str, int] = {}
        self._reconcile_tasks: Set[asyncio.Task] = set()
        self._bg_tasks: Set[Any] = set()
        self._last_open_snapshot: Dict[str, Dict] = {}
        self._vanish_since: Dict[str, float] = {}
        self._db_loaded_for: Optional[str] = None
        self._preload_done: bool = False
        self._db_loading = False
        self._db_last_attempt: float = 0.0
        self._today_net_pnl: float = 0.0

    def bind_client(self, client: Any, owner_identifier: Optional[str] = None) -> None:
        self.client = client
        if owner_identifier:
            self.owner_identifier = owner_identifier
        self._sync_ownership_to_client()

    def _owner_ident(self) -> str:
        ident = (
            getattr(self, "owner_identifier", None)
            or getattr(self, "_history_ident", None)
            or getattr(self.client, "canonical_identifier", None)
            or getattr(self.client, "identifier", None)
            or ""
        )
        return str(ident).strip()

    def _symbol_name(self, p: Dict) -> str:
        s = str(p.get("_symbol_code") or p.get("symbol") or "")
        if self.client is not None and hasattr(self.client, "_symbol_for_epic"):
            try:
                mapped = self.client._symbol_for_epic(s)
                if mapped:
                    return mapped
            except Exception:
                pass
        return _EPIC_FALLBACK.get(s.upper(), _EPIC_FALLBACK.get(s, s))

    def _run_db(self, coro) -> None:
        async def _wrapped():
            try:
                await coro
            except Exception as exc:
                logger.warning("PositionManager DB operation failed: %s", exc)

        def _schedule_on_running():
            loop = asyncio.get_running_loop()
            t = loop.create_task(_wrapped())
            self._bg_tasks.add(t)
            t.add_done_callback(self._bg_tasks.discard)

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
            _schedule_on_running()
            return
        if running is not None:
            _schedule_on_running()

    def _sync_ownership_to_client(self) -> None:
        if self.client is not None and hasattr(self.client, "register_owned_tickets") and self._owned_tickets:
            try:
                self.client.register_owned_tickets(list(self._owned_tickets))
            except Exception as exc:
                logger.warning("register_owned_tickets failed: %s", exc)

    def register_owned_ticket(self, ticket, pos_data: Optional[Dict] = None) -> None:
        b = _bare(ticket)
        if not b:
            return
        is_new = b not in self._owned_tickets
        self._owned_tickets.add(b)
        self._sync_ownership_to_client()
        if pos_data is not None or is_new:
            p = dict(pos_data or {})
            p["ticket"] = b
            p.setdefault("symbol", self._symbol_name(p) or "")
            self._persist_open_rows([p])

    def _persist_open_rows(self, rows: List[Dict]) -> None:
        ident = self._owner_ident()
        if not ident or not rows:
            return
        prepared = []
        now_iso = datetime.utcnow().isoformat()
        for p in rows:
            b = _bare(p.get("ticket"))
            if not b:
                continue
            prepared.append({
                "identifier": ident,
                "ticket": b,
                "symbol": str(self._symbol_name(p) or ""),
                "direction": str(p.get("type") or p.get("direction") or ""),
                "volume": float(p.get("volume") or 0),
                "entry_price": float(p.get("price_open") or p.get("entry_price") or 0),
                "opened_at": _norm_iso(p.get("opened_at") or p.get("entry_time") or p.get("time")),
                "updated_at": now_iso,
            })
        if not prepared:
            return

        async def _up():
            from app import database as dbm
            for r in prepared:
                await dbm.execute(
                    """INSERT INTO bot_open_positions (identifier,ticket,symbol,direction,volume,entry_price,opened_at,updated_at)
                       VALUES (:identifier,:ticket,:symbol,:direction,:volume,:entry_price,:opened_at,:updated_at)
                       ON CONFLICT(identifier,ticket) DO UPDATE SET
                           symbol=excluded.symbol, direction=excluded.direction, volume=excluded.volume,
                           entry_price=excluded.entry_price, opened_at=excluded.opened_at, updated_at=excluded.updated_at""",
                    r,
                )

        self._run_db(_up())

    def _ensure_db_loaded(self) -> None:
        ident = self._owner_ident()
        now = time.time()
        if not ident or self._db_loading:
            return
        if self._db_loaded_for == ident and self._db_today_loaded_at and now - self._db_today_loaded_at < 60:
            return
        if now - self._db_last_attempt < 15:
            return
        self._db_loading = True
        self._db_last_attempt = now

        async def _load():
            try:
                from app import database as dbm
                rows = await dbm.fetch_all(
                    """SELECT ticket,symbol,direction,volume,entry_price,exit_price,profit,swap,opened_at,closed_at,exit_reason,score,balance
                       FROM trade_history WHERE identifier = :id ORDER BY closed_at DESC LIMIT 500""",
                    {"id": ident},
                )
                merged: Dict[str, Dict] = {}
                for r in reversed(rows or []):
                    d = dict(r)
                    t = _bare(d.get("ticket"))
                    if not t:
                        continue
                    ca = _norm_iso(d.get("closed_at")) or str(d.get("closed_at") or "")
                    oa = _norm_iso(d.get("opened_at")) or str(d.get("opened_at") or "")
                    prof = float(d.get("profit") or 0.0)
                    sym = str(d.get("symbol") or "")
                    direction = str(d.get("direction") or "").upper()
                    merged[t] = {
                        "ticket": t,
                        "type": direction,
                        "direction": direction,
                        "volume": float(d.get("volume") or 0),
                        "entry_price": float(d.get("entry_price") or 0),
                        "exit_price": float(d.get("exit_price") or 0),
                        "profit": prof,
                        "swap": float(d.get("swap") or 0),
                        "symbol": sym,
                        "closed_at": ca,
                        "entry_time": oa,
                        "opened_at": oa,
                        "exit_time": ca,
                        "exit_reason": str(d.get("exit_reason") or ""),
                        "score": float(d.get("score") or 0),
                        "balance": float(d.get("balance") or 0),
                        "estimated": False,
                        "broker_pnl": False,
                        "_exit_time_confirmed": False,
                    }
                for k, mem_rec in list(self._closed_by_ticket.items()):
                    if k in merged:
                        base = dict(merged[k])
                        for fld, val in mem_rec.items():
                            if fld == "ticket":
                                continue
                            if val not in (None, "", 0, 0.0) or fld in ("profit", "estimated", "broker_pnl", "_exit_time_confirmed"):
                                base[fld] = val
                        merged[k] = base
                    else:
                        merged[k] = mem_rec
                self._closed_by_ticket = merged
                self._rebuild_closed_history()
                self._recompute_realized()

                open_rows = await dbm.fetch_all(
                    "SELECT ticket FROM bot_open_positions WHERE identifier = :id",
                    {"id": ident},
                )
                for r in open_rows or []:
                    b = _bare(r.get("ticket"))
                    if b:
                        self._owned_tickets.add(b)
                self._sync_ownership_to_client()

                self._db_loaded_for = ident
                self._db_today_date = datetime.utcnow().date().isoformat()
                self._db_today_loaded_at = time.time()
            except Exception as exc:
                logger.warning("PositionManager preload failed for %s: %s", ident, exc)
            finally:
                self._db_loading = False
                self._preload_done = True

        self._run_db(_load())

    def _recompute_realized(self) -> None:
        today = datetime.utcnow().date().isoformat()
        total = 0.0
        for h in self._closed_by_ticket.values():
            ca = str(h.get("closed_at") or "")
            if ca[:10] == today:
                try:
                    total += float(h.get("profit") or 0.0)
                except (TypeError, ValueError):
                    pass
        self._db_today_realized = round(total, 6)
        self._today_net_pnl = self._db_today_realized

    def _rebuild_closed_history(self) -> None:
        ordered = sorted(
            self._closed_by_ticket.values(),
            key=lambda h: str(h.get("closed_at") or ""),
        )
        if len(ordered) > 500:
            keep = ordered[-500:]
            keep_keys = {_bare(h.get("ticket")) for h in keep}
            for k in list(self._closed_by_ticket.keys()):
                if k not in keep_keys:
                    self._closed_by_ticket.pop(k, None)
            ordered = keep
        self.closed_history[:] = ordered

    def note_closed(self, pos_data: Dict, exit_reason: str = "", score: float = 0.0, balance: float = 0.0,
                    profit=None, broker_confirmed: bool = False, closed_at: Optional[str] = None,
                    exit_price: Optional[float] = None, exit_confirmed: bool = False,
                    swap=None) -> Dict:
        pos_data = pos_data or {}
        raw_tid = pos_data.get("ticket")
        tid = _bare(raw_tid)
        if not tid or tid.lower() == "none":
            return {}
        now_ts = time.time()
        self._booked_tickets = {k: v for k, v in self._booked_tickets.items() if now_ts - v < 86400}
        self._closed_tickets[tid] = now_ts
        self._booked_tickets[tid] = now_ts

        bc = bool(broker_confirmed or pos_data.get("broker_confirmed"))
        xc = bool(exit_confirmed or bc or pos_data.get("exit_confirmed"))

        new_entry = float(pos_data.get("entry_price") or pos_data.get("price_open") or 0 or 0)
        raw_exit = exit_price
        if raw_exit in (None, 0, 0.0):
            raw_exit = (pos_data.get("price_close") or pos_data.get("price_exit")
                        or pos_data.get("exit_price") or pos_data.get("price_current") or 0)
        new_exit = float(raw_exit or 0)

        realized_marker = pos_data.get("realized_profit")
        if realized_marker is None:
            realized_marker = pos_data.get("close_profit")
        pnl_is_broker = bool(bc and (profit is not None or realized_marker is not None))
        raw_profit = profit
        if raw_profit is None:
            raw_profit = realized_marker
        if raw_profit is None:
            raw_profit = pos_data.get("profit")
        new_profit = float(raw_profit or 0.0)

        raw_closed = closed_at or pos_data.get("closed_at") or pos_data.get("exit_time")
        new_closed_iso = _norm_iso(raw_closed) if raw_closed else ""
        if not new_closed_iso:
            new_closed_iso = datetime.utcnow().isoformat()

        entry_t = pos_data.get("opened_at") or pos_data.get("entry_time") or pos_data.get("time")
        new_entry_iso = _norm_iso(entry_t) if entry_t else ""
        direction = str(pos_data.get("type") or pos_data.get("direction") or "").upper()
        sym = self._symbol_name(pos_data)
        new_swap = float(swap if swap is not None else (pos_data.get("swap") or 0.0) or 0.0)
        new_score = float(score or pos_data.get("score") or 0.0)
        new_balance = float(balance or pos_data.get("balance") or 0.0)
        reason_new = str(exit_reason or pos_data.get("exit_reason") or "").strip()

        existing = self._closed_by_ticket.get(tid)
        if existing is None:
            rec = {
                "ticket": tid,
                "type": direction or "UNKNOWN",
                "direction": direction or "",
                "volume": float(pos_data.get("volume") or 0),
                "entry_price": new_entry,
                "exit_price": new_exit,
                "profit": round(new_profit, 2) if pnl_is_broker else round(new_profit, 2),
                "swap": new_swap,
                "symbol": sym,
                "closed_at": new_closed_iso,
                "entry_time": new_entry_iso,
                "opened_at": new_entry_iso,
                "exit_time": new_closed_iso,
                "exit_reason": reason_new or ("closed" if xc else ""),
                "score": new_score,
                "balance": new_balance,
                "estimated": not pnl_is_broker,
                "broker_pnl": pnl_is_broker,
                "_exit_time_confirmed": xc,
            }
        else:
            rec = existing
            if new_entry:
                rec["entry_price"] = new_entry
            if pos_data.get("volume"):
                rec["volume"] = float(pos_data.get("volume"))
            if new_entry_iso:
                rec["entry_time"] = new_entry_iso
                rec["opened_at"] = new_entry_iso
            if sym:
                rec["symbol"] = sym
            if direction:
                rec["type"] = direction
                rec["direction"] = direction
            if new_balance:
                rec["balance"] = new_balance
            if new_score:
                rec["score"] = new_score
            if swap is not None:
                rec["swap"] = new_swap
            if new_exit and (xc or not rec.get("exit_price")):
                rec["exit_price"] = new_exit
            if pnl_is_broker:
                rec["profit"] = round(new_profit, 2)
                rec["estimated"] = False
                rec["broker_pnl"] = True
            elif rec.get("estimated", True) and not rec.get("broker_pnl"):
                rec["profit"] = round(new_profit, 2)
            old_reason = str(rec.get("exit_reason") or "").strip()
            if reason_new:
                old_generic = old_reason.lower() in _GENERIC_REASONS
                new_generic = reason_new.lower() in _GENERIC_REASONS
                if not old_reason or (old_generic and not new_generic):
                    rec["exit_reason"] = reason_new
            if new_closed_iso and (xc or not rec.get("closed_at")):
                rec["closed_at"] = new_closed_iso
                rec["exit_time"] = new_closed_iso
                if xc:
                    rec["_exit_time_confirmed"] = True

        self._closed_by_ticket[tid] = rec
        self._rebuild_closed_history()
        self._recompute_realized()

        open_pnl = sum(float(p.get("profit") or 0) for p in self.open_positions)
        self.daily_pnl = self._db_today_realized + open_pnl
        self.trades_version += 1
        self.last_trade_event_at = datetime.utcnow().isoformat()

        self._persist_closed(rec)
        if not pnl_is_broker:
            self._schedule_reconcile(tid, dict(rec), pos_data)
        return rec

    def _persist_closed(self, rec: Dict) -> None:
        ident = self._owner_ident()
        if not ident:
            return
        row = {
            "identifier": ident,
            "ticket": str(rec.get("ticket")),
            "symbol": str(rec.get("symbol") or ""),
            "direction": str(rec.get("type") or rec.get("direction") or ""),
            "volume": float(rec.get("volume") or 0),
            "entry_price": float(rec.get("entry_price") or 0),
            "exit_price": float(rec.get("exit_price") or 0),
            "profit": float(rec.get("profit") or 0),
            "swap": float(rec.get("swap") or 0),
            "opened_at": str(rec.get("opened_at") or rec.get("entry_time") or ""),
            "closed_at": str(rec.get("closed_at") or ""),
            "exit_reason": str(rec.get("exit_reason") or ""),
            "score": float(rec.get("score") or 0),
            "balance": float(rec.get("balance") or 0),
        }

        async def _save():
            from app import database as dbm
            existing = await dbm.fetch_one(
                "SELECT 1 FROM trade_history WHERE identifier = :identifier AND ticket = :ticket LIMIT 1",
                {"identifier": row["identifier"], "ticket": row["ticket"]},
            )
            if existing:
                await dbm.execute(
                    """UPDATE trade_history SET
                           symbol=:symbol, direction=:direction, volume=:volume,
                           entry_price=:entry_price, exit_price=:exit_price, profit=:profit,
                           swap=:swap, opened_at=:opened_at, closed_at=:closed_at,
                           exit_reason=:exit_reason, score=:score, balance=:balance
                       WHERE identifier=:identifier AND ticket=:ticket""",
                    row,
                )
            else:
                await dbm.execute(
                    """INSERT INTO trade_history (identifier,ticket,symbol,direction,volume,entry_price,exit_price,profit,swap,opened_at,closed_at,exit_reason,score,balance)
                       VALUES (:identifier,:ticket,:symbol,:direction,:volume,:entry_price,:exit_price,:profit,:swap,:opened_at,:closed_at,:exit_reason,:score,:balance)
                       ON CONFLICT(identifier,ticket,closed_at) DO UPDATE SET
                           profit=excluded.profit, exit_price=excluded.exit_price, exit_reason=excluded.exit_reason""",
                    row,
                )
            await dbm.execute(
                "DELETE FROM bot_open_positions WHERE identifier = :identifier AND ticket = :ticket",
                {"identifier": row["identifier"], "ticket": row["ticket"]},
            )
            self._db_today_loaded_at = max(self._db_today_loaded_at, time.time() - 1)
            self._persisted_open.pop(row["ticket"], None)

        self._run_db(_save())

    def _schedule_reconcile(self, tid: str, rec: Dict, pos_data: Dict) -> None:
        if self.client is None or not hasattr(self.client, "get_closed_trade_from_broker"):
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        if self._reconcile_attempts.get(tid, 0) >= 5:
            return
        self._reconcile_attempts[tid] = self._reconcile_attempts.get(tid, 0) + 1

        async def _worker():
            delays = [1.5, 5.0, 12.0, 30.0]
            for delay in delays:
                try:
                    await asyncio.sleep(delay)
                    cur = self._closed_by_ticket.get(tid)
                    if cur is None or cur.get("broker_pnl"):
                        return
                    entry_p = cur.get("entry_price") or pos_data.get("price_open")
                    dir_h = cur.get("direction") or cur.get("type") or pos_data.get("type")
                    since_iso = cur.get("opened_at") or cur.get("entry_time") or pos_data.get("time")
                    if isinstance(since_iso, datetime):
                        since_iso = _norm_iso(since_iso)
                    fn = self.client.get_closed_trade_from_broker
                    res = await asyncio.to_thread(
                        fn, tid,
                        symbol=cur.get("symbol") or pos_data.get("symbol"),
                        since_iso=str(since_iso) if since_iso else None,
                        entry_price=float(entry_p) if entry_p else None,
                        direction=str(dir_h or "") or None,
                    )
                    if not isinstance(res, dict):
                        continue
                    cur_after = self._closed_by_ticket.get(tid)
                    if cur_after is not None and cur_after.get("broker_pnl"):
                        return
                    b_profit = res.get("profit")
                    cur_rec = cur_after or cur
                    merged_pos = dict(cur_rec)
                    merged_pos["ticket"] = tid
                    merged_pos["exit_price"] = res.get("exit_price") or merged_pos.get("exit_price")
                    if b_profit is not None:
                        merged_pos["realized_profit"] = b_profit
                    self.note_closed(
                        merged_pos,
                        exit_reason=str(res.get("close_reason") or cur_rec.get("exit_reason") or ""),
                        score=float(cur_rec.get("score") or 0),
                        balance=float(cur_rec.get("balance") or 0),
                        profit=b_profit,
                        broker_confirmed=b_profit is not None,
                        closed_at=str(res.get("closed_at") or ""),
                        exit_price=float(res.get("exit_price") or 0) if res.get("exit_price") else None,
                        exit_confirmed=True,
                    )
                    if b_profit is not None:
                        return
                except Exception as exc:
                    logger.warning("Broker reconcile failed for ticket %s: %s", tid, exc)
                    return

        t = loop.create_task(_worker())
        self._reconcile_tasks.add(t)
        t.add_done_callback(self._reconcile_tasks.discard)

    def _todays_closed_pnl_memory(self) -> float:
        today = datetime.utcnow().date().isoformat()
        total = 0.0
        for h in self._closed_by_ticket.values():
            if str(h.get("closed_at") or "").startswith(today):
                total += float(h.get("profit", 0) or 0)
        return total

    def _schedule_today_pnl_load(self, today: str) -> None:
        self._ensure_db_loaded()

    def _record_vanished(self) -> None:
        now = time.time()
        current_tids = {str(p.get("ticket")) for p in self.open_positions if p.get("ticket") is not None}
        grace = float(getattr(cfg, "POSITION_GRACE_SECONDS", 30) or 30)
        for tid, snap in list(self._last_open_snapshot.items()):
            if tid in current_tids or tid in self._closed_tickets:
                self._vanish_since.pop(tid, None)
                continue
            first_missing = self._vanish_since.setdefault(tid, now)
            if now - first_missing >= max(grace, 30.0):
                self.note_closed(snap, exit_reason="external_close")
                self._vanish_since.pop(tid, None)
                self._last_open_snapshot.pop(tid, None)

    def refresh(self, symbols: list = None) -> Dict:
        self._ensure_db_loaded()
        if not self._preload_done and self._owner_ident():
            self.stale = True
            return self.summary()
        if self.client is None:
            self.stale = True
            return self.summary()
        try:
            pos_list = self.client.get_positions(
                symbol=None, magic=self.magic, owned_tickets=self._owned_tickets, force_refresh=False
            )
        except Exception as exc:
            logger.warning("PositionManager get_positions error: %s", exc)
            pos_list = None

        now = time.time()
        cutoff = now - 30.0
        self._closed_tickets = {k: ts for k, ts in self._closed_tickets.items() if ts > cutoff}
        self._booked_tickets = {k: ts for k, ts in self._booked_tickets.items() if ts > now - 86400}

        if pos_list is None:
            self.stale = True
            open_pnl = sum(float(p.get("profit") or 0) for p in self.open_positions)
            self._recompute_realized()
            self.daily_pnl = self._db_today_realized + open_pnl
            self.in_event = bool(self.open_positions)
            self.open_count = len(self.open_positions)
            return self.summary()

        self.stale = False
        new_positions: List[Dict] = []
        new_tickets_now: Set[str] = set()
        to_persist: List[Dict] = []
        for raw in pos_list:
            p = dict(raw)
            p_sym = self._symbol_name(p)
            p["_symbol_code"] = p_sym
            if not p.get("symbol"):
                p["symbol"] = p_sym
            tid = _bare(p.get("ticket"))
            p["ticket"] = tid or p.get("ticket")
            if tid:
                new_tickets_now.add(tid)
                self._owned_tickets.add(tid)
            if tid and tid in self._closed_tickets:
                continue
            new_positions.append(p)
            p_open = float(p.get("price_open") or 0)
            key_sig = (round(float(p.get("volume") or 0), 4), round(p_open, 5))
            if tid and self._persisted_open.get(tid) != key_sig:
                self._persisted_open[tid] = key_sig
                to_persist.append(p)
        self._persisted_open = {k: v for k, v in self._persisted_open.items() if k in new_tickets_now}

        self.open_positions = new_positions
        self._sync_ownership_to_client()
        if to_persist:
            self._persist_open_rows(to_persist)
        self._record_vanished()

        self._last_open_snapshot = {str(p.get("ticket")): dict(p) for p in self.open_positions if p.get("ticket")}

        open_pnl = sum(float(p.get("profit") or 0) for p in self.open_positions)
        if self.open_positions and not self.in_event:
            self._event_start_ts = time.time()
        if not self.open_positions:
            self._event_start_ts = None
        event_closed = [
            h for h in self.closed_history
            if self._event_start_ts and str(h.get("closed_at") or "") >= datetime.utcfromtimestamp(self._event_start_ts).isoformat()
        ]
        event_closed_pnl = sum(float(p.get("profit") or 0) for p in event_closed)
        self.event_pnl = open_pnl + event_closed_pnl

        today = datetime.utcnow().date().isoformat()
        if self._db_today_date != today:
            self._db_today_date = today
            self._db_today_loaded_at = 0.0
            self._ensure_db_loaded()
        self._recompute_realized()
        self.daily_pnl = self._db_today_realized + open_pnl

        self.in_event = bool(self.open_positions)
        self.open_count = len(self.open_positions)
        return self.summary()

    def summary(self) -> Dict:
        open_pnl = sum(float(p.get("profit") or 0) for p in self.open_positions)
        return {
            "open_count": len(self.open_positions),
            "positions": self.open_positions,
            "event_pnl": round(self.event_pnl, 2),
            "daily_pnl": round(self.daily_pnl, 2),
            "in_event": self.in_event,
            "stale": self.stale,
            "today_net_pnl": round(self._db_today_realized, 2),
            "open_pnl": round(open_pnl, 2),
            "trades_version": self.trades_version,
            "last_trade_event_at": self.last_trade_event_at,
        }

    def clear_history(self) -> None:
        self._closed_by_ticket.clear()
        self.closed_history.clear()
        self._closed_tickets.clear()
        self._booked_tickets.clear()
        self._vanish_since.clear()
        self._reconcile_attempts.clear()
        self.daily_pnl = 0.0
        self.event_pnl = 0.0
        self._db_today_realized = 0.0
        self._today_net_pnl = 0.0
        self.trades_version += 1
        self.last_trade_event_at = datetime.utcnow().isoformat()

    def has_position(self, ticket) -> bool:
        ticket_str = str(ticket)
        return any(str(p.get("ticket")) == ticket_str for p in self.open_positions)

    def get_total_volume(self) -> float:
        return sum(float(p.get("volume") or 0) for p in self.open_positions)

    def get_direction_counts(self) -> Dict[str, int]:
        buys = sum(1 for p in self.open_positions if p.get("type") == "BUY")
        sells = sum(1 for p in self.open_positions if p.get("type") == "SELL")
        return {"BUY": buys, "SELL": sells}
