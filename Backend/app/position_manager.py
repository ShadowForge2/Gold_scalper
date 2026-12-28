import time
from typing import List, Dict, Optional, Any
from datetime import datetime, timezone
import config as cfg


class PositionManager:
    def __init__(self, client: Any):
        self.client = client
        self.magic = cfg.MAGIC_NUMBER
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

    def note_closed(self, pos_data: Dict, exit_reason: str = "", score: float = 0.0, balance: float = 0.0) -> None:
        ticket = pos_data.get("ticket")
        if ticket is None:
            return
        tid = str(ticket)
        now_ts = time.time()
        self._booked_tickets = {
            k: v for k, v in self._booked_tickets.items() if now_ts - v < 86400
        }
        if (tid in self._booked_tickets or tid in self._closed_tickets
                or any(str(h.get("ticket")) == tid for h in self.closed_history)):
            return
        self._booked_tickets[tid] = now_ts
        self._closed_tickets[tid] = now_ts
        closed_at = datetime.utcnow().isoformat()
        entry_time = pos_data.get("time", "")
        if hasattr(entry_time, "isoformat"):
            entry_time = entry_time.isoformat()
        self.closed_history.append({
            "ticket": ticket,
            "type": pos_data.get("type", "UNKNOWN"),
            "volume": pos_data.get("volume", 0),
            "entry_price": pos_data.get("price_open", 0),
            "exit_price": pos_data.get("price_close", pos_data.get("price_current", 0)),
            "profit": pos_data.get("profit", 0),
            "swap": pos_data.get("swap", 0),
            "symbol": pos_data.get("symbol", ""),
            "closed_at": closed_at,
            "entry_time": entry_time,
            "exit_reason": exit_reason,
            "score": score,
            "balance": balance,
        })
        if len(self.closed_history) > 500:
            self.closed_history = self.closed_history[-400:]
        # Persist closed trade for long-term analytics (best-effort).
        try:
            import asyncio
            from app import database as dbm
            ident = (
                getattr(self, 'owner_identifier', None)
                or getattr(self.client, 'canonical_identifier', None)
                or getattr(self.client, 'identifier', None)
                or 'unknown'
            )
            row = {
                "identifier": str(ident),
                "ticket": str(ticket),
                "symbol": str(pos_data.get("symbol", "")),
                "direction": str(pos_data.get("type", "")),
                "volume": float(pos_data.get("volume", 0) or 0),
                "entry_price": float(pos_data.get("price_open", 0) or 0),
                "exit_price": float(pos_data.get("price_close", pos_data.get("price_current", 0)) or 0),
                "profit": float(pos_data.get("profit", 0) or 0),
                "swap": float(pos_data.get("swap", 0) or 0),
                "opened_at": str(entry_time or ""),
                "closed_at": closed_at,
                "exit_reason": str(exit_reason or ""),
                "score": float(score or 0),
                "balance": float(balance or 0),
            }
            async def _save():
                try:
                    existing = await dbm.fetch_one(
                        "SELECT 1 FROM trade_history WHERE identifier = :identifier AND ticket = :ticket LIMIT 1",
                        {"identifier": row["identifier"], "ticket": row["ticket"]},
                    )
                    if existing:
                        return
                    await dbm.execute(
                        """INSERT INTO trade_history (identifier,ticket,symbol,direction,volume,entry_price,exit_price,profit,swap,opened_at,closed_at,exit_reason,score,balance)
                           VALUES (:identifier,:ticket,:symbol,:direction,:volume,:entry_price,:exit_price,:profit,:swap,:opened_at,:closed_at,:exit_reason,:score,:balance)
                           ON CONFLICT(identifier,ticket,closed_at) DO NOTHING""",
                        row,
                    )
                    # refresh today's realized PnL after persisting
                    self._db_today_loaded_at = 0.0
                except Exception:
                    pass
            try:
                loop = asyncio.get_running_loop()
                loop.create_task(_save())
            except RuntimeError:
                pass
        except Exception:
            pass

    def _todays_closed_pnl_memory(self) -> float:
        today = datetime.utcnow().date().isoformat()
        total = 0.0
        for h in self.closed_history:
            closed_at = str(h.get("closed_at") or "")
            if closed_at.startswith(today):
                total += float(h.get("profit", 0) or 0)
        return total

    def _schedule_today_pnl_load(self, today: str) -> None:
        now = time.time()
        if self._db_today_loading:
            return
        if self._db_today_date == today and (now - self._db_today_loaded_at) < 30:
            return
        ident = (
            getattr(self, 'owner_identifier', None)
            or getattr(self.client, 'canonical_identifier', None)
            or getattr(self.client, 'identifier', None)
            or ''
        )
        if not ident:
            return
        try:
            import asyncio
            from app import database as dbm
        except Exception:
            return

        async def _load():
            self._db_today_loading = True
            try:
                row = await dbm.fetch_one(
                    """SELECT COALESCE(SUM(profit), 0) AS pnl
                       FROM trade_history
                       WHERE identifier = :id AND closed_at >= :start AND closed_at < :end""",
                    {"id": str(ident), "start": today + "T00:00:00", "end": today + "T23:59:59.999999"},
                )
                if row:
                    self._db_today_realized = float(row.get("pnl") or 0.0)
                    self._db_today_date = today
                    self._db_today_loaded_at = time.time()
            except Exception:
                pass
            finally:
                self._db_today_loading = False

        try:
            loop = asyncio.get_running_loop()
            loop.create_task(_load())
        except RuntimeError:
            pass

    def refresh(self, symbols: list = None) -> Dict:
        if self.client is None:
            return self.summary()
        syms = symbols or list(getattr(cfg, 'SYMBOLS', [cfg.SYMBOL]))
        all_positions = []
        for sym in syms:
            raw_positions = self.client.get_positions(magic=self.magic, symbol=sym) or []
            for p in raw_positions:
                p["_symbol_code"] = sym
            all_positions.extend(raw_positions)
        now = time.time()
        cutoff = now - 30.0
        self._closed_tickets = {
            tid: ts for tid, ts in self._closed_tickets.items()
            if ts > cutoff
        }
        self.open_positions = [
            p for p in all_positions
            if str(p.get("ticket", "")) not in self._closed_tickets
        ]
        open_pnl = sum(p.get("profit", 0) for p in self.open_positions)
        if self.open_positions and not self.in_event:
            self._event_start_ts = time.time()
        if not self.open_positions:
            self._event_start_ts = None
        event_closed = [
            h for h in self.closed_history
            if self._event_start_ts and h.get("closed_at", "") >= datetime.utcfromtimestamp(self._event_start_ts).isoformat()
        ]
        event_closed_pnl = sum(p.get("profit", 0) for p in event_closed)
        self.event_pnl = open_pnl + event_closed_pnl

        today = datetime.utcnow().date().isoformat()
        if self._db_today_date != today:
            self._db_today_realized = 0.0
            self._db_today_date = today
            self._db_today_loaded_at = 0.0
        self._schedule_today_pnl_load(today)
        # Prefer DB-backed today's realized PnL (survives restarts), fall back to in-memory.
        mem_today = self._todays_closed_pnl_memory()
        realized_today = self._db_today_realized if self._db_today_loaded_at > 0 else mem_today
        # If memory has more (just-closed not yet in DB), use memory.
        if abs(mem_today) > abs(realized_today):
            realized_today = mem_today
        self.daily_pnl = realized_today + open_pnl

        self.in_event = len(self.open_positions) > 0
        self.open_count = len(self.open_positions)
        return self.summary()

    def summary(self) -> Dict:
        return {
            "open_count": len(self.open_positions),
            "positions": self.open_positions,
            "event_pnl": round(self.event_pnl, 2),
            "daily_pnl": round(self.daily_pnl, 2),
            "in_event": self.in_event,
        }

    def has_position(self, ticket) -> bool:
        ticket_str = str(ticket)
        return any(str(p.get("ticket")) == ticket_str for p in self.open_positions)

    def get_total_volume(self) -> float:
        return sum(p.get("volume", 0) for p in self.open_positions)

    def get_direction_counts(self) -> Dict[str, int]:
        buys = sum(1 for p in self.open_positions if p.get("type") == "BUY")
        sells = sum(1 for p in self.open_positions if p.get("type") == "SELL")
        return {"BUY": buys, "SELL": sells}
