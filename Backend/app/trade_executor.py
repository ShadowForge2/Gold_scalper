from typing import Optional, Dict, List, Any
from app.logger import BotLogger
import config as cfg


class TradeExecutor:
    def __init__(self, client: Any, logger: BotLogger):
        self.client = client
        self.logger = logger

    async def open_market(self, symbol: str, direction: str,
                          volume: float, magic: int = cfg.MAGIC_NUMBER,
                          comment: str = cfg.COMMENT,
                          slippage: int = cfg.MAX_SLIPPAGE_PIPS,
                          expected_price: float = 0.0) -> Optional[Any]:

        try:
            ticket = await self.client.open_position(
                symbol=symbol, direction=direction, volume=volume,
                magic=magic, comment=comment, slippage=slippage
            )
        except Exception as e:
            self.logger.error(f"Order exception for {symbol} {direction}: {e}")
            return None
        if ticket is not None:
            if expected_price > 0:
                info = self.client.get_symbol_info(symbol) if hasattr(self.client, 'get_symbol_info') else None
                if info:
                    actual_price = float(info.get("bid", 0) if direction == "SELL" else info.get("ask", 0))
                    slip = abs(actual_price - expected_price)
                    slip_pips = slip * 10  # approx for gold
                    if slip_pips > slippage:
                        self.logger.warning(
                            f"Slippage {slip_pips:.1f}p exceeds max {slippage:.1f}p "
                            f"(expected ${expected_price:.2f} got ${actual_price:.2f})"
                        )
            self.logger.trade(
                f"Opened {direction} {volume:.2f} {symbol} "
                f"@ ticket {ticket}"
            )
            return ticket
        else:
            err_attr = getattr(self.client, "last_order_error", None)
            err_detail = ""
            if err_attr is not None:
                try:
                    err_detail = err_attr() if callable(err_attr) else str(err_attr)
                except Exception:
                    err_detail = str(getattr(self.client, "last_order_error", ""))
            suffix = f": {err_detail}" if err_detail else ""
            self.logger.error(f"Order failed for {symbol} {direction}{suffix}")
            return None

    def close_position_detailed(self, ticket) -> Optional[Dict]:
        try:
            if hasattr(self.client, "close_position_detailed"):
                d = self.client.close_position_detailed(ticket)
                if d is not None:
                    tid = ticket.get("ticket") if isinstance(ticket, dict) else ticket
                    self.logger.trade(f"Closed position {tid}")
                return d
            ok = self.client.close_position(ticket)
            return {"ticket": str(ticket), "exit_confirmed": bool(ok), "broker_confirmed": False} if ok else None
        except Exception as e:
            tid = ticket.get("ticket") if isinstance(ticket, dict) else ticket
            self.logger.error(f"Exception closing position {tid}: {e}")
            return None

    def close_position(self, ticket: int) -> bool:
        d = self.close_position_detailed(ticket)
        if d is None:
            self.logger.warning(f"Position {ticket} not found or close failed")
            return False
        return True

    def close_all_bot_positions(self, symbol: Optional[str] = None, magic: Optional[int] = None) -> List[Dict]:
        m = magic if magic is not None else getattr(cfg, "MAGIC_NUMBER", 0)
        try:
            positions = self.client.get_positions(symbol=symbol, magic=m, force_refresh=True)
        except TypeError:
            positions = self.client.get_positions(symbol=symbol, magic=m)
        except Exception as e:
            self.logger.warning(f"Failed to fetch positions for close_all_bot_positions: {e}")
            return []
        if positions is None:
            self.logger.warning(f"Positions unavailable for close_all_bot_positions({symbol}) - skipping close")
            return []
        closed = []
        for pos in positions:
            ticket = pos.get("ticket")
            if not ticket:
                continue
            d = self.close_position_detailed(ticket)
            if d is None:
                continue
            merged = dict(pos)
            merged.update({k: v for k, v in d.items() if v is not None or k in ("profit",)})
            if d.get("profit") is not None:
                merged["realized_profit"] = d["profit"]
                merged["profit"] = d["profit"]
            merged.setdefault("price_close", merged.get("price_exit") or merged.get("price_current"))
            if d.get("close_reason_hint") and d.get("close_reason_hint") not in ("USER",):
                merged.setdefault("close_reason_hint", d.get("close_reason_hint"))
            closed.append(merged)
        if closed:
            scope = symbol or "all"
            self.logger.info(f"Closed {len(closed)} bot position(s) for {scope}")
        return closed

    def close_all_positions(self, symbol: Optional[str] = None) -> int:
        positions = self.client.get_positions(symbol=symbol) or []
        closed = 0
        for pos in positions:
            ticket = pos.get("ticket")
            if ticket and self.close_position(ticket):
                closed += 1
        return closed
