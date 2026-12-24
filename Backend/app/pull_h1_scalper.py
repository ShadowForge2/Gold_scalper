"""
PullPrevH1Scalper — live, stateful M5 pullback-into-H1-trend scalper.

Replicates `_bt_pull_prevh1.py` (pull/prevh1/trail25) as a persistent
per-symbol state machine so the bot can trade it live:

  DIR   : direction of the last COMPLETED H1 candle body (h1dir).
  ENTRY : on M5, two consecutive closes in the h1dir direction, then a
          pullback >= pull_r * ATR against it, then the next M5 close turns
          back in the h1dir direction  ->  ENTER at that close.
          The 3-4 completed M5 candles BEFORE entry set the expectation:
          strong aligned bodies with small wicks = OPTIMISTIC (let it travel);
          wicky/doji/rejection candles = PESSIMISTIC (tiny-profit floor exit).
  EXIT  : the exit is a BANKER — profit is locked by the broker/bot-managed
          profit floor; a losing trade is never closed by profit logic.
          Engine exits (pump_tip, trail, signal_flip) take precedence over the
          profit floor, which waits as the tiny-profit fallback. On OPTIMISTIC
          trades the floor stays off until the wave proves itself. No time kill:
            * pump_tip   - a single M5 candle whose favourable body >= pump_atr
                           x ATR is a profit surge that may never return: bank it
                           at that candle's close (only when net profitable).
            * trail      - the M5 close gives back >= trail_r of the favourable
                           wave: a retracement close, only when net profitable.
            * signal_flip— a valid pull setup fires in the OPPOSITE direction
                           (the mirrored entry trigger): the trend opposed us,
                           so close now (may be at a loss).
            * profit floor - the ratcheted broker stop / bot price-touch banks the
                           protected wave once price returns to that level;
                           pessimistic trades arm it on a tiny profit, optimistic
                           trades wait for wave >= pump_atr x ATR before arming.
          max_hold_bars <= 0 DISABLES the horizon cap entirely (no clock).
  RE-ENTRY: only after a PROFITABLE close.
          * continuation ("buy more"): if the just-closed trade was profitable,
            the H1 signal is STILL active in the same direction and price has
            RETRACED BACK to/beyond the closed entry (e.g. long closed after
            100 -> 110, price falls back to 99/98/100), re-enter there to bank
            another move in the same signal.
          * flip-reverse: a `signal_flip` close re-enters the opposite side only
            when that close was profitable.
          A LOSING close never re-enters/flips — it goes flat and waits for the
          next fresh pull setup (the next signal).

Live fill handling (same convention as the wave/momentum engines):
  - The engine emits an ENTER action when a trigger fires on a completed M5
    bar. The bot opens at market and calls confirm_entry(fill_price) with the
    ACTUAL fill, so the trailing wave is anchored to the real entry.
    cancel_entry() restores flat if the order is blocked.
  - Exits are emitted as pending actions; the bot closes at market and calls
    confirm_exit(). Until confirmed, the action is returned on every feed()
    so a failed close retries next tick.
"""

import os

import numpy as np
import pandas as pd

from app.candle_engine import compute_atr

ATR_PERIOD = 14


class PullPrevH1Scalper:
    def __init__(
        self,
        symbol: str,
        logger=None,
        pull_r: float = 0.30,
        trail_r: float = 0.35,
        max_hold_bars: int = 0,  # 0 = no time kill, profit exits only
        round_trip_price: float = 0.0,
        min_h1_bars: int = 30,
        pump_atr: float = 0.5,
        bigalign_enabled: bool = False,
        bigalign_mult: float = 1.0,
        continuation_reentry: bool = True,
        reverse_on_flip: bool = True,
        liquidity_filter: bool = False,
        liq_sweep_atr: float = 0.10,
        liq_retake_atr: float = 0.05,
        liq_reclaim_entry: bool = True,
        liq_reclaim_max_age: int = 3,
        disaster_reeval_atr: float = 1.0,
        regime_lookback: int = 4,
        regime_min_body: float = 0.55,
        regime_max_wick: float = 0.35,
        regime_weak_wick: float = 0.50,
        regime_strong_bars: int = 2,
    ):
        self.symbol = symbol
        self._logger = logger
        self.pull_r = float(pull_r)
        self.trail_r = float(trail_r)
        self.max_hold_bars = int(max_hold_bars)
        self.round_trip_price = float(round_trip_price)
        self.min_h1_bars = int(min_h1_bars)
        # Pattern-recognition gate ("bigalign"): only take a pull entry when the
        # completed H1 candle body is large (>= bigalign_mult x H1-ATR) AND its
        # direction aligns with the entry. Filters out weak/chop H1 bodies that
        # reverse and bleed; validated by _bt_pull_gates.py to lift WR ~50->62%
        # and PF ~1.4-1.7 -> ~3.0-3.7 consistently across 2022-2025.
        self.bigalign_enabled = bool(bigalign_enabled)
        self.bigalign_mult = float(bigalign_mult)
        # Continuation re-entry ("buy more"): after a PROFITABLE close, if the
        # H1 signal is still active in that direction and price RETRACES BACK
        # to (or beyond) the closed trade's entry, re-enter there to bank
        # another move. A losing close never continuation-re-enters.
        self.continuation_reentry = bool(continuation_reentry)
        # Flip-and-reverse: when a PROFITABLE trade is closed by a valid
        # OPPOSITE pull signal ("signal_flip"), that signal is also an entry —
        # open the opposite side as soon as the close fills. A losing flip
        # close never reverses; it waits for the next signal.
        self.reverse_on_flip = bool(reverse_on_flip)
        # Liquidity intelligence (ENTRY LAYER ONLY — exits/risk untouched).
        # Continuously reads H1 pools (prior H1 high/low) and M5 sweep+reclaim
        # events to avoid trapped entries and to trigger reclaim-point entries.
        self.liquidity_filter = bool(liquidity_filter)
        self.liq_sweep_atr = float(liq_sweep_atr)
        self.liq_retake_atr = float(liq_retake_atr)
        self.liq_reclaim_entry = bool(liq_reclaim_entry)
        self.liq_reclaim_max_age = max(1, int(liq_reclaim_max_age))
        # Immediate post-disaster re-evaluation: a sudden adverse LIVE move of
        # this many ATR from the last completed close is treated as the signal
        # changing with the market (used when the broker disaster stop fires).
        self.disaster_reeval_atr = float(disaster_reeval_atr)
        # PUMP_ATR: a single M5 candle whose favorable body exceeds this multiple
        # of the H1 ATR is a sudden profit surge - exit at that candle's close to
        # capture the tip (only when the trade is profitable).
        self.pump_atr = float(pump_atr)
        # Entry regime from the candles BEFORE entry. Pessimistic trades use the
        # tiny-profit floor as the expectation exit; optimistic trades wait for
        # a proven move before that floor arms, leaving pump/trail/flip as the
        # opportunity-seeking exits.
        self.regime_lookback = max(1, int(regime_lookback))
        self.regime_min_body = float(regime_min_body)
        self.regime_max_wick = float(regime_max_wick)
        self.regime_weak_wick = float(regime_weak_wick)
        self.regime_strong_bars = max(1, int(regime_strong_bars))
        self._entry_regime = "pessimistic"

        # M1 cache (naive UTC, sorted, deduped); M5/H1 resampled on demand.
        self._cache = None
        self._max_cache_bars = int(os.environ.get("PULL_MAX_CACHE_BARS", "20000"))

        # State
        self._last_m5_ts = None      # last fully processed completed M5 bar
        self._last_m5_close = None
        self._last_m5_body = 0.0     # |close-open| of that bar (spike detector)
        self._c5 = []                # last 5 completed M5 closes (newest last)
        self._c5_ts = []
        self._atr = 0.0              # ATR of the last completed H1 candle
        self._atr_entry = 0.0        # ATR at entry (for daily-guard R bookkeeping)
        self._h1dir = 0              # sign of last completed H1 body
        self._h1body = 0.0           # magnitude (price) of last completed H1 body
        self._pos = 0                # 1 long / -1 short / 0 flat
        self._entry = 0.0
        self._hold = 0               # completed M5 bars since entry
        self._run_ext = 0.0
        self._pending = None

        # Last closed trade (for continuation re-entry / "buy more")
        self._last_closed_dir = 0
        self._last_closed_entry = 0.0
        # Whether that last close was PROFITABLE (realised P&L net of round-trip
        # cost > 0). Re-entry (continuation) and flip-reverse are allowed ONLY
        # after a profitable close; a losing close waits for the next signal.
        self._last_closed_profit = False

        # Liquidity context (dynamic): prior completed H1 high/low pools and the
        # trap state of the last completed H1 signal candle.
        self._liq_ref_high = 0.0
        self._liq_ref_low = 0.0
        self._liq_sweep_high = False
        self._liq_sweep_low = False
        # Live M5 reclaim signal: +1 = swept prior low then closed back above
        # (bullish reclaim), -1 = swept prior high then closed back below.
        self._liq_reclaim_dir = 0
        self._liq_reclaim_close = 0.0
        self._liq_reclaim_level = 0.0
        self._liq_reclaim_age = 999

        # Daily guard state
        self._daily_r = 0.0
        self._daily_day = None

    def _log(self, msg):
        if self._logger is not None:
            try:
                self._logger.info(f"Pull[{self.symbol}] {msg}")
            except Exception:
                pass

    # ── data plumbing ────────────────────────────────────────────────

    def set_history(self, df: pd.DataFrame) -> None:
        idx = self._normalize(df)
        if idx is None or len(idx) == 0:
            return
        if self._cache is None:
            self._cache = idx
        else:
            self._cache = pd.concat([self._cache, idx])
        self._cache = self._cache[~self._cache.index.duplicated(keep="last")].sort_index()
        if len(self._cache) > self._max_cache_bars:
            self._cache = self._cache.iloc[-self._max_cache_bars:]

    def _normalize(self, df: pd.DataFrame) -> pd.DataFrame:
        if df is None or len(df) == 0:
            return None
        idx = df.set_index("time") if "time" in df.columns else df.copy()
        for col in ("open", "high", "low", "close"):
            if col not in idx.columns:
                return None
            idx[col] = pd.to_numeric(idx[col], errors="coerce")
        if "tick_volume" not in idx.columns:
            idx["tick_volume"] = 0
        if getattr(idx.index, "tz", None) is not None:
            idx.index = idx.index.tz_convert("UTC").tz_localize(None)
        idx = idx[~idx.index.duplicated(keep="last")].sort_index()
        return idx

    def _resample(self, rule):
        cache = self._cache
        if cache is None or len(cache) == 0:
            return None
        return cache.resample(rule).agg({
            "open": "first", "high": "max", "low": "min", "close": "last",
        }).dropna()

    def _refresh_context(self, ts: pd.Timestamp):
        """Recompute h1dir + ATR from the last completed H1 candle before `ts`."""
        h1 = self._resample("1h")
        if h1 is None or len(h1) < 2:
            return
        hour = ts.floor("h")
        completed = h1[h1.index < hour]
        if len(completed) < self.min_h1_bars:
            return
        try:
            atr_ser = compute_atr(completed, ATR_PERIOD)
            self._atr = float(atr_ser.iloc[-1])
        except Exception:
            self._atr = 0.0
        row = completed.iloc[-1]
        self._h1dir = int(np.sign(float(row["close"]) - float(row["open"])))
        self._h1body = abs(float(row["close"]) - float(row["open"]))

        # Liquidity intelligence: did the signal H1 candle (the last COMPLETED
        # hour) sweep the PREVIOUS completed H1 high/low and close back inside?
        # This is the failed-breakout / stop-run signature used to skip entries
        # on the trapped side. Margins scale with H1-ATR.
        prior = completed.iloc[-2] if len(completed) >= 2 else None
        if prior is not None and self._atr > 0:
            self._liq_ref_high = float(prior["high"])
            self._liq_ref_low = float(prior["low"])
            sweep = self.liq_sweep_atr * self._atr
            retake = self.liq_retake_atr * self._atr
            self._liq_sweep_high = (
                float(row["high"]) >= self._liq_ref_high + sweep
                and float(row["close"]) <= self._liq_ref_high - retake
            )
            self._liq_sweep_low = (
                float(row["low"]) <= self._liq_ref_low - sweep
                and float(row["close"]) >= self._liq_ref_low + retake
            )
        else:
            self._liq_sweep_high = False
            self._liq_sweep_low = False

    def _classify_regime(self, dirn: int, before_ts=None) -> str:
        """Classify expectation from the M5 candles BEFORE the entry bar.

        Strong aligned bodies with small wicks mean the signal is optimistic and
        should be allowed to travel; wicky/doji/rejection candles mean a
        pessimistic, likely-short move where the tiny-profit floor is the exit.
        Defaults to pessimistic when the context is missing.
        """
        m5 = self._resample("5min")
        if m5 is None or m5.empty or dirn == 0:
            return "pessimistic"
        end = before_ts if before_ts is not None else self._last_m5_ts
        prior = m5 if end is None else m5[m5.index < end]
        prior = prior.tail(self.regime_lookback)
        if prior.empty:
            return "pessimistic"
        strong = 0
        weak = 0
        for _, b in prior.iterrows():
            o = float(b["open"])
            h = float(b["high"])
            l = float(b["low"])
            c = float(b["close"])
            rng = h - l
            if rng <= 0:
                continue
            body_ratio = abs(c - o) / rng
            wick_ratio = max(h - max(o, c), min(o, c) - l) / rng
            if ((c - o) * dirn > 0 and body_ratio >= self.regime_min_body
                    and wick_ratio <= self.regime_max_wick):
                strong += 1
            if (body_ratio <= 1.0 - self.regime_min_body
                    or wick_ratio >= self.regime_weak_wick):
                weak += 1
        if strong >= self.regime_strong_bars and strong > weak:
            return "optimistic"
        return "pessimistic"

    # ── warm-up ──────────────────────────────────────────────────────

    def warm_up(self, now_ts: float) -> bool:
        if self._cache is None or len(self._cache) < 3:
            return False
        now = pd.Timestamp(now_ts, unit="s")
        cur5 = now.floor("5min")
        m5 = self._resample("5min")
        if m5 is None:
            return False
        completed = m5[m5.index < cur5]
        if len(completed) == 0:
            return False
        self._refresh_context(completed.index[-1])
        if self._last_m5_ts is None:
            self._last_m5_ts = completed.index[-1]
            self._last_m5_close = float(completed["close"].iloc[-1])
            self._last_m5_body = abs(
                float(completed["close"].iloc[-1]) - float(completed["open"].iloc[-1])
            )
            # Prime the rolling window with the last few completed closes.
            tail = completed["close"].iloc[-5:]
            self._c5 = [float(v) for v in tail.values]
            self._c5_ts = list(tail.index)
            self._log(
                f"warmed up: h1dir={self._h1dir} atr={self._atr:.4f} "
                f"last_m5={self._last_m5_ts} ({len(self._cache)} M1 cached)"
            )
        return self._atr > 0 and self._h1dir != 0

    def adopt_position(self, direction: str, entry_price: float, atr: float = 0.0, age_bars: int = 0) -> None:
        self._pos = 1 if str(direction).upper() == "BUY" else -1
        self._entry = float(entry_price)
        self._run_ext = float(entry_price)
        # Anchor the hold clock to the position's REAL age: re-adopting a
        # still-open trade on recovery must not grant a fresh max-hold window
        # (each recovery resetting _hold to 0 let old trades dodge max_hold
        # forever — seen live as a 4h39m US30 trade that never fired at 24).
        self._hold = max(0, int(age_bars))
        self._pending = None
        if atr and atr > 0:
            self._atr = float(atr)
        self._atr_entry = self._atr
        self._entry_regime = self._classify_regime(self._pos)
        self._log(f"adopted {direction} @ {entry_price:.2f} (atr={self._atr:.4f}, "
                  f"regime={self._entry_regime})")

    # ── core feed ────────────────────────────────────────────────────

    def _roll_day(self, now: pd.Timestamp):
        day = now.date()
        if self._daily_day is None:
            self._daily_day = day
        elif day != self._daily_day:
            self._daily_day = day
            self._daily_r = 0.0

    def feed(self, recent_df: pd.DataFrame, now_ts: float):
        self.set_history(recent_df)
        self._roll_day(pd.Timestamp(now_ts, unit="s"))
        if self._pending is not None:
            return dict(self._pending)

        now = pd.Timestamp(now_ts, unit="s")
        cur5 = now.floor("5min")
        m5 = self._resample("5min")
        if m5 is None:
            return None
        completed = m5[m5.index < cur5]
        if len(completed) == 0:
            return None
        if self._last_m5_ts is None:
            self._last_m5_ts = completed.index[-1]
            self._last_m5_close = float(completed["close"].iloc[-1])
            self._refresh_context(completed.index[-1])
            return None

        new = completed[completed.index > self._last_m5_ts]
        if len(new) == 0:
            return None

        for ts, row in new.iterrows():
            bc = float(row["close"])
            self._refresh_context(ts)
            self._update_liquidity_reclaim(row)
            self._c5.append(bc)
            self._c5_ts.append(ts)
            if len(self._c5) > 5:
                self._c5 = self._c5[-5:]
                self._c5_ts = self._c5_ts[-5:]
            if self._pos == 0:
                self._evaluate_entry(ts, bc)
            else:
                self._evaluate_exit(ts, row)
            self._last_m5_ts = ts
            self._last_m5_close = bc
            self._last_m5_body = abs(bc - float(row["open"]))
            if self._pending is not None:
                return dict(self._pending)
        return None

    def _pull_setup_fires(self, dirn: int) -> bool:
        """True when the M5 pullback-into-trend trigger fires in ``dirn``.

        Shared by entry detection and by the opposite-signal close so that the
        bot looks for a closing opportunity with exactly the same pattern it
        uses to open: a two-close run, a pullback >= pull_r*ATR, then a turn
        bar back in ``dirn``.
        """
        if self._atr <= 0 or dirn == 0 or len(self._c5) < 5:
            return False
        c0, c1, c2, c3, c4 = self._c5
        # 2-close run aligned with the trend direction
        if (c2 - c1) * dirn <= 0 or (c1 - c0) * dirn <= 0:
            return False
        # pullback bar (c3) against the move, deep enough
        if (c2 - c3) * dirn < self.pull_r * self._atr:
            return False
        # turn bar (c4) back in the trend direction -> trigger
        if (c4 - c3) * dirn <= 0:
            return False
        # Pattern-recognition gate ("bigalign"): require a large H1 body so we
        # only trade pullbacks inside an impulse, not weak/chop H1 candles.
        if self.bigalign_enabled and self._h1body < self.bigalign_mult * self._atr:
            return False
        return True

    def _liquidity_blocks(self, dirn: int) -> bool:
        """True when ``dirn`` is the side trapped by a failed H1 liquidity sweep.

        A failed sweep ABOVE the prior H1 high (bearish rejection) traps BUYers;
        a failed sweep BELOW the prior H1 low (bullish reclaim) traps SELLers.
        Only the trapped side is skipped — the reclaim/rejection side is allowed.
        """
        if not self.liquidity_filter:
            return False
        if dirn > 0 and self._liq_sweep_high:
            return True
        if dirn < 0 and self._liq_sweep_low:
            return True
        return False

    def _liquidity_skip_msg(self, dirn: int, reason: str) -> str:
        side = "BUY" if dirn > 0 else "SELL"
        level = self._liq_ref_high if dirn > 0 else self._liq_ref_low
        swept = "high" if dirn > 0 else "low"
        return (f"skip {side} {reason}: liquidity trap — signal H1 swept prior "
                f"{swept} {level:.2f} and closed back inside")

    def _update_liquidity_reclaim(self, row: pd.DataFrame) -> None:
        """Detect a completed M5 sweep+reclaim of a prior-H1 pool.

        Bullish reclaim: wick below prior H1 low, close back above it (sell-side
        liquidity taken, price reclaimed) while H1 structure is up.
        Bearish reclaim is the mirror. Stored as a short-lived context signal so
        entry can fire at the reclaim point.
        """
        if not self.liquidity_filter or self._atr <= 0:
            return
        self._liq_reclaim_age += 1
        hi = float(row["high"])
        lo = float(row["low"])
        cl = float(row["close"])
        sweep = self.liq_sweep_atr * self._atr
        retake = self.liq_retake_atr * self._atr
        # Bullish reclaim: took sell-side liquidity below prior H1 low, closed back above.
        if (self._liq_ref_low > 0 and lo <= self._liq_ref_low - sweep
                and cl >= self._liq_ref_low + retake):
            self._liq_reclaim_dir = 1
            self._liq_reclaim_close = cl
            self._liq_reclaim_level = self._liq_ref_low
            self._liq_reclaim_age = 0
            self._log(f"liq reclaim BUY: swept low {self._liq_ref_low:.2f}, reclaimed close {cl:.2f}")
        # Bearish reclaim: took buy-side liquidity above prior H1 high, closed back below.
        elif (self._liq_ref_high > 0 and hi >= self._liq_ref_high + sweep
                and cl <= self._liq_ref_high - retake):
            self._liq_reclaim_dir = -1
            self._liq_reclaim_close = cl
            self._liq_reclaim_level = self._liq_ref_high
            self._liq_reclaim_age = 0
            self._log(f"liq reclaim SELL: swept high {self._liq_ref_high:.2f}, reclaimed close {cl:.2f}")

    def _evaluate_entry(self, ts: pd.Timestamp, bc: float):
        if self._atr <= 0 or self._h1dir == 0:
            return
        reason = None
        entry_px = bc
        if self._pull_setup_fires(self._h1dir):
            reason = "pull"
        # Continuation re-entry ("buy more"): the previous trade has already
        # been closed (profit banked). Only re-enter if that close was
        # PROFITABLE — a losing close must wait for the next fresh signal. If
        # the H1 signal is still active in that direction and price has
        # RETRACED BACK to or beyond the closed trade's entry (e.g. long closed
        # after running 100 -> 110, price falls back to 99/98/100), re-enter
        # there to bank another move in the same still-active signal.
        elif (self.continuation_reentry and self._last_closed_profit
                and self._last_closed_entry > 0
                and self._h1dir == self._last_closed_dir):
            retraced_to_entry = ((self._h1dir > 0 and bc <= self._last_closed_entry)
                                 or (self._h1dir < 0 and bc >= self._last_closed_entry))
            if retraced_to_entry:
                reason = "continuation"
        # Liquidity reclaim entry: a recent M5 bar swept a prior-H1 pool and
        # reclaimed it, aligned with H1 structure. Enter at the reclaim close
        # (contextual, smarter point) instead of waiting for the generic pull.
        elif (self.liq_reclaim_entry and self._liq_reclaim_dir == self._h1dir
                and self._liq_reclaim_age <= self.liq_reclaim_max_age
                and self._liq_reclaim_close > 0):
            bigalign_ok = (not self.bigalign_enabled) or (self._h1body >= self.bigalign_mult * self._atr)
            if bigalign_ok:
                reason = "liq_reclaim"
                entry_px = float(self._liq_reclaim_close)
        if reason is None:
            return
        dirn = self._h1dir
        if self._liquidity_blocks(dirn):
            self._log(self._liquidity_skip_msg(dirn, reason))
            return
        regime = self._classify_regime(dirn, ts)
        self._pending = {
            "type": "enter",
            "direction": "BUY" if self._h1dir > 0 else "SELL",
            "entry": entry_px,
            "reason": reason,
            "regime": regime,
        }
        self._log(f"{reason} {regime} entry -> {entry_px:.2f}")

    def _evaluate_exit(self, ts: pd.Timestamp, row: pd.DataFrame):
        dirn = self._pos
        bc = float(row["close"])
        bar_high = float(row["high"])
        bar_low = float(row["low"])
        self._hold += 1
        # Track the true favourable extreme (wick), not just close, so a profit
        # that happened intra-bar is remembered and can be banked.
        if dirn > 0:
            self._run_ext = max(self._run_ext, bar_high)
        else:
            self._run_ext = min(self._run_ext, bar_low)
        # Sudden-pump tip exit: a single M5 candle whose favorable body exceeds
        # pump_atr * ATR is treated as a profit surge - bank it at that close
        # only when the trade is already net profitable.
        body = (float(row["close"]) - float(row["open"])) * dirn
        if self._atr > 0 and body >= self.pump_atr * self._atr and (bc - self._entry) * dirn > self.round_trip_price:
            self._pending = {"type": "exit", "reason": "pump_tip", "price": bc}
            return
        adverse = float(row["low"]) if dirn > 0 else float(row["high"])
        wave = (self._run_ext - self._entry) * dirn
        back_wick = (self._run_ext - adverse) * dirn
        if (wave > 0 and back_wick >= self.trail_r * wave
                and (bc - self._entry) * dirn > self.round_trip_price):
            self._pending = {"type": "exit", "reason": "trail", "price": bc}
            return
        if self._h1dir == -dirn and self._pull_setup_fires(self._h1dir):
            # Closing opportunity: the trend has flipped against the position
            # and the SAME pull-into-H1 trigger that opens trades now fires in
            # the opposite direction. Liquidity context can veto a binary/chop
            # flip when the flip side is a trapped sweep (not a real reversal).
            if self._liquidity_blocks(self._h1dir):
                self._log(self._liquidity_skip_msg(self._h1dir, "flip-close") + " — holding")
            else:
                self._pending = {"type": "exit", "reason": "signal_flip", "price": bc}
        elif self.max_hold_bars > 0 and self._hold >= self.max_hold_bars:
            self._pending = {"type": "exit", "reason": "max_hold", "price": bc}

    # ── confirm / cancel ─────────────────────────────────────────────

    def confirm_entry(self, fill_price: float) -> None:
        p = self._pending
        if p is None or p.get("type") != "enter":
            return
        self._pos = 1 if p["direction"] == "BUY" else -1
        self._entry = float(fill_price)
        self._run_ext = float(fill_price)
        self._hold = 0
        self._atr_entry = self._atr
        self._entry_regime = str(p.get("regime", "pessimistic"))
        self._pending = None
        self._log(f"confirmed {self._pos:+d} @ {fill_price:.2f} "
                  f"regime={self._entry_regime}")

    def adopt_early_entry(self, fill_price: float, direction: str, regime: str = "pessimistic") -> None:
        self._pos = 1 if str(direction).upper() == "BUY" else -1
        self._entry = float(fill_price)
        self._run_ext = float(fill_price)
        self._hold = 0
        self._atr_entry = self._atr
        self._entry_regime = str(regime or "pessimistic")
        self._pending = None
        self._log(f"adopted CLID early {self._pos:+d} @ {fill_price:.2f} regime={self._entry_regime}")

    def cancel_entry(self) -> None:
        if self._pending is not None and self._pending.get("type") == "enter":
            self._pending = None

    def observe_live_price(self, price: float) -> None:
        if self._pos == 0:
            return
        px = float(price or 0)
        if px <= 0:
            return
        if self._pos > 0:
            if px > self._run_ext:
                self._run_ext = px
        elif self._run_ext == 0 or px < self._run_ext:
            self._run_ext = px

    def arm_exit(self, reason: str, price: float) -> None:
        if self._pos == 0:
            return
        self._pending = {"type": "exit", "reason": reason, "price": float(price)}

    def trail_stop_level(self) -> float:
        """Broker-side profit-floor level for a long (+1) or short (-1) trade.

        Stop sits at the tracked peak minus trail_r of the wave, banking
        (1-trail_r) of the move. It is armed only after the peak covers the
        round-trip cost, and never sits below net breakeven.
        """
        if self._pos == 0 or self._run_ext == 0.0 or self._entry == 0.0:
            return 0.0
        wave = (self._run_ext - self._entry) * self._pos
        if wave <= self.round_trip_price:
            return 0.0
        if (self._entry_regime == "optimistic" and self._atr > 0
                and wave < self.pump_atr * self._atr):
            return 0.0
        level = float(self._run_ext - (self.trail_r * wave * self._pos))
        breakeven = float(self._entry + (self.round_trip_price * self._pos))
        if (level - breakeven) * self._pos < 0:
            level = breakeven
        return level

    def disaster_stop_level(self, price: float, mult: float) -> float:
        """Wide broker disaster-stop level, ``mult`` x ATR away from ``price``.

        This is a flash-crash guard only — it is deliberately far from market so
        normal retracements never reach it. Returns 0.0 when flat/no ATR.
        """
        if self._pos == 0 or self._atr <= 0 or mult <= 0 or price <= 0:
            return 0.0
        if self._pos > 0:
            return float(price - mult * self._atr)
        return float(price + mult * self._atr)

    def last_bar_normal(self) -> bool:
        """True when the last completed M5 bar was NOT a spike.

        A spike body (>= pump_atr x ATR) is exactly what the disaster stop is
        meant to catch, so the bot must not re-arm the stop away on such a bar.
        """
        if self._atr <= 0:
            return True
        return self._last_m5_body < self.pump_atr * self._atr

    def _book_close(self, px: float) -> int:
        """Reset the open position and record its R; returns the closed side.

        Shared by confirm_exit() (bot-driven close) and force_flat() (the broker
        closed on its own). Keeping one path means daily-R bookkeeping and the
        continuation/reversal anchors stay consistent either way.
        """
        atr_ref = self._atr_entry if self._atr_entry > 0 else self._atr
        profitable = False
        if px and self._pos != 0:
            gross_price = (px - self._entry) * self._pos
            if atr_ref > 0:
                r = gross_price / atr_ref - (self.round_trip_price / atr_ref)
                self._daily_r += r
                profitable = r > 0
                self._log(f"closed {self._pos:+d} @ {px:.2f} r={r:+.3f} "
                          f"daily_r={self._daily_r:+.3f}")
            else:
                # No ATR to normalize R, but the realised price P&L still tells
                # us profit vs loss for the re-entry / flip gate.
                profitable = gross_price > 0
        self._last_closed_profit = profitable
        old_pos = self._pos
        self._last_closed_dir = old_pos
        self._last_closed_entry = self._entry
        self._pos = 0
        self._entry = 0.0
        self._run_ext = 0.0
        self._hold = 0
        self._pending = None
        self._entry_regime = "pessimistic"
        return old_pos

    def confirm_exit(self, exit_price: float = None) -> None:
        p = self._pending
        if p is None or p.get("type") != "exit":
            return
        # Prefer the ACTUAL market fill passed by the bot over the engine's
        # bar-close estimate, so daily-R bookkeeping reflects the real price.
        px = float(exit_price) if exit_price not in (None, 0) else float(p.get("price", 0.0) or self._last_m5_close or 0.0)
        old_pos = self._book_close(px)
        # Flip-and-reverse: a `signal_flip` close was triggered by a VALID pull
        # setup in the opposite direction. That same signal is now an entry, so
        # arm it immediately — the bot opens the opposite side as soon as this
        # close fills (next tick), rather than waiting for a new bar.
        # ONLY on a profitable close: never flip a losing trade. A losing flip
        # just goes flat and waits for the next signal.
        if (self.reverse_on_flip and p.get("reason") == "signal_flip"
                and self._last_closed_profit
                and old_pos != 0 and self.can_trade):
            new_dir = 1 if old_pos < 0 else -1
            if self._liquidity_blocks(new_dir):
                self._log(self._liquidity_skip_msg(new_dir, "reversal"))
            else:
                self._pending = {
                    "type": "enter",
                    "direction": "BUY" if new_dir > 0 else "SELL",
                    "entry": px,
                    "reason": "reversal",
                }

    def force_flat(self, exit_price: float = None) -> int:
        """Flatten WITHOUT requiring a pending exit action.

        The broker disaster stop closes a trade on its own, so the engine never
        sees an exit action. Without this it would keep a phantom position and
        never evaluate another entry (it only enters when ``_pos == 0``).
        Returns the side that was closed (0 when already flat).
        """
        if self._pos == 0:
            self._pending = None
            return 0
        px = float(exit_price) if exit_price not in (None, 0) else float(self._last_m5_close or 0.0)
        return self._book_close(px)

    def reevaluate_signal(self, closed_dir: int, price: float = 0.0) -> int:
        """Immediate post-disaster signal re-check — no bar wait.

        A disaster-stop fill means the market made a sudden move the running
        signal did not anticipate. Re-read the signal NOW: if the H1 direction
        has flipped against the closed position, or price has just reversed
        >= disaster_reeval_atr x ATR from the last completed close against it,
        the signal has changed. Returns +1/-1 for the new direction, else 0.
        """
        if closed_dir == 0:
            return 0
        if self._h1dir != 0 and self._h1dir != closed_dir:
            return int(self._h1dir)
        if price > 0 and self._atr > 0 and self._last_m5_close:
            adverse = (price - self._last_m5_close) * closed_dir
            if adverse <= -self.disaster_reeval_atr * self._atr:
                return -closed_dir
        return 0

    def force_entry(self, direction: str, price: float = 0.0,
                    reason: str = "disaster_reeval") -> bool:
        """Arm an immediate entry without waiting for a new completed bar.

        The next bot tick consumes the pending enter through the normal
        entry path (risk/market/duplicate guards still apply).
        """
        if self._pos != 0:
            return False
        if not self.can_trade:
            return False
        self._pending = {
            "type": "enter",
            "direction": direction,
            "entry": float(price) if price > 0 else float(self._last_m5_close or 0.0),
            "reason": reason,
        }
        return True

    def pending_action(self):
        return dict(self._pending) if self._pending else None

    @property
    def can_trade(self) -> bool:
        return True

    @property
    def in_position(self) -> bool:
        return self._pos != 0

    @property
    def atr(self) -> float:
        return float(self._atr)

    @property
    def h1dir(self) -> int:
        return int(self._h1dir)

    @property
    def daily_r(self) -> float:
        return float(self._daily_r)

    def state_dict(self) -> dict:
        return {
            "h1dir": self._h1dir,
            "h1body": self._h1body,
            "atr": self._atr,
            "pos": self._pos,
            "entry": self._entry,
            "hold": self._hold,
            "run_ext": self._run_ext,
            "daily_r": self._daily_r,
            "can_trade": self.can_trade,
            "pending": self._pending,
            "last_m5_ts": str(self._last_m5_ts) if self._last_m5_ts is not None else None,
        }
