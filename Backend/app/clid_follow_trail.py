import math
import time
from datetime import datetime

import pandas as pd

_CONF_ORDER = {"low": 0, "moderate": 1, "high": 2}


class ClidFollowTrail:
    def __init__(self, symbol, logger, sl_r=0.8, trail_r=0.3,
                 max_hold_bars=0, cadence_min=30, cadence_offset_min=5,
                 session=(13, 21), min_conf="moderate", round_trip_price=2.0,
                 atr_period=14, direction_mode="clid_ft", mom_bars=6,
                 mom_th=0.25):
        self.symbol = symbol
        self.logger = logger
        self.sl_r = float(sl_r)
        self.trail_r = float(trail_r)
        self.max_hold_bars = int(max_hold_bars)
        self.cadence_min = int(cadence_min)
        self.cadence_offset_min = int(cadence_offset_min)
        self.session_lo, self.session_hi = session
        self.min_conf = str(min_conf).lower()
        self.round_trip_price = float(round_trip_price)
        self.atr_period = int(atr_period)
        self.direction_mode = str(direction_mode).lower()
        self.mom_bars = int(mom_bars)
        self.mom_th = float(mom_th)
        self.atr = 0.0
        self.daily_r = 0.0
        self.in_position = False
        self._direction = 0
        self._entry = 0.0
        self._atr_at_entry = 0.0
        self._stop_px = 0.0
        self._fav = 0.0
        self._hold = 0
        self._entry_bar = None
        self._last_bar = None
        self._last_entry_slot = None
        self._pending = None
        self._pending_clid = None
        self._m5 = pd.DataFrame()

    def set_history(self, data):
        if data is None or len(data) == 0:
            return
        df = data.copy()
        if isinstance(df.index, pd.DatetimeIndex):
            df = df.sort_index()
        elif "time" in df.columns:
            df["time"] = pd.to_datetime(df["time"])
            df = df.sort_values("time").set_index("time")
        else:
            return
        cols = [c for c in ("open", "high", "low", "close") if c in df.columns]
        if len(cols) < 4:
            return
        m5 = df[cols].resample("5min").agg(
            {"open": "first", "high": "max", "low": "min", "close": "last"}
        ).dropna()
        m5["atr"] = (m5["high"] - m5["low"]).rolling(
            self.atr_period, min_periods=self.atr_period
        ).mean().shift(1)
        self._m5 = m5
        if len(m5):
            v = float(m5["atr"].iloc[-1])
            self.atr = v if math.isfinite(v) and v > 0 else 0.0

    def warm_up(self, now=None):
        return self.atr > 0 and len(self._m5) > self.atr_period + 2

    def cancel_entry(self):
        self._pending = None
        self._pending_clid = None

    def pending_action(self):
        return self._pending

    def observe_live_price(self, px):
        return None

    def trail_stop_level(self):
        if not self.in_position or self._fav <= self.trail_r:
            return 0.0
        return self._stop_px

    def disaster_stop_level(self, price, mult):
        if self._atr_at_entry <= 0:
            return 0.0
        return float(price) - self._direction * mult * self._atr_at_entry

    def confirm_entry(self, price):
        if self._pending_clid is None:
            return
        self._entry = float(price)
        self._atr_at_entry = float(self._pending_clid["atr"])
        self._direction = 1 if self._pending_clid["direction"] == "BUY" else -1
        self._entry_bar = self._pending_clid["bar"]
        self._stop_px = self._entry - self._direction * self.sl_r * self._atr_at_entry
        self._fav = 0.0
        self._hold = 0
        self.in_position = True
        self._pending = None
        self._pending_clid = None

    def adopt_position(self, direction, entry_price, atr=None, age_bars=0):
        self._direction = 1 if str(direction).upper() == "BUY" else -1
        self._entry = float(entry_price)
        atr_val = float(atr or self.atr or 0.0)
        self._atr_at_entry = atr_val if atr_val > 0 else self._entry * 0.001
        self._entry_bar = (
            pd.Timestamp(datetime.utcnow()).floor("5min")
            - pd.Timedelta(minutes=5 * (int(age_bars) + 1))
        ).strftime("%Y-%m-%d %H:%M")
        self._stop_px = self._entry - self._direction * self.sl_r * self._atr_at_entry
        self._fav = 0.0
        self._hold = int(age_bars)
        self.in_position = True
        self._pending = None
        self._pending_clid = None

    def confirm_exit(self, exit_price=None):
        if self.in_position and exit_price:
            r = (float(exit_price) - self._entry) * self._direction / max(self._atr_at_entry, 1e-9)
            self.daily_r += r
        self.in_position = False
        self._direction = 0
        self._entry_bar = None
        self._pending = None
        self._pending_clid = None
        self._stop_px = 0.0
        self._fav = 0.0
        self._hold = 0

    def _arm_exit(self, reason, level):
        self._pending = {"type": "exit", "reason": reason, "level": float(level)}

    def _entry_action(self, ts, bar, clid_reading, p=None):
        slot = ts.strftime("%Y-%m-%d %H:%M")
        if slot == self._last_entry_slot:
            return self._pending_clid
        self._last_entry_slot = slot
        if not (self.session_lo <= ts.hour < self.session_hi):
            return None
        if (ts.minute % self.cadence_min) != (self.cadence_offset_min % self.cadence_min):
            return None
        atr = float(bar.get("atr", 0.0))
        if not math.isfinite(atr) or atr <= 0:
            return None
        if self.direction_mode == "mom6":
            if p is None or p < self.mom_bars:
                return None
            m = (float(self._m5["close"].iloc[p]) - float(self._m5["close"].iloc[p - self.mom_bars])) / atr
            if not math.isfinite(m) or abs(m) < self.mom_th:
                return None
            return {
                "direction": "BUY" if m > 0 else "SELL",
                "atr": atr,
                "conf": "",
                "ft": 0.0,
                "bar": slot,
            }
        if not clid_reading or str(clid_reading.get("last_bar", "")) != slot:
            return None
        conf = str(clid_reading.get("confidence", "")).lower()
        if _CONF_ORDER.get(conf, 0) < _CONF_ORDER.get(self.min_conf, 1):
            return None
        ft = float((clid_reading.get("factors", {}).get("FOLLOW_THROUGH") or {}).get("value", 0.0))
        if not math.isfinite(ft) or ft == 0.0:
            return None
        di = 1 if ft > 0 else -1
        return {
            "direction": "BUY" if di > 0 else "SELL",
            "atr": atr,
            "conf": conf,
            "ft": ft,
            "bar": slot,
        }

    def _exit_eval(self, now_ts):
        if self._m5.empty or self._entry_bar is None or self._atr_at_entry <= 0:
            return
        cutoff = pd.Timestamp(datetime.utcfromtimestamp(now_ts)).floor("5min") - pd.Timedelta(minutes=5)
        idx = self._m5.index
        lo = int(idx.searchsorted(pd.Timestamp(self._entry_bar), side="right"))
        hi = int(idx.searchsorted(cutoff, side="right"))
        if self.max_hold_bars > 0:
            hi = min(hi, lo + self.max_hold_bars)
        if hi <= lo:
            return
        vals = self._m5.iloc[lo:hi][["high", "low", "close"]].to_numpy(dtype=float)
        di = self._direction
        atr = self._atr_at_entry
        stop = self._entry - di * self.sl_r * atr
        fav = 0.0
        for k, (h, l, c) in enumerate(vals, start=1):
            adv = l if di > 0 else h
            fav_px = h if di > 0 else l
            if (adv <= stop if di > 0 else adv >= stop):
                self._stop_px = stop
                self._fav = fav
                self._hold = k
                self._arm_exit("clid_trail_stop", stop)
                return
            ef = max(fav, (fav_px - self._entry) * di / atr)
            new_stop = self._entry + di * (ef - self.trail_r) * atr if ef > self.trail_r else stop
            fav = ef
            stop = new_stop
            self._stop_px = stop
            self._fav = fav
            self._hold = k
            if self.max_hold_bars > 0 and k >= self.max_hold_bars:
                self._arm_exit("clid_max_hold", c)
                return

    def feed(self, recent, now_ts=None, clid_reading=None):
        if now_ts is None:
            now_ts = time.time()
        if not self.in_position:
            if self._m5.empty:
                return None
            cutoff = pd.Timestamp(datetime.utcfromtimestamp(now_ts)).floor("5min") - pd.Timedelta(minutes=5)
            idx = self._m5.index
            lo = 0 if self._last_bar is None else int(idx.searchsorted(pd.Timestamp(self._last_bar), side="right"))
            hi = int(idx.searchsorted(cutoff, side="right"))
            if hi <= lo:
                return self._pending_clid
            self._last_bar = idx[hi - 1]
            for j in range(lo, hi):
                cand = self._entry_action(idx[j], self._m5.iloc[j], clid_reading, p=j)
                if cand is not None:
                    self._pending_clid = cand
                    return {"type": "enter", "direction": cand["direction"]}
            return None
        self._exit_eval(now_ts)
        return self._pending
