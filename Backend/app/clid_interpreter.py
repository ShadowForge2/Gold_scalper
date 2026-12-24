from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


MIN_BASELINE_BARS = 8
BASELINE_WINDOW = 20
SHORT_WINDOW = 3
MEDIUM_WINDOW = 8
LONG_WINDOW = 30
SWING_K = 2
MAX_HISTORY_BARS = 12000
STALE_AFTER_MIN = 15


@dataclass
class CandleMetrics:
    ts: Any
    open: float
    high: float
    low: float
    close: float
    direction: int
    body: float
    range: float
    upper_wick: float
    lower_wick: float
    body_ratio: float
    upper_wick_ratio: float
    lower_wick_ratio: float
    close_location: float
    true_range: float
    gap: float
    overlap_ratio: float
    net_progress: float
    baseline: float
    range_norm: float
    body_norm: float
    upper_wick_norm: float
    lower_wick_norm: float


@dataclass
class CandleReading:
    symbol: str
    as_of: str
    timeframe: str
    bar_count: int
    last_bar: str
    data_quality: Dict[str, Any]
    state: str
    sequence: str
    observations: List[str]
    translation: str
    context: Dict[str, Any]
    factors: Dict[str, Dict[str, float]]
    revision: str
    previous_primary: Optional[str]
    ambiguity: str
    primary_hypothesis: Dict[str, Any]
    alternative_hypotheses: List[Dict[str, Any]]
    supporting_evidence: List[str]
    contradicting_evidence: List[str]
    next_distinguishing_evidence: List[str]
    invalidation: List[str]
    confidence: str
    decision_implication: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "symbol": self.symbol,
            "as_of": self.as_of,
            "timeframe": self.timeframe,
            "bar_count": self.bar_count,
            "last_bar": self.last_bar,
            "data_quality": self.data_quality,
            "state": self.state,
            "sequence": self.sequence,
            "observations": self.observations,
            "translation": self.translation,
            "context": self.context,
            "factors": self.factors,
            "revision": self.revision,
            "previous_primary": self.previous_primary,
            "ambiguity": self.ambiguity,
            "primary_hypothesis": self.primary_hypothesis,
            "alternative_hypotheses": self.alternative_hypotheses,
            "supporting_evidence": self.supporting_evidence,
            "contradicting_evidence": self.contradicting_evidence,
            "next_distinguishing_evidence": self.next_distinguishing_evidence,
            "invalidation": self.invalidation,
            "confidence": self.confidence,
            "decision_implication": self.decision_implication,
        }

    def to_log_line(self) -> str:
        dec = self.decision_implication.get("state", "NO_ACTION")
        return (
            f"[CLID {self.symbol}] {self.last_bar} "
            f"STATE={self.state} SEQ={self.sequence} REV={self.revision} "
            f"AMB={self.ambiguity} CONF={self.confidence} DECISION={dec} (read-only) | "
            f"{self.translation}"
        )


def _floor_ts(ts: datetime, minutes: int) -> datetime:
    return ts.replace(second=0, microsecond=0) - timedelta(
        minutes=ts.minute % minutes
    )


def _normalize_frame(data: Any) -> Tuple[pd.DataFrame, int, int]:
    if data is None or len(data) == 0:
        return pd.DataFrame(), 0, 0
    df = data.copy() if isinstance(data, pd.DataFrame) else pd.DataFrame(list(data))
    if df.empty:
        return pd.DataFrame(), 0, 0

    if "time" in df.columns:
        idx = pd.to_datetime(df["time"], errors="coerce", utc=True)
        df = df.set_axis(idx.dt.tz_localize(None), axis=0)
    elif isinstance(df.index, pd.DatetimeIndex):
        if df.index.tz is not None:
            df.index = df.index.tz_localize(None)
    else:
        return pd.DataFrame(), 0, len(df)

    needed = ["open", "high", "low", "close"]
    if any(c not in df.columns for c in needed):
        return pd.DataFrame(), 0, len(df)

    out = pd.DataFrame({c: pd.to_numeric(df[c], errors="coerce") for c in needed})
    out = out[~out.index.isna()]
    valid = (
        np.isfinite(out[needed].to_numpy()).all(axis=1)
        & (out["open"] > 0)
        & (out["high"] > 0)
        & (out["low"] > 0)
        & (out["close"] > 0)
        & (out["high"] >= out["low"])
        & (out["high"] >= out[["open", "close"]].max(axis=1))
        & (out["low"] <= out[["open", "close"]].min(axis=1))
    )
    invalid = int((~valid).sum())
    out = out[valid].sort_index()
    out = out[~out.index.duplicated(keep="last")]
    return out, invalid, len(df) - int(valid.sum())


def _resample_ohlc(df: pd.DataFrame, minutes: int) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    bucket = df.index.floor(f"{minutes}min")
    return df.groupby(bucket, sort=True).agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
    ).dropna()


def measure_candles(df: pd.DataFrame, baseline_window: int = BASELINE_WINDOW) -> List[CandleMetrics]:
    if df.empty:
        return []
    ranges = (df["high"] - df["low"]).to_numpy(dtype=float)
    baseline = pd.Series(ranges).shift(1).rolling(
        baseline_window, min_periods=MIN_BASELINE_BARS
    ).median().bfill().to_numpy(dtype=float)
    baseline = np.where(np.isfinite(baseline) & (baseline > 0), baseline, np.nan)

    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)
    opens = df["open"].to_numpy(dtype=float)
    closes = df["close"].to_numpy(dtype=float)

    out: List[CandleMetrics] = []
    for i in range(len(df)):
        o, h, l, c = opens[i], highs[i], lows[i], closes[i]
        rng = h - l
        if rng <= 0 or not np.isfinite(baseline[i]):
            continue
        body = abs(c - o)
        upper = h - max(o, c)
        lower = min(o, c) - l
        prev_close = closes[i - 1] if i > 0 else o
        prev_high = highs[i - 1] if i > 0 else h
        prev_low = lows[i - 1] if i > 0 else l
        prev_range = ranges[i - 1] if i > 0 and ranges[i - 1] > 0 else rng
        overlap = max(0.0, min(h, prev_high) - max(l, prev_low))
        base = baseline[i]
        out.append(CandleMetrics(
            ts=df.index[i],
            open=o,
            high=h,
            low=l,
            close=c,
            direction=1 if c > o else (-1 if c < o else 0),
            body=body,
            range=rng,
            upper_wick=upper,
            lower_wick=lower,
            body_ratio=body / rng,
            upper_wick_ratio=upper / rng,
            lower_wick_ratio=lower / rng,
            close_location=(c - l) / rng,
            true_range=max(rng, abs(h - prev_close), abs(l - prev_close)),
            gap=o - prev_close,
            overlap_ratio=overlap / min(rng, prev_range),
            net_progress=c - prev_close,
            baseline=base,
            range_norm=rng / base,
            body_norm=body / base,
            upper_wick_norm=upper / base,
            lower_wick_norm=lower / base,
        ))
    return out


def _anatomy_tags(
    m: CandleMetrics,
    prev: Optional[CandleMetrics],
    recent_high: float,
    recent_low: float,
) -> List[str]:
    tags: List[str] = []
    if m.body_ratio >= 0.70:
        tags.append("A001_FULL_BODY")
    if m.body_ratio <= 0.30:
        tags.append("A002_SMALL_BODY")
    if m.body_ratio <= 0.10:
        tags.append("A003_DOJI_LIKE")
    if m.body_ratio >= 0.90 and (m.upper_wick_ratio + m.lower_wick_ratio) <= 0.10:
        tags.append("A004_MARUBOZU_LIKE")
    if m.upper_wick_ratio >= 0.50:
        tags.append("A005_LONG_UPPER_WICK")
    if m.lower_wick_ratio >= 0.50:
        tags.append("A006_LONG_LOWER_WICK")
    if m.close_location >= 0.80:
        tags.append("A007_CLOSE_NEAR_HIGH")
    if m.close_location <= 0.20:
        tags.append("A008_CLOSE_NEAR_LOW")
    if 0.40 <= m.close_location <= 0.60:
        tags.append("A009_MID_RANGE_CLOSE")
    if m.range_norm >= 1.50:
        tags.append("A010_WIDE_RANGE")
    if m.range_norm <= 0.60:
        tags.append("A011_NARROW_RANGE")
    if m.upper_wick_ratio >= 0.45 and m.close_location <= 0.55:
        tags.append("A029_UPPER_WICK_REJECTION")
    if m.lower_wick_ratio >= 0.45 and m.close_location >= 0.45:
        tags.append("A030_LOWER_WICK_REJECTION")
    if prev is not None:
        if m.range > prev.range * 1.25:
            tags.append("A012_RANGE_EXPANSION")
        if m.range < prev.range * 0.80:
            tags.append("A013_RANGE_CONTRACTION")
        if m.body > prev.body * 1.25:
            tags.append("A014_BODY_EXPANSION")
        if m.body < prev.body * 0.80:
            tags.append("A015_BODY_CONTRACTION")
        if (m.upper_wick + m.lower_wick) > (prev.upper_wick + prev.lower_wick) * 1.25:
            tags.append("A016_WICK_EXPANSION")
        if m.high < prev.high and m.low > prev.low:
            tags.append("A017_INSIDE_BAR")
        if m.high > prev.high and m.low < prev.low:
            tags.append("A018_OUTSIDE_BAR")
        if m.gap >= 0.20 * m.baseline:
            tags.append("A019_GAP_UP")
        if m.gap <= -0.20 * m.baseline:
            tags.append("A020_GAP_DOWN")
        if m.overlap_ratio <= 0.15:
            tags.append("A021_CLEAN_SEPARATION")
        if m.overlap_ratio >= 0.60:
            tags.append("A022_HIGH_OVERLAP")
        if m.close > prev.high:
            tags.append("A023_CLOSE_THROUGH_UP")
        if m.close < prev.low:
            tags.append("A024_CLOSE_THROUGH_DOWN")
        if m.high > prev.high and m.close <= prev.high:
            tags.append("A025_INTRABAR_BREACH_UP")
        if m.low < prev.low and m.close >= prev.low:
            tags.append("A026_INTRABAR_BREACH_DOWN")
        if m.high > recent_high and m.close < prev.close and m.upper_wick_ratio >= 0.35 and m.range_norm >= 1.20:
            tags.append("A027_FAILED_EXTENSION_UP")
        if m.low < recent_low and m.close > prev.close and m.lower_wick_ratio >= 0.35 and m.range_norm >= 1.20:
            tags.append("A028_FAILED_EXTENSION_DOWN")
    return tags


def _window_stats(metrics: List[CandleMetrics], n: int) -> Dict[str, float]:
    win = metrics[-n:] if metrics else []
    if not win:
        return {}
    base = sum(m.baseline for m in win) / len(win)
    progress = (win[-1].close - win[0].open) / base
    effort = sum(m.range for m in win) / base
    efficiency = abs(progress) / effort if effort > 0 else 0.0
    signed_bodies = sum(m.direction * m.body for m in win) / base
    upper_bias = sum(m.upper_wick_ratio for m in win) / len(win)
    lower_bias = sum(m.lower_wick_ratio for m in win) / len(win)
    body_ratio_mean = sum(m.body_ratio for m in win) / len(win)
    overlap_mean = sum(m.overlap_ratio for m in win) / len(win)
    close_loc_mean = sum(m.close_location for m in win) / len(win)
    direction_changes = sum(
        1 for a, b in zip(win, win[1:]) if a.direction and b.direction and a.direction != b.direction
    )
    return {
        "progress": progress,
        "effort": effort,
        "efficiency": efficiency,
        "signed_bodies": signed_bodies,
        "upper_bias": upper_bias,
        "lower_bias": lower_bias,
        "body_ratio_mean": body_ratio_mean,
        "overlap_mean": overlap_mean,
        "close_loc_mean": close_loc_mean,
        "direction_changes": float(direction_changes),
        "mean_close": win[-1].close,
        "mean_range": float(np.mean([m.range for m in win])),
        "mean_baseline": base,
        "clean_sep_count": sum(1 for m in win if m.overlap_ratio <= 0.15) / len(win),
        "high_overlap_count": sum(1 for m in win if m.overlap_ratio >= 0.60) / len(win),
    }


def _detect_swings(df: pd.DataFrame, k: int = SWING_K) -> Dict[str, List[float]]:
    if len(df) < 2 * k + 1:
        return {"highs": [], "lows": []}
    h = df["high"].to_numpy(dtype=float)
    l = df["low"].to_numpy(dtype=float)
    highs: List[float] = []
    lows: List[float] = []
    for i in range(k, len(df) - k):
        if h[i] == max(h[i - k:i + k + 1]):
            highs.append(float(h[i]))
        if l[i] == min(l[i - k:i + k + 1]):
            lows.append(float(l[i]))
    return {"highs": highs[-8:], "lows": lows[-8:]}


def _trend_label(df: pd.DataFrame) -> str:
    if len(df) < LONG_WINDOW // 2:
        return "UNKNOWN"
    swings = _detect_swings(df)
    hs, ls = swings["highs"], swings["lows"]
    if len(hs) >= 2 and len(ls) >= 2:
        if hs[-1] > hs[-2] and ls[-1] > ls[-2]:
            return "UP"
        if hs[-1] < hs[-2] and ls[-1] < ls[-2]:
            return "DOWN"
        return "TRANSITION"
    closes = df["close"].to_numpy(dtype=float)
    seg = closes[-min(12, len(closes)):]
    noise = max(float(np.std(np.diff(seg))), 1e-9) if len(seg) > 1 else 1e-9
    slope = (seg[-1] - seg[0]) / noise
    if abs(slope) < 1.0:
        return "RANGE"
    return "UP" if slope > 0 else "DOWN"


def _location_label(metrics: List[CandleMetrics], window: int = LONG_WINDOW) -> Tuple[str, float, float]:
    if not metrics:
        return "UNKNOWN", float("nan"), float("nan")
    win = metrics[-window:]
    hi = max(m.high for m in win)
    lo = min(m.low for m in win)
    if hi <= lo:
        return "UNKNOWN", hi, lo
    pos = (win[-1].close - lo) / (hi - lo)
    if pos >= 0.85:
        label = "NEAR_HIGH"
    elif pos <= 0.15:
        label = "NEAR_LOW"
    else:
        label = "MID_RANGE"
    return label, hi, lo


def _volatility_label(metrics: List[CandleMetrics]) -> str:
    if len(metrics) < 10:
        return "UNKNOWN"
    early = [m.range_norm for m in metrics[-10:-5]]
    late = [m.range_norm for m in metrics[-5:]]
    a, b = float(np.mean(early)), float(np.mean(late))
    if b > a * 1.20:
        return "EXPANDING"
    if b < a * 0.80:
        return "CONTRACTING"
    return "STABLE"


def _sequence_label(
    s3: Dict[str, float],
    s8: Dict[str, float],
    prev3: Dict[str, float],
    recent_tags: set,
    trend: str,
) -> str:
    if not s3 or not s8:
        return "UNKNOWN"
    prog3, prog8 = s3["progress"], s8["progress"]
    eff3, eff8 = s3["efficiency"], s8["efficiency"]
    upper = s3["upper_bias"]
    lower = s3["lower_bias"]

    if eff8 < 0.20 and s8["overlap_mean"] >= 0.55 and s8["body_ratio_mean"] <= 0.40:
        return "BALANCE"
    if "A027_FAILED_EXTENSION_UP" in recent_tags or "A028_FAILED_EXTENSION_DOWN" in recent_tags:
        return "FAILED_EXPANSION"
    if prog3 > 0.25 and upper >= 0.42 and s3["body_ratio_mean"] < prev3.get("body_ratio_mean", 1.0):
        return "EXHAUSTION"
    if prog3 < -0.25 and lower >= 0.42 and s3["body_ratio_mean"] < prev3.get("body_ratio_mean", 1.0):
        return "EXHAUSTION"
    if abs(prog3) >= 0.40 and eff3 >= 0.55 and "A021_CLEAN_SEPARATION" in recent_tags:
        return "PUSH"
    if abs(prog3) < 0.15 and s3["body_ratio_mean"] <= 0.35:
        return "PAUSE"
    if trend == "UP" and prog3 < -0.20:
        return "PULLBACK"
    if trend == "DOWN" and prog3 > 0.20:
        return "PULLBACK"
    if (trend == "UP" and "A024_CLOSE_THROUGH_DOWN" in recent_tags) or (
        trend == "DOWN" and "A023_CLOSE_THROUGH_UP" in recent_tags
    ):
        return "TRANSITION"
    if "A029_UPPER_WICK_REJECTION" in recent_tags and "A030_LOWER_WICK_REJECTION" in recent_tags:
        return "CONTESTED"
    if ("A023_CLOSE_THROUGH_UP" in recent_tags and prog3 <= 0) or (
        "A024_CLOSE_THROUGH_DOWN" in recent_tags and prog3 >= 0
    ):
        return "RECLAIM"
    if abs(prog8) >= 0.40 and prog3 * prog8 > 0:
        return "CONTINUATION"
    if s8["direction_changes"] >= 3 and s8["efficiency"] < 0.35:
        return "BALANCE"
    if s3["effort"] >= prev3.get("effort", 0.0) and abs(prog3) < abs(prev3.get("progress", 0.0)):
        return "EXHAUSTION"
    return "REJECTION_SEQUENCE" if (upper >= 0.32 or lower >= 0.32) else "UNKNOWN"


def _clip(x: float) -> float:
    return max(-1.0, min(1.0, x))


def _contextual_factors(
    s3: Dict[str, float],
    s8: Dict[str, float],
    prev3: Dict[str, float],
    recent_tags: set,
    ctx: Dict[str, Any],
    sequence: str,
    data_ok: bool,
) -> Dict[str, Dict[str, float]]:
    prog3, prog8 = s3["progress"], s8["progress"]
    sign = 1.0 if prog3 >= 0 else -1.0
    q = 1.0 if data_ok else 0.45

    disp = _clip(np.tanh((0.6 * prog3 + 0.4 * prog8) / 1.5))
    body_sig = (2.0 * s3["body_ratio_mean"] - 1.0) * sign
    close_sig = (2.0 * s3["close_loc_mean"] - 1.0) * sign
    separation_sig = s3["clean_sep_count"] - s3["high_overlap_count"]
    conviction = _clip((body_sig + close_sig + separation_sig) / 3.0)

    wick_sum = s3["upper_bias"] + s3["lower_bias"]
    rejection = _clip((s3["lower_bias"] - s3["upper_bias"]) / max(wick_sum, 1e-6))
    rejection_q = q * min(1.0, wick_sum / 0.5)

    effort_vs_result = (
        1.0 if (s3["effort"] >= prev3.get("effort", 0.0) and abs(prog3) < abs(prev3.get("progress", 0.0)))
        else 0.0
    )
    follow = _clip(np.tanh((s3["efficiency"] - 0.35) * 2.0) * sign - 0.9 * effort_vs_result * sign)
    follow_q = q * min(1.0, s3["effort"] / 1.0)

    loc = ctx["location"]
    struct = 0.0
    if loc == "NEAR_HIGH":
        struct = -0.45 if "A029_UPPER_WICK_REJECTION" in recent_tags else 0.35
    elif loc == "NEAR_LOW":
        struct = 0.45 if "A030_LOWER_WICK_REJECTION" in recent_tags else -0.35
    if "A023_CLOSE_THROUGH_UP" in recent_tags:
        struct = max(struct, 0.45 if ctx["mtf_alignment"] == "ALIGNED_UP" else 0.75)
    if "A024_CLOSE_THROUGH_DOWN" in recent_tags:
        struct = min(struct, -0.45 if ctx["mtf_alignment"] == "ALIGNED_DOWN" else -0.75)
    struct_q = q * (0.8 if loc != "UNKNOWN" else 0.4)

    mtf = ctx["mtf_alignment"]
    context = {
        "ALIGNED_UP": 0.9,
        "ALIGNED_DOWN": -0.9,
        "COUNTER_TREND": 0.0,
        "MIXED": 0.15 if ctx["trend_m5"] == "UP" else (-0.15 if ctx["trend_m5"] == "DOWN" else 0.0),
        "UNKNOWN": 0.0,
    }.get(mtf, 0.0)
    context_q = q if mtf != "UNKNOWN" else 0.0

    vol = ctx["volatility"]
    amplification = 1.15 if vol == "EXPANDING" else (0.75 if vol == "CONTRACTING" else 1.0)

    seq_bias = {
        "PUSH": sign,
        "CONTINUATION": sign,
        "EXHAUSTION": -sign * 0.8,
        "FAILED_EXPANSION": -sign * 0.8,
        "TRANSITION": -1.0 if ctx["trend_m5"] == "UP" else (1.0 if ctx["trend_m5"] == "DOWN" else 0.0),
        "PULLBACK": -1.0 if ctx["trend_m5"] == "UP" else (1.0 if ctx["trend_m5"] == "DOWN" else 0.0),
        "RECLAIM": 1.0 if prog3 > 0 else -1.0,
        "BALANCE": 0.0,
        "PAUSE": 0.0,
        "CONTESTED": 0.0,
        "UNKNOWN": 0.0,
        "REJECTION_SEQUENCE": -sign * 0.5,
    }.get(sequence, 0.0)
    seq_bias = _clip(seq_bias * amplification)

    conviction = _clip(conviction * amplification)
    follow = _clip(follow * amplification)
    return {
        "DISPLACEMENT": {"value": round(disp, 3), "quality": round(q, 2)},
        "CONVICTION": {"value": round(conviction, 3), "quality": round(q, 2)},
        "REJECTION_ASYMMETRY": {"value": round(rejection, 3), "quality": round(rejection_q, 2)},
        "FOLLOW_THROUGH": {"value": round(follow, 3), "quality": round(follow_q, 2)},
        "STRUCTURAL_LOCATION": {"value": round(_clip(struct), 3), "quality": round(struct_q, 2)},
        "CONTEXT_ALIGNMENT": {"value": round(context, 3), "quality": round(context_q, 2)},
        "SEQUENCE_PHASE": {"value": round(seq_bias, 3), "quality": round(q, 2)},
        "VOLATILITY_AMPLIFIER": {"value": round(amplification, 3), "quality": round(q, 2)},
    }


_HYPOTHESIS_LABELS = {
    "BULLISH_CONTROL_STRENGTHENING": "Buyers are taking control and retaining progress.",
    "BEARISH_CONTROL_STRENGTHENING": "Sellers are taking control and retaining progress.",
    "UPWARD_CONTROL_WEAKENING": "Upward effort is losing follow-through; buyer control is weakening.",
    "DOWNWARD_CONTROL_WEAKENING": "Downward effort is losing follow-through; seller control is weakening.",
    "TRANSITION_TO_BEARISH_CONTROL": "A shift from upward to opposing control is developing.",
    "TRANSITION_TO_BULLISH_CONTROL": "A shift from downward to opposing control is developing.",
    "BALANCED_TWO_SIDED": "Two-sided balance with no retained directional control.",
    "CONTESTED_REJECTION": "Both sides are rejecting extremes; direction is contested.",
    "INSUFFICIENT_EVIDENCE": "Not enough completed candle evidence for a reliable reading.",
}

_STATE_MAP = {
    "BULLISH_CONTROL_STRENGTHENING": "BULLISH_PRESSURE",
    "BEARISH_CONTROL_STRENGTHENING": "BEARISH_PRESSURE",
    "UPWARD_CONTROL_WEAKENING": "TRANSITION",
    "DOWNWARD_CONTROL_WEAKENING": "TRANSITION",
    "TRANSITION_TO_BEARISH_CONTROL": "TRANSITION",
    "TRANSITION_TO_BULLISH_CONTROL": "TRANSITION",
    "BALANCED_TWO_SIDED": "BALANCED",
    "CONTESTED_REJECTION": "CONTESTED",
    "INSUFFICIENT_EVIDENCE": "UNKNOWN",
}


def _evaluate_hypotheses(
    f: Dict[str, Dict[str, float]],
    ctx: Dict[str, Any],
    sequence: str,
) -> Tuple[List[Dict[str, Any]], Dict[str, List[str]]]:
    val = {k: v["value"] for k, v in f.items()}
    qual = {k: v["quality"] for k, v in f.items()}
    disp, conv, rej, follow = val["DISPLACEMENT"], val["CONVICTION"], val["REJECTION_ASYMMETRY"], val["FOLLOW_THROUGH"]
    struct, alignment, seq_bias = val["STRUCTURAL_LOCATION"], val["CONTEXT_ALIGNMENT"], val["SEQUENCE_PHASE"]

    def match(required: Dict[str, Tuple[float, float]]) -> Tuple[float, List[str], List[str]]:
        score, support, contra = 0.0, [], []
        for name, (target, weight) in required.items():
            q = qual.get(name, 0.5)
            contribution = val.get(name, 0.0) * target * weight * q
            if contribution > 0.05:
                support.append(name)
                score += contribution
            elif contribution < -0.05:
                contra.append(name)
                score += contribution
        return max(0.0, score), support, contra

    templates = {
        "BULLISH_CONTROL_STRENGTHENING": {
            "DISPLACEMENT": (1.0, 1.3),
            "CONVICTION": (1.0, 1.0),
            "FOLLOW_THROUGH": (1.0, 1.0),
            "STRUCTURAL_LOCATION": (1.0, 0.7),
            "CONTEXT_ALIGNMENT": (1.0, 0.7),
            "SEQUENCE_PHASE": (1.0, 0.6),
        },
        "BEARISH_CONTROL_STRENGTHENING": {
            "DISPLACEMENT": (-1.0, 1.3),
            "CONVICTION": (-1.0, 1.0),
            "FOLLOW_THROUGH": (-1.0, 1.0),
            "STRUCTURAL_LOCATION": (-1.0, 0.7),
            "CONTEXT_ALIGNMENT": (-1.0, 0.7),
            "SEQUENCE_PHASE": (-1.0, 0.6),
        },
        "UPWARD_CONTROL_WEAKENING": {
            "REJECTION_ASYMMETRY": (-1.0, 1.2),
            "FOLLOW_THROUGH": (-1.0, 0.5),
            "CONVICTION": (-1.0, 0.6),
            "SEQUENCE_PHASE": (-1.0, 0.8),
        },
        "DOWNWARD_CONTROL_WEAKENING": {
            "REJECTION_ASYMMETRY": (1.0, 1.2),
            "FOLLOW_THROUGH": (1.0, 0.5),
            "CONVICTION": (1.0, 0.6),
            "SEQUENCE_PHASE": (1.0, 0.8),
        },
        "TRANSITION_TO_BEARISH_CONTROL": {
            "STRUCTURAL_LOCATION": (-1.0, 0.9),
            "SEQUENCE_PHASE": (-1.0, 0.8),
            "DISPLACEMENT": (-1.0, 0.4),
            "REJECTION_ASYMMETRY": (-1.0, 0.6),
        },
        "TRANSITION_TO_BULLISH_CONTROL": {
            "STRUCTURAL_LOCATION": (1.0, 0.9),
            "SEQUENCE_PHASE": (1.0, 0.8),
            "DISPLACEMENT": (1.0, 0.4),
            "REJECTION_ASYMMETRY": (1.0, 0.6),
        },
        "BALANCED_TWO_SIDED": {
            "DISPLACEMENT": (0.0, 0.0),
            "CONVICTION": (-1.0, 0.5),
            "SEQUENCE_PHASE": (0.0, 0.0),
        },
        "CONTESTED_REJECTION": {
            "REJECTION_ASYMMETRY": (0.0, 0.0),
            "CONVICTION": (-1.0, 0.5),
            "SEQUENCE_PHASE": (0.0, 0.0),
        },
    }

    ranked: List[Dict[str, Any]] = []
    for name, spec in templates.items():
        if name in ("BALANCED_TWO_SIDED", "CONTESTED_REJECTION"):
            flat = 1.0 - min(1.0, abs(disp) + abs(conv))
            if name == "BALANCED_TWO_SIDED":
                score = flat * qual["DISPLACEMENT"] if sequence in ("BALANCE", "PAUSE", "UNKNOWN") and abs(disp) < 0.35 else 0.0
            else:
                score = flat * qual["REJECTION_ASYMMETRY"] if sequence == "CONTESTED" else 0.0
            support = ["DISPLACEMENT", "CONVICTION"] if score > 0 else []
            contra = []
        else:
            score, support, contra = match(spec)
            gates = {
                "BULLISH_CONTROL_STRENGTHENING": disp > 0.20 and (follow > 0.0 or conv > 0.15) and seq_bias > -0.5,
                "BEARISH_CONTROL_STRENGTHENING": disp < -0.20 and (follow < 0.0 or conv < -0.15) and seq_bias < 0.5,
                "UPWARD_CONTROL_WEAKENING": rej < -0.15 or (seq_bias < -0.2 and conv < 0.05),
                "DOWNWARD_CONTROL_WEAKENING": rej > 0.15 or (seq_bias > 0.2 and conv > -0.05),
                "TRANSITION_TO_BEARISH_CONTROL": (
                    (struct < -0.35 and (disp < 0.20 or rej < -0.10))
                    or (ctx["trend_m5"] == "UP" and seq_bias < -0.25 and rej < -0.10)
                ),
                "TRANSITION_TO_BULLISH_CONTROL": (
                    (struct > 0.35 and (disp > -0.20 or rej > 0.10))
                    or (ctx["trend_m5"] == "DOWN" and seq_bias > 0.25 and rej > 0.10)
                ),
            }
            if not gates.get(name, True):
                score = 0.0
        if score > 0.20:
            ranked.append({
                "id": name,
                "text": _HYPOTHESIS_LABELS[name],
                "score": round(score, 3),
                "support": support,
                "contradict": contra,
            })
    ranked.sort(key=lambda x: -x["score"])
    evidence_map = {r["id"]: {"support": r["support"], "contradict": r["contradict"]} for r in ranked}
    return ranked, evidence_map


def _decision_layer(
    primary: str,
    f: Dict[str, Dict[str, float]],
    ctx: Dict[str, Any],
    revision: str,
    ambiguity: str,
    confidence: str,
    invalidation: List[str],
) -> Dict[str, Any]:
    val = {k: v["value"] for k, v in f.items()}
    disagreement = sum(
        1 for a, b in (
            ("DISPLACEMENT", "REJECTION_ASYMMETRY"),
            ("DISPLACEMENT", "FOLLOW_THROUGH"),
            ("DISPLACEMENT", "CONTEXT_ALIGNMENT"),
        )
        if val[a] * val[b] < -0.15
    )
    if primary == "INSUFFICIENT_EVIDENCE" or confidence == "low":
        state = "NO_ACTION"
        note = "Interpretation is provisional or conflicting; no decision implication."
    elif primary in ("BALANCED_TWO_SIDED", "CONTESTED_REJECTION"):
        state = "NO_ACTION" if ambiguity == "high" else "MONITOR"
        note = "No retained directional control; observe for a distinguishing close."
    elif ambiguity == "high" or disagreement >= 2:
        state = "MONITOR"
        note = "Directional read is contested by orthogonal factors; wait for resolution."
    elif primary == "BULLISH_CONTROL_STRENGTHENING":
        state = "PREPARE_LONG" if ctx["mtf_alignment"] == "ALIGNED_UP" else "MONITOR"
        note = "Candle language leans buyer-controlled; entry/exit rules still own execution."
    elif primary == "BEARISH_CONTROL_STRENGTHENING":
        state = "PREPARE_SHORT" if ctx["mtf_alignment"] == "ALIGNED_DOWN" else "MONITOR"
        note = "Candle language leans seller-controlled; entry/exit rules still own execution."
    elif primary in ("UPWARD_CONTROL_WEAKENING", "DOWNWARD_CONTROL_WEAKENING"):
        state = "MANAGE_EXISTING" if revision in ("STRENGTHENED", "CONTINUED") else "MONITOR"
        note = "Follow-through is fading; interpretive input only, engine exits still own closing."
    elif primary.startswith("TRANSITION_TO_"):
        state = "AVOID" if revision in ("REVERSED", "REVISED_TO_ALTERNATIVE") else "MONITOR"
        note = "Control shift developing; interpretive input only, no gate applied."
    else:
        state = "MONITOR"
        note = "Interpretation only, no order generated."
    return {
        "state": state,
        "note": note,
        "read_only": True,
        "separate_from_interpretation": True,
        "factor_disagreement": disagreement,
        "revision_context": revision,
        "invalidation_count": len(invalidation),
    }


class CandleLanguageInterpreter:
    def __init__(
        self,
        baseline_window: int = BASELINE_WINDOW,
        short_window: int = SHORT_WINDOW,
        medium_window: int = MEDIUM_WINDOW,
        long_window: int = LONG_WINDOW,
        swing_k: int = SWING_K,
    ):
        self.baseline_window = baseline_window
        self.short_window = short_window
        self.medium_window = medium_window
        self.long_window = long_window
        self.swing_k = swing_k
        self._frames: Dict[int, pd.DataFrame] = {}
        self._resampled_cache: Dict[Tuple[int, int], pd.DataFrame] = {}
        self._invalid_bars = 0
        self._dropped_bars = 0
        self._last_bar_ts: Optional[Any] = None
        self._prior: Dict[str, Dict[str, Any]] = {}
        self._hypothesis_history: List[Dict[str, Any]] = []

    def set_history(self, data: Any, timeframe_minutes: int = 1) -> None:
        df, invalid, dropped = _normalize_frame(data)
        self._invalid_bars += invalid
        self._dropped_bars += dropped
        if df.empty:
            return
        old = self._frames.get(timeframe_minutes)
        if old is not None and not old.empty:
            combined = pd.concat([old, df], axis=0)
            combined = combined[~combined.index.duplicated(keep="last")].sort_index()
        else:
            combined = df.sort_index()
        if len(combined) > MAX_HISTORY_BARS:
            combined = combined.iloc[-MAX_HISTORY_BARS:]
        self._frames[timeframe_minutes] = combined
        self._resampled_cache.clear()

    def _completed(self, minutes: int, as_of: datetime) -> pd.DataFrame:
        candidates = [
            k for k, v in self._frames.items()
            if v is not None and not v.empty and k <= minutes
        ]
        if not candidates:
            return pd.DataFrame()
        src_minutes = max(candidates)
        raw = self._frames[src_minutes]
        if minutes == src_minutes:
            return raw[raw.index < _floor_ts(as_of, src_minutes)]
        key = (minutes, src_minutes)
        resampled = self._resampled_cache.get(key)
        if resampled is None:
            resampled = _resample_ohlc(raw, minutes)
            self._resampled_cache[key] = resampled
        return resampled[resampled.index < _floor_ts(as_of, minutes)]

    @staticmethod
    def _context(m5: pd.DataFrame, h1: pd.DataFrame, m5_metrics: List[CandleMetrics]) -> Dict[str, Any]:
        trend5 = _trend_label(m5)
        trend1h = _trend_label(h1) if len(h1) >= 12 else "UNKNOWN"
        location, hi, lo = _location_label(m5_metrics, LONG_WINDOW)
        vol = _volatility_label(m5_metrics)
        if trend1h == "UNKNOWN" or trend5 == "UNKNOWN":
            mtf = "UNKNOWN"
        elif trend5 == trend1h and trend5 in ("UP", "DOWN"):
            mtf = "ALIGNED_UP" if trend5 == "UP" else "ALIGNED_DOWN"
        elif trend5 in ("UP", "DOWN") and trend1h in ("UP", "DOWN"):
            mtf = "COUNTER_TREND"
        else:
            mtf = "MIXED"
        return {
            "trend_m5": trend5,
            "trend_h1": trend1h,
            "location": location,
            "recent_high": None if not np.isfinite(hi) else round(float(hi), 5),
            "recent_low": None if not np.isfinite(lo) else round(float(lo), 5),
            "volatility": vol,
            "mtf_alignment": mtf,
        }

    @staticmethod
    def _next_evidence(primary: str, ctx: Dict[str, Any], s3: Dict[str, float]) -> List[str]:
        hi, lo = ctx.get("recent_high"), ctx.get("recent_low")
        step = round(0.35 * s3.get("mean_baseline", 0.0), 5)
        if primary == "BULLISH_CONTROL_STRENGTHENING":
            return [
                f"Follow-through close above {round(s3['mean_close'] + step, 5)} with reduced upper wick.",
                "Higher low on the next pullback without losing body expansion.",
            ]
        if primary == "BEARISH_CONTROL_STRENGTHENING":
            return [
                f"Follow-through close below {round(s3['mean_close'] - step, 5)} with reduced lower wick.",
                "Lower high on the next pullback without losing body expansion.",
            ]
        if primary in ("UPWARD_CONTROL_WEAKENING", "TRANSITION_TO_BEARISH_CONTROL"):
            return [
                f"A close below {round(s3['mean_close'] - step, 5)} confirming loss of buyer follow-through.",
                f"Failure to reclaim {hi} on a reduced-wick close." if hi is not None else "Reduced-wick rejection at the recent high.",
            ]
        if primary in ("DOWNWARD_CONTROL_WEAKENING", "TRANSITION_TO_BULLISH_CONTROL"):
            return [
                f"A close above {round(s3['mean_close'] + step, 5)} confirming loss of seller follow-through.",
                f"Failure to break {lo} on a reduced-wick close." if lo is not None else "Reduced-wick rejection at the recent low.",
            ]
        if primary == "BALANCED_TWO_SIDED":
            return [
                "A close beyond the recent range boundary with expanding body and reduced overlap.",
                "Sustained efficiency rise across 3+ completed bars.",
            ]
        if primary == "CONTESTED_REJECTION":
            return [
                "Reduction in opposing wicks with a clean close through the prior bar extreme.",
                "Expansive body in one direction with high close location.",
            ]
        return ["More completed candles with sufficient baseline range."]

    @staticmethod
    def _invalidation(primary: str, ctx: Dict[str, Any]) -> List[str]:
        hi, lo = ctx.get("recent_high"), ctx.get("recent_low")
        if primary == "BULLISH_CONTROL_STRENGTHENING":
            return [f"A close back inside the prior range below {lo}." if lo is not None else "Loss of higher-low structure."]
        if primary == "BEARISH_CONTROL_STRENGTHENING":
            return [f"A close back inside the prior range above {hi}." if hi is not None else "Loss of lower-high structure."]
        if primary in ("UPWARD_CONTROL_WEAKENING", "TRANSITION_TO_BEARISH_CONTROL"):
            return ["A strong clean-bodied close through the recent high with upper wick shrinking."]
        if primary in ("DOWNWARD_CONTROL_WEAKENING", "TRANSITION_TO_BULLISH_CONTROL"):
            return ["A strong clean-bodied close through the recent low with lower wick shrinking."]
        if primary == "BALANCED_TWO_SIDED":
            return ["Two consecutive expanding clean-separation closes in the same direction."]
        if primary == "CONTESTED_REJECTION":
            return ["A decisive body-dominant close with both wicks contracting."]
        return ["Insufficient data; reading is provisional."]

    def _revision(self, symbol: str, primary: str, confidence: str, alts: List[Dict[str, Any]]) -> Tuple[str, Optional[str]]:
        prev = self._prior.get(symbol)
        if prev is None:
            self._prior[symbol] = {"primary": primary, "confidence": confidence}
            return "INITIAL", None
        old = prev["primary"]
        rank = {"low": 0, "moderate": 1, "high": 2}
        if primary == old:
            if rank[confidence] > rank[prev["confidence"]]:
                rev = "STRENGTHENED"
            elif rank[confidence] < rank[prev["confidence"]]:
                rev = "WEAKENED"
            else:
                rev = "CONTINUED"
        else:
            alt_ids = [a["id"] for a in alts]
            if primary in alt_ids:
                rev = "REVISED_TO_ALTERNATIVE"
            elif (old == "BULLISH_CONTROL_STRENGTHENING" and primary == "BEARISH_CONTROL_STRENGTHENING") or (
                old == "BEARISH_CONTROL_STRENGTHENING" and primary == "BULLISH_CONTROL_STRENGTHENING"
            ):
                rev = "REVERSED"
            else:
                rev = "REVISED"
        self._prior[symbol] = {"primary": primary, "confidence": confidence}
        return rev, old

    def interpret(
        self,
        symbol: str,
        as_of: Optional[datetime] = None,
        base_minutes: int = 5,
        context_minutes: int = 60,
    ) -> Optional[CandleReading]:
        now = as_of or datetime.utcnow()
        if now.tzinfo is not None:
            now = now.replace(tzinfo=None)
        m5 = self._completed(base_minutes, now)
        h1 = self._completed(context_minutes, now)
        m5_metrics = measure_candles(m5, self.baseline_window)
        excluded = int((m5.index >= _floor_ts(now, base_minutes)).sum()) if not m5.empty else 0
        stale = bool(m5_metrics) and (now - m5_metrics[-1].ts).total_seconds() > STALE_AFTER_MIN * 60
        issues: List[str] = []
        if self._invalid_bars:
            issues.append(f"invalid_ohlc={self._invalid_bars}")
        if self._dropped_bars:
            issues.append(f"malformed_rows={self._dropped_bars}")
        if excluded:
            issues.append(f"provisional_excluded={excluded}")
        if stale:
            issues.append("stale_completed_data")
        if len(m5_metrics) < MIN_BASELINE_BARS + self.medium_window:
            issues.append("insufficient_completed_bars")
        if h1.empty:
            issues.append("no_context_timeframe")

        empty_factors = {
            k: {"value": 0.0, "quality": 0.0}
            for k in (
                "DISPLACEMENT", "CONVICTION", "REJECTION_ASYMMETRY",
                "FOLLOW_THROUGH", "STRUCTURAL_LOCATION", "CONTEXT_ALIGNMENT",
                "SEQUENCE_PHASE", "VOLATILITY_AMPLIFIER",
            )
        }
        if len(m5_metrics) < self.short_window:
            rev, prev_primary = self._revision(symbol, "INSUFFICIENT_EVIDENCE", "low", [])
            return CandleReading(
                symbol=symbol,
                as_of=now.strftime("%Y-%m-%d %H:%M:%S UTC"),
                timeframe=f"{base_minutes}min",
                bar_count=len(m5_metrics),
                last_bar="",
                data_quality={"status": "INSUFFICIENT", "issues": issues},
                state="UNKNOWN",
                sequence="UNKNOWN",
                observations=["Not enough completed candles to measure."],
                translation="Not enough completed candles yet.",
                context={},
                factors=empty_factors,
                revision=rev,
                previous_primary=prev_primary,
                ambiguity="high",
                primary_hypothesis={"id": "INSUFFICIENT_EVIDENCE", "text": _HYPOTHESIS_LABELS["INSUFFICIENT_EVIDENCE"]},
                alternative_hypotheses=[],
                supporting_evidence=[],
                contradicting_evidence=[],
                next_distinguishing_evidence=["Wait for more completed candles."],
                invalidation=["Insufficient data; reading is provisional."],
                confidence="low",
                decision_implication=_decision_layer(
                    "INSUFFICIENT_EVIDENCE", empty_factors, {}, rev, "high", "low", ["Insufficient data"]
                ),
            )

        recent_count = self.medium_window + 2
        start_idx = max(0, len(m5_metrics) - recent_count)
        recent = m5_metrics[start_idx:]
        tags_by_bar = []
        for j, m in enumerate(recent):
            i = start_idx + j
            look = m5_metrics[max(0, i - 10):i]
            prior_hi = max(x.high for x in look) if look else m.high
            prior_lo = min(x.low for x in look) if look else m.low
            prev = m5_metrics[i - 1] if i > 0 else None
            tags_by_bar.append(_anatomy_tags(m, prev, prior_hi, prior_lo))
        recent_tags = set(t for tags in tags_by_bar[-self.short_window:] for t in tags)

        s3 = _window_stats(m5_metrics, self.short_window)
        s8 = _window_stats(m5_metrics, self.medium_window)
        prev3 = _window_stats(m5_metrics[:-self.short_window], self.short_window) if len(m5_metrics) >= self.short_window * 2 else {}

        ctx = self._context(m5, h1, m5_metrics)
        sequence = _sequence_label(s3, s8, prev3, recent_tags, ctx["trend_m5"])
        data_ok = "insufficient_completed_bars" not in issues and "no_context_timeframe" not in issues
        factors = _contextual_factors(s3, s8, prev3, recent_tags, ctx, sequence, data_ok)
        ranked, evidence_map = _evaluate_hypotheses(factors, ctx, sequence)

        observations: List[str] = []
        last3 = m5_metrics[-self.short_window:]
        desc = " / ".join(
            f"{'BULL' if m.direction > 0 else 'BEAR' if m.direction < 0 else 'FLAT'}"
            f" body={m.body_ratio:.2f} closeLoc={m.close_location:.2f}"
            f" upWick={m.upper_wick_ratio:.2f} loWick={m.lower_wick_ratio:.2f}"
            f" range={m.range_norm:.2f}x"
            for m in last3
        )
        observations.append(f"Last {self.short_window} completed {base_minutes}min: {desc}.")
        observations.append(
            f"3-bar progress={s3['progress']:.2f} efficiency={s3['efficiency']:.2f} "
            f"overlap={s3['overlap_mean']:.2f}; 8-bar progress={s8['progress']:.2f} "
            f"efficiency={s8['efficiency']:.2f}."
        )
        observations.append(
            "Factors: " + ", ".join(f"{k}={v['value']:+.2f}" for k, v in factors.items() if k != "VOLATILITY_AMPLIFIER") + "."
        )
        if recent_tags:
            observations.append("Anatomy: " + ", ".join(sorted(recent_tags)[:10]) + ".")

        if not ranked:
            primary = {"id": "INSUFFICIENT_EVIDENCE", "text": _HYPOTHESIS_LABELS["INSUFFICIENT_EVIDENCE"], "score": 0.0}
            alts: List[Dict[str, Any]] = []
        else:
            primary = ranked[0]
            alts = ranked[1:3]

        val = {k: v["value"] for k, v in factors.items()}
        conflict = sum(
            1 for a, b in (
                ("DISPLACEMENT", "REJECTION_ASYMMETRY"),
                ("DISPLACEMENT", "FOLLOW_THROUGH"),
                ("DISPLACEMENT", "CONTEXT_ALIGNMENT"),
            )
            if val[a] * val[b] < -0.15
        )
        margin = primary.get("score", 0.0) - (alts[0]["score"] if alts else 0.0)
        if conflict >= 2 or abs(val["DISPLACEMENT"]) < 0.15:
            ambiguity = "high"
        elif conflict == 1 or margin < 0.15:
            ambiguity = "moderate"
        else:
            ambiguity = "low"

        quality_mean = float(np.mean([v["quality"] for v in factors.values()]))
        if primary["id"] == "INSUFFICIENT_EVIDENCE" or not data_ok:
            confidence = "low"
        elif quality_mean >= 0.80 and primary["score"] >= 1.20 and margin >= 0.35 and ambiguity == "low":
            confidence = "high"
        elif quality_mean >= 0.60 and primary["score"] >= 0.65 and ambiguity != "high":
            confidence = "moderate"
        else:
            confidence = "low"

        rev, prev_primary = self._revision(symbol, primary["id"], confidence, alts)
        if rev in ("REVISED", "REVERSED", "REVISED_TO_ALTERNATIVE") and confidence == "high":
            confidence = "moderate"

        wick_note = (
            f"upper-wick pressure {s3['upper_bias']:.2f}"
            if s3["upper_bias"] > s3["lower_bias"] + 0.08
            else f"lower-wick pressure {s3['lower_bias']:.2f}"
            if s3["lower_bias"] > s3["upper_bias"] + 0.08
            else "balanced wicks"
        )
        translation = (
            f"{sequence} on {base_minutes}min: {'upward' if s3['progress'] > 0.10 else 'downward' if s3['progress'] < -0.10 else 'two-sided'} "
            f"progress {s3['progress']:+.2f}, {wick_note}, body ratio {s3['body_ratio_mean']:.2f}; "
            f"M5 {ctx['trend_m5']}, H1 {ctx['trend_h1']}, MTF {ctx['mtf_alignment']}, "
            f"location {ctx['location']}, volatility {ctx['volatility']}, revision {rev}."
        )

        primary_ev = evidence_map.get(primary["id"], {"support": [], "contradict": []})
        supporting = primary_ev["support"]
        contradicting = primary_ev["contradict"]
        if ctx["mtf_alignment"] == "COUNTER_TREND" and "CONTEXT_ALIGNMENT" not in contradicting:
            contradicting.append("CONTEXT_ALIGNMENT")

        invalidation = self._invalidation(primary["id"], ctx)
        decision = _decision_layer(primary["id"], factors, ctx, rev, ambiguity, confidence, invalidation)

        last_bar = m5_metrics[-1].ts.strftime("%Y-%m-%d %H:%M") if hasattr(m5_metrics[-1].ts, "strftime") else str(m5_metrics[-1].ts)
        self._last_bar_ts = last_bar
        if not self._hypothesis_history or self._hypothesis_history[-1]["bar"] != last_bar:
            self._hypothesis_history.append({"bar": last_bar, "primary": primary["id"], "confidence": confidence, "revision": rev})
            if len(self._hypothesis_history) > 100:
                self._hypothesis_history[:50] = []

        return CandleReading(
            symbol=symbol,
            as_of=now.strftime("%Y-%m-%d %H:%M:%S UTC"),
            timeframe=f"{base_minutes}min",
            bar_count=len(m5_metrics),
            last_bar=last_bar,
            data_quality={"status": "OK" if not issues else "DEGRADED", "issues": issues},
            state=_STATE_MAP.get(primary["id"], "UNKNOWN"),
            sequence=sequence,
            observations=observations,
            translation=translation,
            context=ctx,
            factors=factors,
            revision=rev,
            previous_primary=prev_primary,
            ambiguity=ambiguity,
            primary_hypothesis=primary,
            alternative_hypotheses=alts,
            supporting_evidence=supporting,
            contradicting_evidence=contradicting,
            next_distinguishing_evidence=self._next_evidence(primary["id"], ctx, s3),
            invalidation=invalidation,
            confidence=confidence,
            decision_implication=decision,
        )
