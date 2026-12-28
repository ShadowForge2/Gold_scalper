import os
from dotenv import load_dotenv

load_dotenv()


def _env_str(key: str, default: str = "") -> str:
    return os.getenv(key, default)


def _env_int(key: str, default: int) -> int:
    try:
        return int(os.getenv(key, str(default)))
    except (ValueError, TypeError):
        return default


def _env_float(key: str, default: float) -> float:
    try:
        return float(os.getenv(key, str(default)))
    except (ValueError, TypeError):
        return default


def _env_bool(key: str, default: bool) -> bool:
    val = os.getenv(key)
    if val is None:
        return default
    return val.lower() in ("1", "true", "yes", "on")


# Broker
BROKER = _env_str("BROKER", "CAPITAL").upper()

# Capital.com Account
CAPITAL_API_KEY = _env_str("CAPITAL_API_KEY", "")
CAPITAL_IDENTIFIER = _env_str("CAPITAL_IDENTIFIER", "")
CAPITAL_PASSWORD = _env_str("CAPITAL_PASSWORD", "")
CAPITAL_DEMO = _env_bool("CAPITAL_DEMO", True)
CAPITAL_EPIC = _env_str("CAPITAL_EPIC", "GOLD")

# Trading symbol
SYMBOL = _env_str("SYMBOL", "XAUUSD")
MAGIC_NUMBER = _env_int("MAGIC_NUMBER", 123456)
COMMENT = _env_str("COMMENT", "Gold Scalper")

# Lot sizing
LOT_SIZE = _env_float("LOT_SIZE", 0.02)
MIN_LOT = _env_float("MIN_LOT", 0.02)
LOT_STEP = _env_float("LOT_STEP", 0.01)
LOT_MULTIPLIER = _env_int("LOT_MULTIPLIER", 2)
# Hard safety cap on the lot multiplier regardless of env/API value.
# Backtest (1:100 lev, $20 start): mult>2 blows the account up
# (x3 +8%, x4 -43%, x5 -70%).
MAX_LOT_MULTIPLIER = _env_float("MAX_LOT_MULTIPLIER", 2.0)

# Fixed fractional risk per trade (matches backtest: lot_value = balance * RISK_PCT)
# Owner set to 5% of account per opened trade.
RISK_PCT = _env_float("RISK_PCT", 0.05)

# Minimum balance to start trading
MIN_BALANCE = _env_float("MIN_BALANCE", 10.0)

# ATR used by the pull scalper (and as the SL/TP basis).
ATR_PERIOD = _env_int("ATR_PERIOD", 14)

# Trailing SL / TP (used for recovered-position fallback sizing).
SL_ATR_MULTIPLIER = _env_float("SL_ATR_MULTIPLIER", 1.0)
TP1_MULTIPLIER = _env_float("TP1_MULTIPLIER", 2.0)

# Event loss — percentage of balance (scales with equity)
MAX_EVENT_LOSS_PCT = _env_float("MAX_EVENT_LOSS_PCT", 5.0)  # 5% of balance

# Correlated symbols share ONE combined event-loss budget. US100 and US500
# move ~95% together, so two separate 5% budgets would let a single US-equity
# drawdown hit both symbols before tripping a stop. Grouping them means one
# budget of MAX_EVENT_LOSS_PCT covers both. Symbols not listed here get their
# own budget.
EVENT_LOSS_GROUP = {
    "XAUUSD": "XAUUSD",
    "US100": "US_EQUITY",
    "US500": "US_EQUITY",
    "US30": "US_EQUITY",
}

# Volatility regime — adaptive filters during high volatility
VOLATILITY_REGIME_ENABLED = _env_bool("VOLATILITY_REGIME_ENABLED", True)
VOLATILITY_ATR_MULT = _env_float("VOLATILITY_ATR_MULT", 1.5)  # current ATR > 1.5x avg = high vol
VOLATILITY_LOT_REDUCTION = _env_float("VOLATILITY_LOT_REDUCTION", 0.5)  # 50% lot during high vol

# Hard safety cap on lot size regardless of API/equity scaling.
MAX_LOT = _env_float("MAX_LOT", 9999.0)

# Multi-symbol: bot trades XAUUSD, US100, US500, and US30 automatically.
# All pairs trade from MIN_BALANCE ($10) — the $30 gate was for the old
# single-pair strategy; we now poll all pairs and trade the best one.
# JP225/DE40 are momentum-engine pairs (per-pair adapted params + regime gate).
SYMBOLS = [s.strip() for s in _env_str("SYMBOLS", "XAUUSD,US100,JP225,DE40,US500,US30").split(",")]

# Pairs that must NEVER be traded with the pull strategy (the sweep showed they
# fail under realistic fills). They are excluded from the scan universe, never
# get a pull engine armed, and any leftover open position is force-closed.
# Override via BLACKLIST_SYMBOLS (comma-separated) in the env.
BLACKLIST_SYMBOLS = {
    s.strip().upper()
    for s in _env_str("BLACKLIST_SYMBOLS", "DE40,JP225").split(",")
    if s.strip()
}

# Per-symbol minimum balance before that symbol becomes tradeable.
SYMBOL_MIN_BALANCE = {
    "XAUUSD": _env_float("MIN_BALANCE_XAUUSD", MIN_BALANCE),
    "US100": _env_float("MIN_BALANCE_US100", MIN_BALANCE),
    "JP225": _env_float("MIN_BALANCE_JP225", MIN_BALANCE),
    "DE40": _env_float("MIN_BALANCE_DE40", MIN_BALANCE),
    "US500": _env_float("MIN_BALANCE_US500", MIN_BALANCE),
    "US30": _env_float("MIN_BALANCE_US30", MIN_BALANCE),
}

# Per-symbol lot sizes
SYMBOL_LOT_SIZES = {
    "XAUUSD": _env_float("LOT_SIZE_XAUUSD", 0.02),
    "US100": _env_float("LOT_SIZE_US100", 0.02),
    "JP225": _env_float("LOT_SIZE_JP225", 0.02),
    "DE40": _env_float("LOT_SIZE_DE40", 0.02),
    "US500": _env_float("LOT_SIZE_US500", 0.02),
    "US30": _env_float("LOT_SIZE_US30", 0.02),
}

# Per-symbol contract size (underlying units per 1.0 lot).
# Capital.com CFDs are micro-style: position payloads show contractSize=1 for
# commodities AND indices. So XAUUSD 1.0 lot = 1 troy oz (NOT 100 oz), and
# indices 1.0 lot = $1 per index point.
SYMBOL_CONTRACT_SIZE = {
    "XAUUSD": _env_float("CONTRACT_SIZE_XAUUSD", 1),
    "US100": _env_float("CONTRACT_SIZE_US100", 1),
    "JP225": _env_float("CONTRACT_SIZE_JP225", 1),
    "DE40": _env_float("CONTRACT_SIZE_DE40", 1),
    "US500": _env_float("CONTRACT_SIZE_US500", 1),
    "US30": _env_float("CONTRACT_SIZE_US30", 1),
}

# Per-symbol Capital.com asset class (leverage grouping from /accounts/preferences).
SYMBOL_ASSET_CLASS = {
    "XAUUSD": _env_str("ASSET_CLASS_XAUUSD", "COMMODITIES"),
    "US100": _env_str("ASSET_CLASS_US100", "INDICES"),
    "JP225": _env_str("ASSET_CLASS_JP225", "INDICES"),
    "DE40": _env_str("ASSET_CLASS_DE40", "INDICES"),
    "US500": _env_str("ASSET_CLASS_US500", "INDICES"),
    "US30": _env_str("ASSET_CLASS_US30", "INDICES"),
}

# Fallback margin requirement (decimal fraction of notional) if the API omits it.
SYMBOL_MARGIN_FACTOR = {
    "XAUUSD": _env_float("MARGIN_FACTOR_XAUUSD", 0.01),
    "US100": _env_float("MARGIN_FACTOR_US100", 0.01),
    "JP225": _env_float("MARGIN_FACTOR_JP225", 0.01),
    "DE40": _env_float("MARGIN_FACTOR_DE40", 0.01),
    "US500": _env_float("MARGIN_FACTOR_US500", 0.01),
    "US30": _env_float("MARGIN_FACTOR_US30", 0.01),
}

# Per-symbol spread limits (pips)
SYMBOL_MAX_SPREAD = {
    "XAUUSD": _env_float("MAX_SPREAD_PIPS_XAUUSD", 80.0),
    "US100": _env_float("MAX_SPREAD_PIPS_US100", 50.0),
    "JP225": _env_float("MAX_SPREAD_PIPS_JP225", 50.0),
    "DE40": _env_float("MAX_SPREAD_PIPS_DE40", 50.0),
    "US500": _env_float("MAX_SPREAD_PIPS_US500", 50.0),
    "US30": _env_float("MAX_SPREAD_PIPS_US30", 50.0),
}

# Per-symbol max drift (absolute price units, not pips)
# XAUUSD: $0.50 (gold H1 range ~$7-10)
# US100: $5.00 (US100 H1 range ~50-100 points)
# US500: $1.50 (S&P prices ~3.5x lower than Nasdaq, so the same relative
# drift is a much smaller absolute number — $5 would be ~0.08% of US500)
# US30: $10.00 (Dow prices ~2x Nasdaq / ~7x S&P, so drift scales up)
SYMBOL_MAX_DRIFT = {
    "XAUUSD": _env_float("MAX_DRIFT_XAUUSD", 0.50),
    "US100": _env_float("MAX_DRIFT_US100", 5.00),
    "JP225": _env_float("MAX_DRIFT_JP225", 10.00),
    "DE40": _env_float("MAX_DRIFT_DE40", 5.00),
    "US500": _env_float("MAX_DRIFT_US500", 1.50),
    "US30": _env_float("MAX_DRIFT_US30", 10.00),
}

# Filters
MAX_SPREAD_PIPS = _env_float("MAX_SPREAD_PIPS", 35.0)

# Deviation / slippage
MAX_SLIPPAGE_PIPS = _env_int("MAX_SLIPPAGE_PIPS", 10)

# API
API_HOST = _env_str("API_HOST", "0.0.0.0")
API_PORT = _env_int("API_PORT", 8000)

# Timeframes used by the system (Capital.com API IDs: 16385=HOUR, 16408=4HOUR)
BIAS_TIMEFRAME = _env_int("BIAS_TIMEFRAME", 16385)
SIGNAL_TIMEFRAME = _env_int("SIGNAL_TIMEFRAME", 1)
STRUCTURE_TIMEFRAMES = [16385, 16408]

# Market hours (Capital.com XAUUSD: Sun 23:00 UTC - Fri 21:00 UTC)
MARKET_OPEN_SUNDAY_UTC = _env_int("MARKET_OPEN_SUNDAY_UTC", 23)
MARKET_CLOSE_FRIDAY_UTC = _env_int("MARKET_CLOSE_FRIDAY_UTC", 21)

# Daily close window (XAUUSD closes 20:59-22:00 UTC Mon-Thu)
MARKET_DAILY_CLOSE_START = _env_float("MARKET_DAILY_CLOSE_START", 20.9833)  # 20:59 UTC
MARKET_DAILY_CLOSE_END = _env_float("MARKET_DAILY_CLOSE_END", 22.0)  # 22:00 UTC

# US100 market hours (Mon-Fri 14:30-21:00 UTC)
US100_OPEN_HOUR_UTC = 14
US100_OPEN_MINUTE_UTC = 30
US100_CLOSE_HOUR_UTC = 21

# JP225 (Nikkei 225) market hours — Asia session (Mon-Fri 23:00-06:00 UTC).
# JP225 is an overnight (Asia) pair vs the US session pairs, keeping the bot
# busy across sessions.
JP225_OPEN_HOUR_UTC = 23
JP225_OPEN_MINUTE_UTC = 0
JP225_CLOSE_HOUR_UTC = 6

# DE40 (Germany 40) market hours — Europe session (Mon-Fri 07:00-21:00 UTC).
DE40_OPEN_HOUR_UTC = 7
DE40_OPEN_MINUTE_UTC = 0
DE40_CLOSE_HOUR_UTC = 21

# Friday close awareness: block NEW entries within this many minutes before the
# symbol's weekly (Friday) close so no fresh position gets stuck over the
# weekend. Existing positions are never force-closed — they stay open and are
# managed by the normal exit logic (trailing reversal line, TP, model-flip cut).
FRIDAY_CLOSE_BLOCK_MIN = _env_int("FRIDAY_CLOSE_BLOCK_MIN", 60)






# ── Pull-into-H1 scalper (prevh1 / pull / trail) — LIVE execution ────
# Trades the M5 pullback in the direction of the last COMPLETED H1 candle body.
# This is the BASE strategy and the only one active (the "bigalign" pattern
# gate stays OFF). Exit is PROFIT-DRIVEN with NO time kill: ride the trade until
# it gives back trail_r of the wave it has run, or until a sudden pump candle
# prints its tip. There is no max_hold timeout — hold and let the market come
# back in the signal's direction.
# NOTE 2026-10-12: the old backtest "edge" (PF 1.2-1.8) was a look-ahead
# artifact — _tune_recovered.build() reindexed H1 to M5 then shift(1), so
# h1dir/atr/h1body came from the CURRENT forming hour. Under the honest
# previous-completed-hour context (what the live engine/EA does) the old fixed
# horizons were break-even-to-losing. The owner re-enabled the base strategy
# regardless; treat it as a mechanical signal, not a proven profit edge.
PULL_ENGINE_ENABLED = {
    "XAUUSD": _env_bool("PULL_XAUUSD", True),
    "US100": _env_bool("PULL_US100", True),
    "JP225": _env_bool("PULL_JP225", False),
    "DE40": _env_bool("PULL_DE40", False),
    "US500": _env_bool("PULL_US500", True),
    "US30": _env_bool("PULL_US30", True),
}
PULL_M1_HISTORY_BARS = _env_int("PULL_M1_HISTORY_BARS", 8000)
PULL_REFRESH_SEC = _env_int("PULL_REFRESH_SEC", 15)
SHARED_BAR_SETTLE_SEC = _env_float("SHARED_BAR_SETTLE_SEC", 10.0)
PULL_MIN_H1_BARS = _env_int("PULL_MIN_H1_BARS", 30)  # completed H1 candles before trading
# PUMP_ATR — a single M5 candle whose favourable body exceeds this many H1-ATR
# is treated as a sudden pump; the trade exits at that candle's close to capture
# the tip instead of waiting to trail.
PULL_PUMP_ATR = _env_float("PULL_PUMP_ATR", 0.5)
# Entry regime: the 3-4 completed M5 candles BEFORE entry decide whether the
# trade is expected to travel. Wicky/doji/rejection candles = pessimistic, so
# the tiny-profit floor is the expectation exit. Strong bodies with small wicks
# = optimistic, so the floor waits until the move proves itself before it arms.
PULL_REGIME_LOOKBACK = _env_int("PULL_REGIME_LOOKBACK", 4)
PULL_REGIME_MIN_BODY = _env_float("PULL_REGIME_MIN_BODY", 0.55)
PULL_REGIME_MAX_WICK = _env_float("PULL_REGIME_MAX_WICK", 0.35)
PULL_REGIME_WEAK_WICK = _env_float("PULL_REGIME_WEAK_WICK", 0.50)
PULL_REGIME_STRONG_BARS = _env_int("PULL_REGIME_STRONG_BARS", 2)
# CLID live candle-language interpreter (read-only first milestone)
CLID_ENABLED = _env_bool("CLID_ENABLED", True)
CLID_LOG_ENABLED = _env_bool("CLID_LOG_ENABLED", True)
CLID_BASE_MINUTES = _env_int("CLID_BASE_MINUTES", 5)
CLID_CONTEXT_MINUTES = _env_int("CLID_CONTEXT_MINUTES", 60)
CLID_OVERSEER_ENABLED = _env_bool("CLID_OVERSEER_ENABLED", True)
CLID_OVERSEER_FAIL_OPEN = _env_bool("CLID_OVERSEER_FAIL_OPEN", False)
CLID_OVERSEER_DISP_MIN = _env_float("CLID_OVERSEER_DISP_MIN", 0.40)
CLID_OVERSEER_CONV_NEG_MAX = _env_float("CLID_OVERSEER_CONV_NEG_MAX", -0.25)
CLID_OVERSEER_REJ_ABSORB_MIN = _env_float("CLID_OVERSEER_REJ_ABSORB_MIN", -0.30)
CLID_OVERSEER_HOLD_CONV_MIN = _env_float("CLID_OVERSEER_HOLD_CONV_MIN", 0.05)
CLID_OVERSEER_HOLD_REJ_MAX = _env_float("CLID_OVERSEER_HOLD_REJ_MAX", 0.0)
CLID_OVERSEER_HOLD_DISP_MIN = _env_float("CLID_OVERSEER_HOLD_DISP_MIN", 0.40)
CLID_OVERSEER_HOLD_MAX_BARS = _env_int("CLID_OVERSEER_HOLD_MAX_BARS", 6)
CLID_OVERSEER_STRUCT_MIN = _env_float("CLID_OVERSEER_STRUCT_MIN", -0.45)
CLID_OVERSEER_CTX_MIN = _env_float("CLID_OVERSEER_CTX_MIN", -0.50)
CLID_OVERSEER_EARLY_CLOSE_ENABLED = _env_bool("CLID_OVERSEER_EARLY_CLOSE_ENABLED", False)
CLID_OVERSEER_EARLY_CONV_MAX = _env_float("CLID_OVERSEER_EARLY_CONV_MAX", -0.05)
CLID_OVERSEER_EARLY_REJ_MAX = _env_float("CLID_OVERSEER_EARLY_REJ_MAX", 0.0)
CLID_OVERSEER_EARLY_MIN_BARS = _env_int("CLID_OVERSEER_EARLY_MIN_BARS", 1)
CLID_OVERSEER_EARLY_ENTRY_ENABLED = _env_bool("CLID_OVERSEER_EARLY_ENTRY_ENABLED", False)
CLID_OVERSEER_EARLY_ENTRY_CONV_MIN = _env_float("CLID_OVERSEER_EARLY_ENTRY_CONV_MIN", 0.15)
CLID_OVERSEER_EARLY_ENTRY_DISP_MIN = _env_float("CLID_OVERSEER_EARLY_ENTRY_DISP_MIN", 0.45)
CLID_OVERSEER_EARLY_ENTRY_REJ_MAX = _env_float("CLID_OVERSEER_EARLY_ENTRY_REJ_MAX", -0.20)
CLID_OVERSEER_EARLY_ENTRY_COOLDOWN_BARS = _env_int("CLID_OVERSEER_EARLY_ENTRY_COOLDOWN_BARS", 6)
# Per-symbol overseer profile. CLID reads every pair the same way, but the veto
# characteristics that actually improve WR/PF differ by pair and must be validated
# before being trusted. "v5" = the 5-check OR veto (XAUUSD-validated). Factor
# vetoes use aligned factor < threshold. Unlisted symbols fall back to
# CLID_OVERSEER_DEFAULT_PROFILE (empty = observe-only / no entry veto).
CLID_OVERSEER_DEFAULT_PROFILE = _env_str("CLID_OVERSEER_DEFAULT_PROFILE", "")
# Strong-agree entry gate (Gate D): fire a trade ONLY when CLID's whole reading
# agrees with the signal direction — aligned hypothesis + aligned net factor > 0
# + aligned conviction > 0. Looked strong on small partial samples but FAILED on
# full OOS 2-month US30 (WR 0.750 PF 0.30 vs baseline 0.897/0.66) and flips sign
# between months -> DISABLED. Kept as an opt-in A/B toggle.
CLID_OVERSEER_STRONG_AGREE_ENABLED = _env_bool("CLID_OVERSEER_STRONG_AGREE_ENABLED", False)
CLID_OVERSEER_SYMBOL_RULES = {
    # XAUUSD: validated robust bundle across May+Jun 2026 (+8.26R).
    "XAUUSD": {"veto": ["v5"], "hold": True, "strong_agree": False},
    # US100: dynamic whole-reading veto passed Mar/Apr/May OOS.
    "US100": {"veto": ["dynamic"], "hold": False, "strong_agree": False},
    # US500: dynamic veto failed OOS (caught 0/5 losers) -> observe-only.
    "US500": {"veto": [], "hold": False, "strong_agree": False},
    # US30: dynamic veto improved PF 0.66->0.81 across full Apr+May OOS.
    "US30": {"veto": ["dynamic"], "hold": False, "strong_agree": False},
}
CLID_FOLLOW_TRAIL_ENABLED = {
    "US30": _env_bool("CLID_FOLLOW_TRAIL_US30", True),
    "US100": _env_bool("CLID_FOLLOW_TRAIL_US100", True),
    "US500": _env_bool("CLID_FOLLOW_TRAIL_US500", True),
}
CLID_FOLLOW_TRAIL_SIZE_BY_SL = _env_bool("CLID_FOLLOW_TRAIL_SIZE_BY_SL", True)
CLID_FOLLOW_TRAIL_PARAMS = {
    "US30": {
        "direction_mode": "clid_ft",
        "sl_r": _env_float("CLID_FOLLOW_TRAIL_SL_R_US30", 0.8),
        "trail_r": _env_float("CLID_FOLLOW_TRAIL_TRAIL_R_US30", 0.3),
        "max_hold_bars": _env_int("CLID_FOLLOW_TRAIL_MAX_HOLD_US30", 24),
        "cadence_min": _env_int("CLID_FOLLOW_TRAIL_CADENCE_US30", 30),
        "cadence_offset_min": _env_int("CLID_FOLLOW_TRAIL_OFFSET_US30", 5),
        "session": (
            _env_int("CLID_FOLLOW_TRAIL_SESSION_START_US30", 13),
            _env_int("CLID_FOLLOW_TRAIL_SESSION_END_US30", 21),
        ),
        "min_conf": _env_str("CLID_FOLLOW_TRAIL_MIN_CONF_US30", "moderate"),
        "round_trip": _env_float("CLID_FOLLOW_TRAIL_COST_US30", 2.0),
        "atr_period": _env_int("CLID_FOLLOW_TRAIL_ATR_PERIOD_US30", 14),
    },
    "US100": {
        "direction_mode": "mom6",
        "sl_r": _env_float("CLID_FOLLOW_TRAIL_SL_R_US100", 2.0),
        "trail_r": _env_float("CLID_FOLLOW_TRAIL_TRAIL_R_US100", 0.3),
        "max_hold_bars": _env_int("CLID_FOLLOW_TRAIL_MAX_HOLD_US100", 24),
        "cadence_min": _env_int("CLID_FOLLOW_TRAIL_CADENCE_US100", 30),
        "cadence_offset_min": _env_int("CLID_FOLLOW_TRAIL_OFFSET_US100", 5),
        "session": (
            _env_int("CLID_FOLLOW_TRAIL_SESSION_START_US100", 13),
            _env_int("CLID_FOLLOW_TRAIL_SESSION_END_US100", 21),
        ),
        "min_conf": _env_str("CLID_FOLLOW_TRAIL_MIN_CONF_US100", "moderate"),
        "round_trip": _env_float("CLID_FOLLOW_TRAIL_COST_US100", 2.0),
        "atr_period": _env_int("CLID_FOLLOW_TRAIL_ATR_PERIOD_US100", 14),
        "mom_bars": _env_int("CLID_FOLLOW_TRAIL_MOM_BARS_US100", 6),
        "mom_th": _env_float("CLID_FOLLOW_TRAIL_MOM_TH_US100", 0.25),
    },
    "US500": {
        "direction_mode": "mom6",
        "sl_r": _env_float("CLID_FOLLOW_TRAIL_SL_R_US500", 4.0),
        "trail_r": _env_float("CLID_FOLLOW_TRAIL_TRAIL_R_US500", 0.2),
        "max_hold_bars": _env_int("CLID_FOLLOW_TRAIL_MAX_HOLD_US500", 48),
        "cadence_min": _env_int("CLID_FOLLOW_TRAIL_CADENCE_US500", 30),
        "cadence_offset_min": _env_int("CLID_FOLLOW_TRAIL_OFFSET_US500", 5),
        "session": (
            _env_int("CLID_FOLLOW_TRAIL_SESSION_START_US500", 13),
            _env_int("CLID_FOLLOW_TRAIL_SESSION_END_US500", 21),
        ),
        "min_conf": _env_str("CLID_FOLLOW_TRAIL_MIN_CONF_US500", "moderate"),
        "round_trip": _env_float("CLID_FOLLOW_TRAIL_COST_US500", 0.8),
        "atr_period": _env_int("CLID_FOLLOW_TRAIL_ATR_PERIOD_US500", 14),
        "mom_bars": _env_int("CLID_FOLLOW_TRAIL_MOM_BARS_US500", 6),
        "mom_th": _env_float("CLID_FOLLOW_TRAIL_MOM_TH_US500", 0.25),
    },
}
# Continuation re-entry ("buy more"): after a PROFITABLE pull trade closes, if
# the H1 signal is STILL active in that direction and price has RETRACED BACK to
# (or beyond) the closed trade's entry (e.g. long closed after 100 -> 110, price
# falls back to 99/98/100), re-enter there to bank another move in the same
# signal. A LOSING close never continuation-re-enters — it waits for the next
# signal. Set false to require a fresh pull setup every time.
PULL_CONTINUATION_REENTRY = _env_bool("PULL_CONTINUATION_REENTRY", True)
# Flip-and-reverse: when a valid pull setup fires in the OPPOSITE direction and
# closes the current trade, that same signal immediately opens the opposite
# side after the close fills (one position at a time, never stacked) — but ONLY
# if the closed trade was PROFITABLE. A losing flip close just goes flat and
# waits for the next signal.
PULL_REVERSE_ON_FLIP = _env_bool("PULL_REVERSE_ON_FLIP", True)
# Liquidity intelligence (ENTRY LAYER ONLY — exits/risk untouched). A dynamic,
# continuous read of H1 liquidity: the PREVIOUS completed H1 high/low are the
# obvious buy-side/sell-side pools. A signal H1 candle that wicks through a pool
# and closes back inside is a failed sweep (trap) — the trapped side is skipped.
# A completed M5 bar that sweeps a pool and CLOSES back inside is a reclaim;
# when the reclaim aligns with H1 structure, the bot can enter at that reclaim
# close (smarter entry point) instead of waiting for the generic pull.
PULL_LIQUIDITY_FILTER_ENABLED = _env_bool("PULL_LIQUIDITY_FILTER_ENABLED", True)
PULL_LIQ_SWEEP_ATR = _env_float("PULL_LIQ_SWEEP_ATR", 0.10)
PULL_LIQ_RETAKE_ATR = _env_float("PULL_LIQ_RETAKE_ATR", 0.05)
PULL_LIQ_RECLAIM_ENTRY = _env_bool("PULL_LIQ_RECLAIM_ENTRY", True)
PULL_LIQ_RECLAIM_MAX_AGE = _env_int("PULL_LIQ_RECLAIM_MAX_AGE", 3)
# Broker-side trailing stop (fixes the live fill-gap bleed). When enabled for a
# symbol, the bot ratchets a real Capital.com stopLevel on each completed M5 bar
# via modify_position() so the broker closes AT the engine's intended trail price
# instead of a market DELETE that slips badly on fast moves (US30/US100 live
# trail exits were filled far past the intended price -> the entire -4.82 bleed).
# Falls back to a market close if the broker rejects the level; pump-atr tip
# exits are untouched.
# PER-SYMBOL broker-side profit-floor stop (stopLevel ratcheted via modify_position).
# Enabled by default for active pull pairs so a profitable trade is protected
# before it can revert to a loss; the bot also closes on a verified price touch
# when the broker ignores/rejects the stop. Set PULL_TRAIL_STOP_{SYM}=false to
# disable per symbol.
PULL_TRAIL_STOP_ENABLED = {
    "XAUUSD": _env_bool("PULL_TRAIL_STOP_XAUUSD", True),
    "US100": _env_bool("PULL_TRAIL_STOP_US100", True),
    "JP225": _env_bool("PULL_TRAIL_STOP_JP225", False),
    "DE40": _env_bool("PULL_TRAIL_STOP_DE40", False),
    "US500": _env_bool("PULL_TRAIL_STOP_US500", True),
    "US30": _env_bool("PULL_TRAIL_STOP_US30", True),
}
# Legacy global switch: only when EXPLICITLY set true (PULL_TRAIL_STOP_ENABLED=true)
# does it force the per-symbol value ON for every enabled pull pair (used by
# deployments that only know the old knob). Unset/absent leaves each symbol's
# own PULL_TRAIL_STOP_{SYM} value authoritative.
PULL_TRAIL_STOP_DEFAULT = _env_bool("PULL_TRAIL_STOP_ENABLED", False)
# ── Disaster stop (broker-side, deliberately out of the way) ─────────────
# A very wide broker hard stop that exists ONLY as a flash-crash / market-
# manipulation guard. It is not an exit rule and must never close a trade the
# bot is still managing. While the signal is active the bot re-anchors it to
# DISASTER_SL_MULT x ATR whenever price drifts within REARM_ATR x ATR of it,
# but ONLY on a normal (non-spike) completed M5 bar — so ordinary retracements
# never reach it, while a nanosecond adverse spike the bot cannot react to is
# still capped. Favorable spikes are still banked by pump_tip.
PULL_DISASTER_SL_ENABLED = {
    "XAUUSD": _env_bool("PULL_DISASTER_SL_XAUUSD", True),
    "US100": _env_bool("PULL_DISASTER_SL_US100", True),
    "JP225": _env_bool("PULL_DISASTER_SL_JP225", True),
    "DE40": _env_bool("PULL_DISASTER_SL_DE40", True),
    "US500": _env_bool("PULL_DISASTER_SL_US500", True),
    "US30": _env_bool("PULL_DISASTER_SL_US30", True),
}
PULL_DISASTER_SL_MULT = _env_float("PULL_DISASTER_SL_MULT", 5.0)
PULL_DISASTER_SL_REARM_ATR = _env_float("PULL_DISASTER_SL_REARM_ATR", 1.0)
# Immediate post-disaster re-evaluation. A disaster-stop fill means the market
# made a sudden move the running signal did not anticipate. Instead of waiting
# for the next completed M5 bar, the bot re-reads the signal at once: if the H1
# direction has flipped, or price just reversed >= REEVAL_ATR x ATR from the
# last completed close against the closed trade, it switches with the market
# immediately (one position at a time; normal entry guards still apply).
PULL_DISASTER_REEVAL_ENABLED = _env_bool("PULL_DISASTER_REEVAL_ENABLED", True)
PULL_DISASTER_REEVAL_ATR = _env_float("PULL_DISASTER_REEVAL_ATR", 1.0)
# Percentage-of-ATR guard used when ratcheting the broker stop: we never set a
# stopLevel closer to market than this fraction of ATR, because Capital.com
# rejects stops too close to the current price (min-stop-distance rule). 0.0
# disables the floor. Only a safety valve — it does not change the exit model.
PULL_SLIP_GUARD_ATR = _env_float("PULL_SLIP_GUARD_ATR", 0.75)
# Global margin guard: if a NEW entry is rejected for insufficient margin, the
# bot pauses ALL new entries (open positions keep trading/exiting) and only
# resumes once free margin recovers past the blocked level (a position closing
# frees margin). BUFFER adds hysteresis so tiny fluctuations don't flap.
MARGIN_BLOCK_ENABLED = _env_bool("MARGIN_BLOCK_ENABLED", True)
MARGIN_BLOCK_RETRY_SEC = _env_float("MARGIN_BLOCK_RETRY_SEC", 15)
MARGIN_BLOCK_BUFFER = _env_float("MARGIN_BLOCK_BUFFER", 1.05)
# Per-symbol auto-calibration for the PullPrevH1 engine: any pair without an
# explicit SYMBOL_PULL_PARAMS entry derives its own pull_r/trail_r/max_hold from
# its recent M5/H1 structure. Results are cached and refreshed every TTL_SEC.
PULL_AUTO_TUNE_ENABLED = _env_bool("PULL_AUTO_TUNE_ENABLED", False)
PULL_AUTO_TUNE_BARS_M5 = _env_int("PULL_AUTO_TUNE_BARS_M5", 600)   # ~50h of M5
PULL_AUTO_TUNE_TTL_SEC = _env_int("PULL_AUTO_TUNE_TTL_SEC", 21600)  # 6h
# Round-trip cost in price units = spread + 2 x commission (matches the
# backtest's cost model; used to score trade R for the daily guard).
PULL_SYMBOL_ROUND_TRIP = {
    "XAUUSD": _env_float("PULL_ROUND_TRIP_XAUUSD", 0.38),
    "US100": _env_float("PULL_ROUND_TRIP_US100", 2.00),
    "JP225": _env_float("PULL_ROUND_TRIP_JP225", 10.0),
    "DE40": _env_float("PULL_ROUND_TRIP_DE40", 2.00),
    "US500": _env_float("PULL_ROUND_TRIP_US500", 0.80),
    "US30": _env_float("PULL_ROUND_TRIP_US30", 2.00),
}
# max_hold = 0 means NO time kill: a loss is held until it turns profitable or a
# signal flip/disaster stop closes it; profit is banked by pump_tip, profitable
# retracement trail, signal_flip, or the tiny-profit floor as fallback.
PULL_SYMBOL_DEFAULTS = {
    "XAUUSD": dict(pull_r=0.30, trail_r=0.15, max_hold=0),
    "US100": dict(pull_r=0.30, trail_r=0.50, max_hold=0),
    "JP225": dict(pull_r=0.30, trail_r=0.35, max_hold=0),
    "DE40": dict(pull_r=0.30, trail_r=0.50, max_hold=0),
    "US500": dict(pull_r=0.30, trail_r=0.35, max_hold=0),
    "US30": dict(pull_r=0.30, trail_r=0.35, max_hold=0),
}
# "Daily profit bot" guards (per symbol, R in entry ATR units, UTC midnight
# rollover): stop NEW entries once the day's net R reaches the target (lock in
# the day) or hits the max loss (stop the bleed). 0.0 = guard disabled. An open
# position is never force-closed by these — only new entries are blocked.
# PATTERN gate ("bigalign"): require a large H1 body aligned with the entry.
# Owner re-enabled this as an entry-quality gate (pairs with liquidity context).
PULL_BIG_ALIGN_ENABLED = _env_bool("PULL_BIG_ALIGN_ENABLED", False)
# Pattern-recognition gate for the PullPrevH1 engine ("bigalign"): only take a
# pull entry when the last completed H1 candle body is large AND aligned with
# the entry. Backtest-validated (2022-2025, honest fills) to raise WR ~50->62%
# and PF ~1.4-1.7 -> ~3.0-3.7 on XAUUSD/US100/US30 by skipping weak/chop H1
# bodies. Global switch forces it on for every enabled pair; per-symbol
# PULL_BIG_ALIGN_{SYM}_MULT tunes the body threshold (x H1-ATR).
PULL_BIG_ALIGN_MULT = {
    "XAUUSD": _env_float("PULL_BIG_ALIGN_XAUUSD_MULT", 1.0),
    "US100": _env_float("PULL_BIG_ALIGN_US100_MULT", 1.0),
    "JP225": _env_float("PULL_BIG_ALIGN_JP225_MULT", 1.0),
    "DE40": _env_float("PULL_BIG_ALIGN_DE40_MULT", 1.0),
    "US500": _env_float("PULL_BIG_ALIGN_US500_MULT", 1.0),
    "US30": _env_float("PULL_BIG_ALIGN_US30_MULT", 1.0),
}
SYMBOL_PULL_PARAMS = {
    sym: {
        "pull_r": _env_float(f"PULL_PULL_R_{sym}", PULL_SYMBOL_DEFAULTS.get(sym, {}).get("pull_r", 0.30)),
        "trail_r": _env_float(f"PULL_TRAIL_R_{sym}", PULL_SYMBOL_DEFAULTS.get(sym, {}).get("trail_r", 0.35)),
        "max_hold": _env_int(f"PULL_MAX_HOLD_{sym}", PULL_SYMBOL_DEFAULTS.get(sym, {}).get("max_hold", 0)),
        "round_trip": PULL_SYMBOL_ROUND_TRIP.get(sym, 0.0),
        "bigalign_enabled": bool(PULL_BIG_ALIGN_ENABLED),
        "bigalign_mult": PULL_BIG_ALIGN_MULT.get(sym, 1.0),
    }
    for sym in SYMBOLS
}



# Universal pull scanner (whole-board discovery). DISABLED: the universal
# ranking logic is not used — the bot trades ONLY the manually configured
# SYMBOLS (minus BLACKLIST_SYMBOLS). To trade a new pair, add it to SYMBOLS and
# enable its PULL_{SYM} engine manually. Set true to bring the board scan back.
UNIVERSAL_SCANNER_ENABLED = _env_bool("UNIVERSAL_SCANNER_ENABLED", False)

# ── Pair scanner — whole-board trading (daily-returns bot) ───────────
# The bot scans ALL ~4000 Capital.com markets in one request every
# SCANNER_SCAN_SEC and takes the top-K highest-momentum TRADEABLE instruments
# that pass the tradability screen (status, spread, ATR band, streaming).
# Trades are simple trend+breakout with a fixed ATR SL/TP ("simple sl, take
# profit at max"). Honest fills (entry at ask for BUY / bid for SELL), cost =
# live spread + SCANNER_COST_R of price, validated by _bt_pair_scanner.py.
SCANNER_ENABLED = _env_bool("SCANNER_ENABLED", True)
SCANNER_SCAN_SEC = _env_int("SCANNER_SCAN_SEC", 120)
SCANNER_TOP_K = _env_int("SCANNER_TOP_K", 4)
SCANNER_TIMEFRAME = _env_int("SCANNER_TIMEFRAME", 15)        # M15 analysis bars
SCANNER_LOOKBACK_BARS = _env_int("SCANNER_LOOKBACK_BARS", 300)
# Tradable universe filter. Real Capital.com instrumentType values are plural:
# "INDICES", "CURRENCIES", "COMMODITIES" (covers metals AND energy), and
# "CRYPTOCURRENCIES". "SHARES"/"ETFS"/"BONDS" can be added to trade stocks.
SCANNER_TYPES = _env_str("SCANNER_TYPES",
    "INDICES,CURRENCIES,COMMODITIES,CRYPTOCURRENCIES").split(",")
SCANNER_MAX_SPREAD_R = _env_float("SCANNER_MAX_SPREAD_R", 0.0004)   # spread <= 4bps of price
SCANNER_MIN_ATR_R = _env_float("SCANNER_MIN_ATR_R", 0.0002)         # min volatility 2bps/bar
SCANNER_MAX_ATR_R = _env_float("SCANNER_MAX_ATR_R", 0.01)           # max volatility 1%/bar
# Momentum ranking (snapshot-based; M15 6-bar ROC used for the entry filter).
SCANNER_MIN_PCT_CHANGE = _env_float("SCANNER_MIN_PCT_CHANGE", 0.10) # abs daily move >= 0.10%
# Entry / exit rule (R in SCANNER_TIMEFRAME ATR units).
SCANNER_SL_R = _env_float("SCANNER_SL_R", 1.5)
SCANNER_TP_R = _env_float("SCANNER_TP_R", 2.0)
SCANNER_TRAIL_AT_R = _env_float("SCANNER_TRAIL_AT_R", 1.0)   # start trailing once >= 1R
SCANNER_MAX_HOLD_BARS = _env_int("SCANNER_MAX_HOLD_BARS", 16)   # M15 bars (~4h)
SCANNER_EMA_FAST = _env_int("SCANNER_EMA_FAST", 20)
SCANNER_EMA_SLOW = _env_int("SCANNER_EMA_SLOW", 50)
SCANNER_SWING_BACK = _env_int("SCANNER_SWING_BACK", 10)      # breakout vs max high of last N bars
SCANNER_ROC_BARS = _env_int("SCANNER_ROC_BARS", 6)
SCANNER_BREAKOUT_MIN_R = _env_float("SCANNER_BREAKOUT_MIN_R", 0.0)  # fresh breakout: close must pierce swing by >= X*ATR
SCANNER_COOLDOWN_SEC = _env_int("SCANNER_COOLDOWN_SEC", 1800)   # no re-entry on same epic
SCANNER_COST_R = _env_float("SCANNER_COST_R", 0.0001)           # extra round-trip cost f(bps)
SCANNER_HIST_SPREAD_R = _env_float("SCANNER_HIST_SPREAD_R", 0.00008)  # per-bar spread cost f(price) for offline M1-parquet backtests
SCANNER_MAX_TRADES_DAY = _env_int("SCANNER_MAX_TRADES_DAY", 6)  # per-epic daily cap

# General scalper fixed pull params (validated in _bt_general_scalper.py):
# ONE parameter set for EVERY pair — no per-symbol tuning. The scanner's top-K
# momentum ranking is the only selector: the bot trades whatever pair is
# currently leading the board (scan and see, no fixed symbol configuration).
SCANNER_PULL_R = _env_float("SCANNER_PULL_R", 0.30)
SCANNER_TRAIL_R = _env_float("SCANNER_TRAIL_R", 0.35)
SCANNER_MAX_HOLD = _env_int("SCANNER_MAX_HOLD", 12)

# App API auth (protects backend from unauthorized writes)
APP_API_KEY = _env_str("APP_API_KEY", "")

# USD to NGN exchange rate for Paystack payments
USD_TO_NGN_RATE = _env_float("USD_TO_NGN_RATE", 1500.0)


# News-aware trading
NEWS_AWARE_ENABLED = _env_bool("NEWS_AWARE_ENABLED", True)
NEWS_PRE_WINDOW_MINUTES = _env_int("NEWS_PRE_WINDOW_MINUTES", 15)
NEWS_SPIKE_WINDOW_MINUTES = _env_int("NEWS_SPIKE_WINDOW_MINUTES", 3)
NEWS_POST_WINDOW_MINUTES = _env_int("NEWS_POST_WINDOW_MINUTES", 60)
NEWS_CACHE_TTL_HOURS = _env_int("NEWS_CACHE_TTL_HOURS", 6)
NEWS_WIDER_SL_MULT = _env_float("NEWS_WIDER_SL_MULT", 1.5)
NEWS_WIDER_TP_MULT = _env_float("NEWS_WIDER_TP_MULT", 1.5)
NEWS_USER_EVENTS_PATH = _env_str("NEWS_USER_EVENTS_PATH", "data/user_events.json")
JBLANKED_API_KEY = _env_str("JBLANKED_API_KEY", "")
FINNHUB_API_KEY = _env_str("FINNHUB_API_KEY", "")

# Failover
FAILOVER_ENABLED = _env_bool("FAILOVER_ENABLED", False)
FAILOVER_ROLE = _env_str("FAILOVER_ROLE", "primary")

def is_market_open() -> bool:
    from datetime import datetime as _dt
    now = _dt.utcnow()
    wd = now.weekday()
    h = now.hour + now.minute / 60.0
    if wd == 6:
        return h >= MARKET_OPEN_SUNDAY_UTC
    if wd == 4:
        return h < MARKET_CLOSE_FRIDAY_UTC
    if 0 <= wd <= 3:
        if MARKET_DAILY_CLOSE_START <= h < MARKET_DAILY_CLOSE_END:
            return False
        return True
    return False


def is_market_open_for_symbol(sym: str) -> bool:
    """Check if market is open for a specific symbol."""
    from datetime import datetime as _dt
    now = _dt.utcnow()
    wd = now.weekday()
    h = now.hour + now.minute / 60.0

    if sym in ("US100", "NASDAQ", "NAS100", "US500", "SP500", "US30", "DOW", "DJ30"):
        # US100: Mon-Fri 14:30-21:00 UTC
        if 0 <= wd <= 4:
            open_t = US100_OPEN_HOUR_UTC + US100_OPEN_MINUTE_UTC / 60.0
            close_t = US100_CLOSE_HOUR_UTC
            return open_t <= h < close_t
        return False

    if sym in ("JP225", "NIKKEI", "N225", "JPN225"):
        # JP225: Asia overnight session (Mon 23:00 UTC - Sat 06:00 UTC, with a
        # daily break 06:00-23:00). Across midnight: active when h >= 23 OR h < 6.
        open_t = JP225_OPEN_HOUR_UTC + JP225_OPEN_MINUTE_UTC / 60.0
        close_t = JP225_CLOSE_HOUR_UTC
        if 0 <= wd <= 4:
            return h >= open_t or h < close_t
        if wd == 6:  # Sunday night = start of Monday's Asia session
            return h >= open_t
        return False  # Saturday daytime closed

    if sym in ("DE40", "GER40", "DAX", "GERMANY40"):
        # DE40: Europe session (Mon-Fri 07:00-21:00 UTC).
        if 0 <= wd <= 4:
            open_t = DE40_OPEN_HOUR_UTC + DE40_OPEN_MINUTE_UTC / 60.0
            close_t = DE40_CLOSE_HOUR_UTC
            return open_t <= h < close_t
        return False

    # XAUUSD: Sun 23:00 - Fri 21:00 UTC, closed 20:59-22:00 Mon-Thu
    if wd == 6:
        return h >= MARKET_OPEN_SUNDAY_UTC
    if wd == 4:
        return h < MARKET_CLOSE_FRIDAY_UTC
    if 0 <= wd <= 3:
        if MARKET_DAILY_CLOSE_START <= h < MARKET_DAILY_CLOSE_END:
            return False
        return True
    return False


def minutes_to_friday_close(sym: str):
    """Minutes until this symbol's weekly (Friday) close, or None if not Friday.

    Friday-aware entry gate: on Friday the bot stops opening NEW positions once
    the remaining time drops below FRIDAY_CLOSE_BLOCK_MIN. Existing positions
    are never force-closed by this.
    """
    from datetime import datetime as _dt
    now = _dt.utcnow()
    if now.weekday() != 4:
        return None
    h = now.hour + now.minute / 60.0
    if sym in ("US100", "NASDAQ", "NAS100", "US500", "SP500", "US30", "DOW", "DJ30"):
        close_t = US100_CLOSE_HOUR_UTC
    elif sym in ("JP225", "NIKKEI", "N225", "JPN225"):
        # Nikkei's weekly close is Friday 06:00 UTC (end of the Asia session
        # that started Thu 23:00). On Friday the session runs 00:00-06:00 UTC.
        if h >= JP225_CLOSE_HOUR_UTC:
            return None  # Friday session already closed this morning
        close_t = JP225_CLOSE_HOUR_UTC
    elif sym in ("DE40", "GER40", "DAX", "GERMANY40"):
        close_t = DE40_CLOSE_HOUR_UTC
    else:
        close_t = MARKET_CLOSE_FRIDAY_UTC
    return (close_t - h) * 60.0
