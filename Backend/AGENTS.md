# Gold Scalper — Anchored Summary

## Project
Gold scalping bot trading XAUUSD on Capital.com (MT5 removed). Built with Python, deployed on Render.

## Current Strategy (LIVE): Pull-into-H1 Scalper — BASE ONLY
- BASE strategy only: trade the M5 pullback in the direction of the last COMPLETED H1 candle body. The "bigalign" pattern gate is OFF (`PULL_BIG_ALIGN_ENABLED=false`). Engine: `app/pull_h1_scalper.py` (`PullPrevH1Scalper`), configs in `config.py` (`PULL_ENGINE_ENABLED`, `PULL_PULL_R_{SYM}`, `PULL_TRAIL_R_{SYM}`, `PULL_MAX_HOLD_{SYM}`).
- ACTIVE on XAUUSD, US100, US30 (`PULL_XAUUSD/US100/US30=true`). DE40/JP225/US500 disabled.
- EXIT is a BANKER with NO time kill — engine exits take precedence over the broker/bot-managed profit floor; a trade that is still in loss is never closed by profit logic and waits patiently until it reaches profit. The 3-4 completed M5 candles BEFORE entry set the expectation: strong aligned bodies/tiny wicks = OPTIMISTIC (let the trade travel; floor waits for `wave >= pump_atr x ATR`), wicky/doji/rejection candles = PESSIMISTIC (tiny-profit floor is the expectation exit). Exit priority: (1) `pump_tip` — a single M5 candle body >= `pump_atr` x ATR, banked only when net profitable; (2) `trail` — M5 close gives back >= `trail_r` of the favourable wave, a retracement close banked only when net profitable; (3) `signal_flip` — a valid pull setup fires in the OPPOSITE direction (mirrored entry trigger = the closing opportunity) and can close a loss; it FLIP-REVERSES only when that close was profitable (`PULL_REVERSE_ON_FLIP=true`); (4) `profit floor` — ratcheted broker stop / bot price-touch waits as the tiny-profit fallback, never below net breakeven and never triggered from a price that is still in loss. Disaster stop is the only other loss-side close. `max_hold = 0` everywhere = horizon cap disabled (and bot.py wall-clock watchdog gated off).
- RE-ENTRY ("buy more"): after a close banks its profit, if the H1 signal is STILL active in the same direction and price has moved past the closed trade's entry, the engine re-enters immediately (`reason=continuation`, `PULL_CONTINUATION_REENTRY=true`) — the previous trade is already closed. Otherwise it waits for a fresh pull setup.
- CAVEAT: the old fixed-horizon PF numbers (US30 1.73/1.83/1.81, XAUUSD 1.22/1.96/1.40, US100 1.38/1.86/1.34) were a look-ahead artifact (see Session 2026-10-12). Honest PF was break-even-to-losing; the base strategy is now run as a mechanical signal, not a proven edge.
- The Wave scalper (intra-candle M1 micro-waves) was REMOVED entirely on 2026-08-12. Its PF 4.17 was a legacy "level"-fill artifact; under market fills it is a loser (XAUUSD PF 0.53, −286R). Wave engine, sweep scripts, config, and render.yaml vars are deleted. Backtests: `_bt_pull_prevh1.py`, `_tune_pull_prevh1.py`.

## Bugs Found & Fixed

### Initial Deep Audit (12 bugs + MT5 purge)
All documented in prior conversation. Key fixes:
- `capital_client.py:177`: `reconnect()` now passes new credentials instead of cached
- `bot.py:419,582`: momentum `hasattr` fixed, Gemini exit advice wired
- `signal_engine.py:410-419`: recovered positions get 2× ATR trailing SL fallback
- `risk_manager.py:128-130`: spread filter normalized using `point`
- `capital_client.py:465-483`: daily PnL uses balance-based calc
- `bot.py:397`: entry threshold override was never read — added `getattr`
- `bot.py:162-166`: `shutdown()` guarded against missing `trade_executor`/`client`
- `bot.py:325`: bid/ask price selection fixed when no bid/ask columns
- `bot_pool.py:222`: subscription check fails closed (returns `False`)
- `trade_executor.py:43`: `close_all_bot_positions()` handles `None`
- `signal_engine.py:559`: NaN guard in ATR computation
- MT5 purge: deleted `mt5_client.py`, cleaned all references

### Final Audit (5 more bugs, commit `99e4870`)
1. **CRITICAL** — `capital_client.py:399`: position filter used `and` instead of `or` (matched wrong magic numbers)
2. **MEDIUM** — `bot.py:326`: BULLISH entry must always buy at ask regardless of M1 column availability
3. **MEDIUM** — `backtest.py:523`: event-loss forced close used bar `open` instead of `exit_px`
4. **MEDIUM** — `eurusd_strategy.py:159`: tp2 copy-paste bug (REVERTED — out of scope)
5. **LOW** — `bot.py:937`: `allowed_sessions` parsing failed on list input

### Session 2026-06-30: Entry Threshold Bug
**Discovered**: Live log analysis of bot on Render (2hr observation).

**Symptoms**:
- Bias engine works: correctly detects BEARISH (strength=1.00)
- Signal engine works: correctly detects H1 low breakouts
- **No trades ever enter** — every entry blocked by `score_below_entry_threshold`
- Max observed score: 0.135 (price at $4009.08, $1.07 below H1 low of $4010.12)
- Threshold: 0.85 required 85% of H1 range ($6.72) past boundary

**Root cause**: `SIGNAL_ENTRY_THRESHOLD = 0.85` in `config.py:91`. Score formula = `breakout_dist / range_size`. With H1 range ~$7.90, a 0.85 threshold requires $6.72 breakout — impossible for normal scalping. Industry research confirms: gold scalping entries trigger on $0.50-1.50 breakouts (scores 0.06-0.19).

**Fix** (3 files):
- `config.py:91`: `SIGNAL_ENTRY_THRESHOLD = 0.10` (was 0.85) — 10% of H1 range past boundary
- `config.py:137-138`: `META_THRESHOLD_MIN = 0.03`, `MAX = 0.30` (were 0.65/0.95)
- `bot.py:397-401`: Added `atr_entry_threshold` floor from signal (matching backtest behavior at `backtest.py:572-574`)

**Evidence**: Web research on gold scalping breakouts:
- Pro-Scalper: "H1 ATR below 15 pips → breakout entries fail" — minimum meaningful breakout ~$1.50
- Goldbtc.ai: "M5 ATR usually 0.8-2.5 USD" for XAUUSD
- Industry standard: entry on candle close past level, not deep penetration

## Live Bot Status
- Deployed at `https://gold-scalper-qyhg.onrender.com`
- Connects to Capital.com successfully, API 200 OK
- Bias engine correctly detects BEARISH/NEUTRAL
- **Prior to fix**: zero trades due to impossible entry threshold
- **After fix**: should enter on breakouts of ~$0.80+ past H1 boundary
- Balance: $22.72 (GoldScalper) / $19.40 (Bot-aliyuzub)
- FutureWarning: `google.generativeai` deprecated — should migrate to `google.genai`

### Session 2026-07-01: Adaptive Confirmation (vreg_vtight)
**Backtest sweep** confirmed that volatility-regime adaptive gating improves PF vs baseline:

| Mode | Trades | PF | WR | Description |
|---|---|---|---|---|
| baseline | 1391 | 2.48 | 32.1% | No confirmation |
| vreg_tight | 1384 | 2.70 | 33.9% | Low vol: BR >= 50th pct |
| **vreg_vtight** | **1382** | **2.83** | **35.0%** | **Low: >=60th, Normal: >=40th** |

**Key bug found**: Backtest's `pre_compute` broke because M5 is resampled from same M1 as H1, so M5 high can never exceed the *current* H1 high. Fixed by shifting H1 index by -2 (use *previous completed* H1 bar) — matching live bot behavior at `signal_engine.py`.

**Implementation** (3 files):
- `app/adaptive_confirmation.py` — new `AdaptiveConfirmation` class with rolling ATR/BR windows
- `app/bot.py:292` — `update(m1_data)` called every tick after M1 load
- `app/bot.py:453` — `should_enter()` gates entry before `_execute_entry`
- `config.py` — 5 new env vars (`ADAPTIVE_CONFIRMATION_ENABLED`, `ADAPTIVE_CONF_WINDOW`, `ADAPTIVE_CONF_P_LOW/NORM/HIGH`)

## Key Config Values
- `SIGNAL_ENTRY_THRESHOLD = 0.10` (env override: `SIGNAL_ENTRY_THRESHOLD`)
- `MIN_BREAKOUT_SCORE = 0.02` (minimum breakout as fraction of H1 range)
- `ATR_MULTIPLIER = 1.0`, `ATR_PERIOD = 14`
- `SL_ATR_MULTIPLIER = 1.0`, `TP1/2/3_MULTIPLIER = 2.0/4.0/6.0`
- `META_ENABLED = False` (default), clamps: 0.03-0.30
- `ADAPTIVE_CONFIRMATION_ENABLED = True` — gates entry by body-ratio percentile per vol regime
- `ADAPTIVE_CONF_P_LOW = 60` — low vol: require body ratio >= 60th pct
- `ADAPTIVE_CONF_P_NORM = 40` — normal vol: require body ratio >= 40th pct
- `ADAPTIVE_CONF_P_HIGH = 0` — high vol: no filter (0 = min body ratio)

### Session 2026-07-02: ML Direction Prediction (XGBoost)
**Trained two XGBoost models on 2007-2021 M5 data (1.1M bars, 26 features).**

**Model 1: Direction Predictor** — generic M5 direction 3 bars ahead (~75% accuracy).



**Implementation (5 files):**
- `app/direction_predictor.py` — new: feature engineering + XGBoost wrapper class
- `_train_direction_model.py` — standaline training script (2007-2021 train, yearly test)
- `app/signal_engine.py:42-70` — `_get_ml_direction()` resamples M1→M5, predicts via model
- `app/signal_engine.py:144-159` — ML validation in evaluate(): rejects if ML disagrees with bias
- `app/bot.py:45-55` — loads `DirectionPredictor` from `models/direction_xgb_m5.joblib` on init
- `config.py:148-150` — 3 new env vars (`ML_CONFIDENCE_THRESHOLD`, `ML_MODEL_PATH`, `ML_M1_HISTORY_BARS`)

**How it works:**
1. Live bot fetches 500 M1 bars instead of 100 for enough M5 history
2. `_get_ml_direction` resamples M1→M5→features→predict
3. If ML prediction (BUY/SELL) doesn't match bias direction, signal is rejected
4. Only enters when ML agrees with bias at confidence >= threshold (default 0.55)

## Key Config Values
- `ML_CONFIDENCE_THRESHOLD = 0.60` — minimum confidence for ML prediction
- `ML_MODEL_PATH = models/direction_xgb_m5.joblib` — direction model
- `ML_M1_HISTORY_BARS = 500` — M1 bars fetched for M5 feature computation

## Relevant Files
- `config.py` — all thresholds and multipliers
- `app/bot.py:397-401` — entry threshold logic (uses signal.score + atr_entry_threshold floor)
- `app/bot.py:452-458` — adaptive confirmation gate before entry
- `app/signal_engine.py:60,92-93,121` — score = min(breakout_dist / range_size, 1.0)
- `app/adaptive_confirmation.py` — volatility-regime adaptive confirmation class
- `app/backtest.py:572-574` — backtest threshold logic (uses max(atr_thresh, effective_et))
- `sweep_adaptive.py` — confirmation-mode sweep script (backtest comparison tool)
- `app/direction_predictor.py` — ML feature engineering + DirectionPredictor class
- `_train_direction_model.py` — direction model training (2007-2021, OOS test 2022-2025)
- `_bt_ml.py` — ML-integrated backtest script
- `models/direction_xgb_m5.joblib` — trained direction model

### Session 2026-07-02b: Codebase Audit Fixes
**Discovered**: Systematic code review during H1 data debugging identified 11 additional bugs across 6 files.

**Fixes applied:**

| # | File | Line | Bug | Fix |
|---|---|---|---|---|
| 1 | `risk_manager.py` | 51 | Tier indexing off-by-one (`t` used as 0-based) | `t - 1` |
| 2 | `risk_manager.py` | 172 | `event_trades` reset to 0 on single exit breaks event limit | `-= 1` |
| 3 | `signal_engine.py` | 58-82 | ML predict exception kills signal evaluation | `try/except` |
| 4 | `meta_strategy.py` | 124-128 | DRAWDOWN regime unreachable (CHOPPY checked first) | Swap order |
| 5 | `capital_client.py` | 107-119 | Zombie session on ping failure (non-200 silently ignored) | `self.connected = False` |
| 6 | `capital_client.py` | 178-181 | `reconnect()` passed stale `api_key` from init | Optional `api_key` param |
| 7 | `capital_client.py` | 142-147 | 429 rate-limit retry exhausts loop, returns `None` | Return response on last attempt |
| 8 | `trade_executor.py` | 34-41 | `close_position()` crashes on exception | `try/except` |
| 9 | `trade_executor.py` | 53-55 | `get_positions()` returns `None` → crash | `or []`, `.get("symbol")` |
| 10 | `trade_executor.py` | 28-30 | `last_order_error()` called as function but might be property | `callable` guard |
| 11 | `bot.py` | 553 | `_event_start_ts` access crashes if `position_manager` replaced | `getattr` guard |

### Session 2026-07-06: ML Override Session Limit Bug
**Discovered**: Live log analysis - ML overrides blocked by `session_trade_limit (12/10)` despite `risk_manager.py:116` already allowing override bypass at entry check.

**Root cause**: `record_entry()` at `risk_manager.py:166` unconditionally incremented `session_trades` for ALL trades (including ML overrides). Even though overrides bypassed the entry check, they consumed session limit slots, starving regular (non-override) trades.

**Backtest validation** (2022-2024, live-config replicated):

| Scenario | Trades | WR | PF | Net PnL | vs Baseline |
|---|---|---|---|---|---|
| A (No limit) | 8,103 | 84.1% | 5.31 | +$20,939,953 | baseline |
| **B (Live current: override bypass entry + count)** | **7,596** | **83.2%** | **4.97** | **+$19,029,593** | **-$1,910,361 (9.1%)** |
| **C (Fix: override bypass entry + don't count)** | **8,047** | **84.0%** | **5.26** | **+$20,633,535** | **-$306,419 (1.5%)** |
| D (Limit=999) | 8,103 | 84.1% | 5.31 | +$20,939,953 | identical |

Scenario C preserves 98.5% of baseline profit vs B's 90.9%. Override trades shouldn't consume regular trade quota.

**Fix** (2 files):
- `risk_manager.py:166-169`: `record_entry()` now accepts `ml_override=False` param; only increments `session_trades` when `not ml_override`
- `bot.py:949`: passes `signal.get('ml_override', False)` to `record_entry()`

**Relevant files**: `_bt_session_comparison.py` — reusable comparison script

### Session 2026-07-06b: Market Close Not Detected
**Symptoms**: Bot repeatedly tries to enter after market close, spamming `"GOLD is currently closed"` errors from Capital.com API. `is_market_open()` returned `True` on Mon-Thu at 20:59 UTC.

**Root cause** (two issues):
1. `config.py:is_market_open()` only checked Friday close and Sunday open — ignored the **daily close window** (20:59-22:00 UTC Mon-Thu) that gold has every weekday.
2. Bot had no fallback when Capital.com rejected the order with "currently closed" — it just logged the error and retried next tick.

**Fix** (2 files):
- `config.py`: Added `MARKET_DAILY_CLOSE_START` (20:59) and `MARKET_DAILY_CLOSE_END` (22:00) env vars; `is_market_open()` now returns `False` during the daily close window on Mon-Thu.
- `bot.py:947-962`: When `open_market` fails, checks `client.last_order_error` for "currently closed" and immediately sets `state = MARKET_CLOSED` instead of retrying.

### Session 2026-07-06c: Market CLOSED → IDLE Loop
**Discovered**: After `_check_market_dynamic()` falsely returned TRADEABLE during daily close window (21:10 UTC, Mon), bot entered IDLE state and tried to trade → entry blocked by market_status check at line 835 → state set to IDLE → retry next tick → infinite loop.

**Root cause**: `_execute_entry()` at `bot.py:837` set `self.state = self.STATES["IDLE"]` when `fresh_info.get("market_status") != "TRADEABLE"`. This put the bot right back into the trade-seeking loop.

**Fix** (3 commits):
- `ca03629` — `bot.py:837`: set `MARKET_CLOSED` instead of `IDLE`
- `f59859b` — `bot.py:353`: skip dynamic check when already `MARKET_CLOSED` (prevents 60s cooldown from blocking reopen)
- `5f2b94f` — `bot.py:364,839`: reset `_last_market_status_check = 0.0` when entering `MARKET_CLOSED`

### Session 2026-07-06d: Payment Subscription Verification
**Discovered**: Three issues in subscription/payment code.

**Fixes** (`c86b15f`):
1. **Synchronous httpx in async context** — `initialize_payment()` and `create_maxelpay_payment()` used synchronous `httpx.post(timeout=15)` blocking the event loop. Changed to `httpx.AsyncClient` with `await`.
2. **MaxelPay amount underpayment** — user could specify any amount below due. Changed to `amount = max(amount, due, 1.0)` at `api.py:901`.
3. **Webhook signature verification** — `verify_maxelpay_webhook()` at `subscription.py:553` only tried normalized JSON. Now falls back to raw body if normalized fails.

**Payment flow verified**:
- Paystack: init → user pays (card/bank_transfer via `channels` param) → verify + webhook (both with dedup)
- MaxelPay: init → user pays → server-to-server callback (no race condition)
- Demo: no subscription checks, runs free
- Live: trial → 15% of profit per 30-day period → must pay to continue

### Session 2026-07-16: Multi-Symbol Race Condition Fix (Per-Symbol State Machine)

**Discovered**: US100 trade opened but bot couldn't close it (user closed manually). Gold opened immediately after manual close, confirming Gold signal was blocked while US100 was in trade.

**Root causes (8 bugs)**:

| # | Severity | Bug | Impact |
|---|---|---|---|
| 1 | CRITICAL | Single `self.state` shared across XAUUSD & US100 | When US100 enters, state=IN_TRADE blocks Gold search. When US100 exits, Gold loses its state. |
| 2 | CRITICAL | `close_all_bot_positions()` used `cfg.SYMBOL` (XAUUSD only) | US100 positions **never closed** by bot — ASP timeout, event loss, all exit paths failed |
| 3 | CRITICAL | Shared `_event_start_ts` across symbols | US100 entry timestamp used for Gold timeout — Gold exits prematurely |
| 4 | HIGH | `_symbol_signals` keyed by internal code but position `symbol` field = instrumentName | ASP exit logic never triggered (key mismatch) |
| 5 | HIGH | Event PnL mixed both symbols | US100 loss could trigger event loss limit, closing profitable Gold |
| 6 | HIGH | `_current_signal` overwritten per symbol | Dashboard shows wrong signal data |
| 7 | MEDIUM | Market status check shared | One symbol's market check cached for other |
| 8 | LOW | `_handle_waiting_for_funds` didn't know which symbol | All symbols forced to WAITING_FUNDS |

**Fix** (3 files):

1. **`trade_executor.py:54`** — `close_all_bot_positions(symbol=None)` now accepts optional symbol param, filters by it
2. **`position_manager.py:43-46`** — `refresh()` now tags each position with `_symbol_code` (internal code like "XAUUSD") so exit logic can match positions to symbols
3. **`bot.py`** — Full rewrite of state machine to per-symbol:
   - Added `_symbol_event_start_ts: Dict[str, Optional[float]]` — per-symbol entry timestamps
   - Added `_tick_symbol(sym, pnl_data)` — per-symbol state dispatch
   - Rewrote `_handle_in_trade(sym, pnl_data)` — filters positions by `_symbol_code`, checks ASP exit per-symbol, closes per-symbol
   - Rewrote `_execute_entry()` — uses `self._symbol_states[sym]` instead of `self.state`
   - All `close_all_bot_positions()` callers now pass `symbol=sym`
   - `start()`, `stop()`, `emergency_close()`, `login()`, `initialize*()` all update per-symbol states
   - Fixed pre-existing `ml_conf` NameError in `_execute_entry` log message

**Result**: XAUUSD and US100 now have independent state machines. Gold can trade while US100 is in trade. US100 positions can be closed by ASP exit logic. No more cross-symbol interference.

**Relevant files**: `app/bot.py`, `app/trade_executor.py`, `app/position_manager.py`

### Session 2026-07-16b: Smart Timeout Exit Logic (Signal-Driven Exits)

**Problem**: Old timeout was a blind 25-min (`ASP_TIMEOUT_BARS=5`) forced exit. ASP predicts H1-level reversals that take 1-4 hours to develop. US100 trade held manually 6+ hours successfully — but bot would have killed it at 25 min.

**Root cause**: Timeout fired once → forced exit. No re-evaluation of whether the signal was still valid.

**Fix** (4 files):

1. **`bot.py:576-702`** — `_handle_in_trade()` rewritten with smart timeout:
   - Timeout check moved **outside** `if is_asp:` block — always runs even if original signal data is lost
   - On timeout: re-scans ASP via `engine.evaluate_asp_entry()` for same symbol
   - Tracks `_symbol_exit_confirms[sym]`: consecutive same-direction re-scan confirmations
   - Same-direction re-scan → `confirm_count += 1`, if ≥ 2 confirms → hold, reset timeout
   - Different direction or no signal → `confirm_count = 0` → EXIT
   - Removed old `for pos in sym_positions` loop (all positions share same signal, just use first)

2. **`config.py:138-141`** — Per-symbol timeout config:
   ```
   SYMBOL_ASP_TIMEOUT_BARS = {
       "XAUUSD": env("ASP_TIMEOUT_BARS_XAUUSD", 24),  # 24 bars × 5min = 2 hours
       "US100": env("ASP_TIMEOUT_BARS_US100", 24),
   }
   ```
   Old `ASP_TIMEOUT_BARS=5` (25 min) kept for backward compat but unused.

3. **`render.yaml`, `render_env.json`** — Updated to `ASP_TIMEOUT_BARS_XAUUSD=24`, `ASP_TIMEOUT_BARS_US100=24`

4. **`app/api.py:425`** — Config snapshot uses `cfg.SYMBOL_ASP_TIMEOUT_BARS`

**How it works**:
```
Trade enters (BUY XAUUSD, ASP signal)
  t=0:   bars_held=0, timeout_bars=24
  t=60m: bars_held=12, still < 24 → continue
  t=120m: bars_held=24 → timeout fires
    → re-scan ASP → BUY signal → confirm_count=1 (hold, need ≥ 2)
  t=125m: bars_held=25 → timeout fires
    → re-scan ASP → BUY signal → confirm_count=2 → reset timeout, hold
  ...
  t=180m: bars_held=12 (reset) → timeout fires
    → re-scan ASP → SELL signal → confirm_count=0 → EXIT (signal reversed)
```

**Result**: Trades stay open as long as ASP confirms the move. US100 overnight trade would have been held for hours instead of killed at 25 min. Noise signals (single re-scan mismatch) don't force premature exit — need ≥ 2 confirms.

**Relevant files**: `app/bot.py`, `config.py`, `render.yaml`, `render_env.json`, `app/api.py`

### Session 2026-07-16c: US100 Order Fails — Symbol Filter Missing in open_position

**Symptoms**: US100 SELL order submits but returns "Order submitted but position not confirmed" every time. XAUUSD works fine.

**Root cause**: `capital_client.py:open_position()` calls `get_positions()` without passing `symbol` param. `get_positions()` defaults to `cfg.SYMBOL` (XAUUSD), so:
1. Opposing-position check only sees XAUUSD positions — misses existing US100 positions
2. Confirmation poll (12s) only looks for XAUUSD epic — never sees the new US100 position → timeout

**Fix** (`capital_client.py:571,590`): Both `get_positions()` calls in `open_position()` now pass `symbol=symbol` so they filter for the correct instrument.

**Relevant files**: `app/capital_client.py`

### Session 2026-08-07: Wave Engine Live Verification + Cut-R Sign Bug

**Discovered while wiring the live `WaveScalper` engine** (which replicates
`_sweep_candle_wave.run_candle_wave` trade-for-trade):

**5 live-engine bugs fixed in `app/wave_scalper.py`** (verified via a synthetic
backtest-vs-live equality harness, `_wave_engine_test.py`, ALL MATCH on 5 seeds):
1. `_start_candle` used `prev_idx=-2`, always rejected by `_compute_gate` → ATR
   never set (live produced 0 trades); now `prev_idx = len(h1)-2`.
2. Rollover force-close used a per-feed local `prev_close` reset each call →
   closed at the new candle's open instead of the old candle's final close;
   added persistent `_last_close`/`_last_ts`.
3. `_start_candle` anchored the forming candle positionally (`prev_idx+1`),
   wrong when the M1 cache holds future bars (warm-up backfill); now time-based
   via `h1.index.get_loc(ts)`.
4. The rollover bar was consumed by exit detection; it is now held back —
   `candle_end` pending is returned and the bar trades under the new candle
   after `confirm_exit`.
5. `confirm_exit` cleared `_rider` on cut/lock, allowing re-entry after a
   jump-rider exit (contradicts the sweep); only `rider_trail` clears rider.

**CRITICAL — cut-R sign bug in the reference sweep** (`_sweep_candle_wave.py`
~line 146, and mirrored in `_wave_strict_compare.py`): long cuts computed R as
`(entry − stop)/ATR − cost` = `+cut − cost` (−0.02R) instead of the true
`−cut − cost` (−0.08R). Masked because cost (0.05) > cut (0.03). Fixed the sign
in both scripts. **Corrected XAUUSD OOS: PF 6.61 → 4.17, +1035 → +927R, dd
1.4 → 2.8R; all 12 pairs re-run, still strongly positive (PF 3.16–5.59).** The
live engine prices exits from actual fills, so its PnL was honest either way.

**Live-equivalence verified on real data** (`_wave_real_compare.py`): replay of
real XAUUSD M1 through the engine (gate open) matches `run_candle_wave`
trade-for-trade, R-for-R across three 3-month OOS windows (2023, 2024, 2025) —
7316 trades, zero differences.

**Relevant files**: `app/wave_scalper.py`, `_sweep_candle_wave.py`,
`_wave_strict_compare.py`, `_wave_engine_test.py`, `_wave_real_compare.py`,
`WAVE_STRATEGY.md` (§6 updated), `AGENTS.md`.

### Session 2026-08-14: Email Service (Resend) + Payment Auto-Restart + Email Branding

**Email delivery (`app/email_service.py`)** — Resend-powered, dormant until
`RESEND_API_KEYS` + `RESEND_FROM_EMAIL` are set (never breaks trading if email
fails). Rotating keys: comma-separated `RESEND_API_KEYS` rotate round-robin and
fail over to the next key on any non-success; legacy `RESEND_API_KEY` appended
when both present; failing keys skipped for `_KEY_PENALTY_SEC` (300s). Emails go
only to the Capital.com-registered identifier, only when `allow_email` (transactional)
/ `allow_marketing` (promo). Per-type throttles via `email_log` table. New tables:
`email_prefs`, `email_log` (+ `idx_email_log_lookup`).

**Triggers**: welcome = explicit bot start only; payment received (Paystack
verify + MaxelPay callback); trial-ending/expired + fee-due + promo + daily PnL
recap via the hourly scheduler in `main.py` (`email_scheduler_loop`).

**2026-08-14 fixes**:
1. **No connect-time email** — `start_trial()` (subscription.py) no longer sends
   the welcome email (and returns `True`/`False` = new trial created). The welcome
   fires only from `api.py device_start_bot` when `trial_created` (explicit start),
   or from the consent flow (`send_welcome`). Connecting an account alone sends
   nothing.
2. **Auto-restart after payment is conditional** — `_restore_bot_after_payment`
   (api.py) now only restarts a bot whose account is still `active=1` in the DB.
   A subscription-lapse stop leaves `active=1` (bot self-stops, no flag change) so
   it auto-resumes on payment; a **manual** stop sets `active=0` (`device_stop_bot`)
   so a later payment never re-starts it.
3. **Email branding** — every template renders the Quantora logo in the header
   (`app/static/logo.png`, 256px copy of the Flutter asset) served by FastAPI at
   `/static/logo.png`; URL = `PUBLIC_BASE_URL/static/logo.png` (env `PUBLIC_BASE_URL`,
   override `BRAND_LOGO_URL`). Dark gold theme matching the app. Payment email now
   only claims the bot resumed when that is actually true ("If your bot was paused
   because the subscription lapsed, it has automatically resumed").

**Relevant files**: `app/email_service.py`, `app/static/logo.png`, `app/api.py`
(static mount, `_restore_bot_after_payment`, welcome-on-start), `app/subscription.py`
(`start_trial` returns bool), `main.py` (email scheduler), `render.yaml`
(`RESEND_API_KEYS`, `RESEND_FROM_EMAIL`, `PUBLIC_BASE_URL`), Flutter
`gold_scalper_app/lib/{models/email_prefs.dart,providers/bot_provider.dart,
widgets/email_permission_sheet.dart,screens/home_screen.dart,screens/settings_screen.dart}`.

**Two backends (primary + backup)**: both deploy the same repo, so both serve
`/static/logo.png`. Set `PUBLIC_BASE_URL` on each Render service to that
service's OWN URL (or use `BRAND_LOGO_URL` for one fixed external logo). The
hourly email scheduler only runs on the failover leader
(`main.py email_scheduler_step` calls `failover.can_trade()` when
`FAILOVER_ENABLED=true`) so two instances sharing one DB never double-send
scheduled emails; transactional emails from API requests still fire from either.

**Email frequency (no spam)**: trial reminders fire only at milestones — exactly
**14 days** and **7 days** before the trial ends (`main.py _email_scheduler_one`
matches `days_remaining in (14, 7)`), plus the single "trial ended" notice when
it expires (`billing_trial_expired` cooldown = 30 days). Promos are at most one
every **14 days** (`promo` cooldown). Fee-due reminders stay 24h (real debt).

### Session 2026-08-30: Broker Trailing Stop (fill-gap fix) + Live Verification

**Live bleed root cause**: Pull-scalper trail exits were closed by a market
`DELETE /positions/{dealId}` on the 15s poll loop, so the fill slipped far past
the engine's intended bar-close trail price (11 of 21 trail exits closed worse
than entry — impossible at bar-close fills). Trail exits = −4.87 of the −4.82
live week; pump_tip = +0.27 was fine.

**Backtest evidence** (`_bt_trailstop_validate.py`, M1 touch-fill vs bar-close+gap modeling,
2025 + 2026, identical entries/costs):
- US100: broker stop lifts PF 1.41→2.62 & WR 43→59% (2025), 1.01→2.62 & 38→67% (2026)
- US30 : broker stop lifts PF 1.35→2.56 & WR 42→60% (2025), 1.09→2.08 & 44→60% (2026)
- XAUUSD: broker stop HURTS (PF 0.94–0.04) — chop-outs on gold's tight trail_r=0.15;
  gold did NOT bleed live (+0.34), keeps bar-close trail.

**Implementation**:
- `pull_h1_scalper.py`: `trail_stop_level()` returns the broker stop price
  `run_ext ± (1−trail_r)·wave`; `confirm_exit` now prefers the actual market
  fill over the stale bar close for daily-R bookkeeping.
- `config.py`: `PULL_TRAIL_STOP_ENABLED` is now a **per-symbol dict**
  (US30=True, US100=True, XAUUSD=False, others False); legacy
  `PULL_TRAIL_STOP_ENABLED=true` still forces all on. `PULL_SLIP_GUARD_ATR`
  (0.75) keeps stops out of the broker's min-stop-distance rejection zone.
- `bot.py`: `_sync_pull_trail_stop` ratchets the stopLevel via
  `modify_position` each completed M5 bar; `_actual_fill_price` passes the real
  fill to confirm_exit; broker-stop external closes recorded as `trail` exits.

**CRITICAL OPERATIONAL CAVEAT — read-back verification** (verified against
official Capital.com docs open-api.capital.com + a third-party finding that the
**DEMO API silently ignores `stopLevel`/`profitLevel` on POST /positions**,
returning 200 without arming; the documented fix is exactly our PUT update path):
- Docs confirm `PUT /api/v1/positions/{dealId}` accepts `stopLevel` (returns a
  `dealReference` on 200), so the mechanism is valid on LIVE.
- **BUT `CAPITAL_DEMO=true` in the demo .env**: on demo the PUT may silently
  no-op, so `modify_position` returning True does NOT prove the stop is armed.
- Therefore `_sync_pull_trail_stop` now reads the position back
  (`_verify_pull_stop`) after each ratchet and logs:
  - `Pull trail stop ratcheted & VERIFIED -> x` (broker IS protecting), or
  - `Pull trail stop VERIFY FAILED ... Trading unprotected` (demo ignored it).
- **First-live-run check**: look for VERIFIED lines, NOT the FAILED warning, on
  US30/US100. If FAILED, the broker is not applying stops — disable the fix
  (or move to live account) before trusting it.

### Session 2026-10-12: Pull-into-H1 STRATEGY KILLED — backtest look-ahead

**Question investigated**: live demo lost steadily and its trades did not
resemble the (profitable) backtest.

**Root cause — backtest look-ahead, NOT a live bug.**
`_tune_recovered.build()` (and every script that repeats the pattern:
`_tune_pull_prevh1_recovered`, `_bt_pull_gates`, `_sweep_*`) built the H1
context as `atr.reindex(m5, ffill).shift(1)` — the `.shift(1)` lags only ONE
M5 bar, so `pa`/`h1dir`/`h1body` still came from the **current forming H1
hour**. The live engine (`pull_h1_scalper._refresh_context`) correctly uses
`h1[h1.index < current_hour]` = the **previous completed** hour. The MQL5 EA
mirrors the live engine, so the EA/live bot were right; the backtest was peeking.

**Proof (XAUUSD, Dec 2025 window, `_verify_pull_live_vs_bt.py`)** — replay the
live engine vs the backtest:
- both bigalign OFF, old context: bt 44 / live 41 / match 30
- both bigalign ON,  old context: bt 14 / live 15 / match **4**  (gate filtered
  a different set because it ran on the wrong H1 candle)
- both bigalign OFF, honest `prev_h1` context: bt 38 / live 41 / match **38,
  backtest-only 0** → entries identical trade-for-trade once the peek is removed.
- Forcing the engine to the current hour made matches *worse* (8 vs 11), ruling
  out the engine as the divergent side.

**Fix**: `_tune_recovered.build(..., prev_h1=True)` (new default) shifts the H1
series by one full hour BEFORE reindexing:
`atr.shift(1).reindex(m5, ffill)`, same for `h1dir`/`h1body`. `prev_h1=False`
reproduces the old (wrong) numbers.

**Consequence — the edge was the look-ahead.** Honest PF (train/valid/OOS):
- US30   **0.99 / 0.81 / 0.94**  (was reported 1.73 / 1.83 / 1.81)
- XAUUSD **0.72 / 0.83 / 1.32**  (was 1.22 / 1.96 / 1.40)
- US100  **0.80 / 1.02 / 0.84**  (was 1.38 / 1.86 / 1.34)

All break-even-to-losing → the strategy has no real edge; that is why the demo
bled. `_honest_pf.py` reproduces the table.

**Action — KILLED.** `config.py`: `PULL_ENGINE_ENABLED` all False (env defaults
flipped) and `PULL_AUTO_TUNE_ENABLED` default False. `render.yaml`: the three
`PULL_XAUUSD/US100/US30` vars set to `false` (re-enable only if re-validated
without look-ahead). The MQL5 EA must also be removed from the MT5 chart by
hand (no local MetaEditor).

**Relevant files**: `_tune_recovered.py` (build fix), `_verify_pull_live_vs_bt.py`
(engine-vs-backtest harness), `_honest_pf.py` (inflation table), `config.py`,
`render.yaml`, `app/pull_h1_scalper.py` (verified correct — NOT changed).

### Session 2026-10-12b: Base strategy RE-ENABLED + profit-only exit (no time kill)

Owner decision (overrides the kill above): the BASE pull-into-H1 strategy stays
active; the "bigalign" pattern gate stays OFF.

- `config.py`: `PULL_ENGINE_ENABLED` `PULL_XAUUSD/PULL_US100/PULL_US30` defaults
  flipped back to **True** (DE40/JP225/US500 still False). `PULL_BIG_ALIGN_ENABLED`
  remains False. `PULL_SYMBOL_DEFAULTS[*]["max_hold"]` = **0** (0 disables the
  horizon cap); `SYMBOL_PULL_PARAMS` fallback max_hold = 0.
- `render.yaml`: `PULL_XAUUSD/US100/US30` = "true"; `PULL_MAX_HOLD_*` = "0".
- `app/pull_h1_scalper.py` `_evaluate_exit`: the `max_hold` branch is now guarded
  by `self.max_hold_bars > 0`, so 0 never fires. Exits — **trail** (give back
  `trail_r` of the favourable wave), **pump_tip** (single M5 candle body >=
  `pump_atr` x ATR), and **signal_flip** (see below). Constructor default
  `max_hold_bars=0`. Docstring updated. The `bot.py` wall-clock
  `max_hold_watchdog` is already gated by `max_hold_bars > 0`, so it is off too.
- **Close = mirrored entry ("closing opportunity").** Extracted the entry trigger
  into `_pull_setup_fires(dirn)` (2-close run + pullback >= pull_r*ATR + turn
  bar). `_evaluate_entry` uses it with `_h1dir`; `_evaluate_exit` ALSO calls it
  when `_h1dir == -position` and emits `signal_flip` — so the bot hunts a close
  with the exact same pattern it uses to open, no arbitrary stop/expectancy rule.
  After the close the next bar may open the opposite trade through the normal
  entry path.
- Owner's exit theory: "focus on the profit it's making, no timeout kill, just
  wait — the market comes back in the signal's direction"; and for a trade that
  never profits, "as the bot searches for opportunity to open, it does for close
  too" → opposite-pull close (chosen over a protective stop or pure hold).

### Session 2026-10-12c: "Banker" exits + continuation re-entry

Owner refinement: the exit must BANK — pump/surge in profit is a one-time
opportunity and must stay; never stare at a retracement hoping to recover.

- `pump_tip` KEPT and always active (fires regardless of P&L): a single M5 body
  >= `pump_atr` x ATR is banked at that candle's close. It is checked FIRST in
  `_evaluate_exit`, before trail/signal_flip.
- Exit priority: `pump_tip` → `trail` → `signal_flip` → (optional `max_hold`).
- Continuation re-entry ("buy more"): `confirm_exit` records
  `_last_closed_dir`/`_last_closed_entry`; on the next flat bar `_evaluate_entry`
  re-enters with `reason=continuation` when the H1 signal is still in that
  direction AND price is strictly past the closed entry. A fresh pull setup still
  takes precedence (`reason=pull`). Config `PULL_CONTINUATION_REENTRY` (default
  True) + render.yaml. Passed into both engine construction sites in `bot.py`.
- Rationale: lock profit on the surge/opposition, then roll back in only when
  the trend proves itself past the old entry — previous trade is already closed.
- **Flip-and-reverse** (`PULL_REVERSE_ON_FLIP=true`): when `confirm_exit` closes
  a trade whose pending reason was `signal_flip`, it arms an immediate
  `reason=reversal` enter in the OPPOSITE direction (same valid signal that
  closed the trade). The bot closes, then opens the reverse on the next tick
  (one position at a time, never stacked). Trail/pump_tip closes go flat only.
  Direction = `BUY` if old_pos < 0 else `SELL`. Gated by `can_trade`.

Smoke-tested (temp scripts): `pump_tip` in profit, `trail`, `signal_flip`,
500 losing bars at max_hold=0 → no exit, continuation re-entry when price past
old entry, no continuation when H1 flipped, pull setup taking precedence; long
`signal_flip` → immediate `SELL` reversal, short `signal_flip` → immediate `BUY`
reversal, trail close → NO reversal (flat only). `import config` shows enabled
`[XAUUSD, US100, US30]`, bigalign False, max_hold all 0, continuation True,
reverse-on-flip True. Compile OK. The actual reversal opens on the next bot tick
(~15s poll) after the close fills — Capital.com has no atomic reverse order.
