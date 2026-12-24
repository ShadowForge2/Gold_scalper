# QuantoraFX — Repo Instructions

## Layout & entrypoints
- Root: `C:\Users\Sir AK HEE\Desktop\MY PROJECTS\QuantoraFX (scalping machine)`. Git `main` tracks `origin/main`.
- `Backend/` = Python FastAPI bot + Capital.com REST client (MT5 fully removed). `QuantoraFX_app/` = Flutter client (no separate `.git`).
- `Backend/main.py` → `create_app()`; `Backend/app/bot.py` → `Bot.run()` → `_tick()` → `_tick_symbol(sym)` (per-symbol state machines).
- `Backend/app/api.py` (routes, `/health` GET+HEAD), `Backend/app/capital_client.py`, `Backend/app/pull_h1_scalper.py`, `Backend/app/clid_interpreter.py`, `Backend/config.py`.
- `CLID_Master_Candle_Language_Intelligence_3.0.txt` at repo root (also in `Downloads`) is the intelligence spec pinned ABOVE every strategy.

## Exact commands
- Backend verify (run from `Backend/`):
  `python -m py_compile app\bot.py app\pull_h1_scalper.py app\clid_interpreter.py config.py`
  `python -c "import config; from app.bot import Bot; print('OK')"`
  `git diff --check -- app/bot.py app/pull_h1_scalper.py config.py AGENTS.md ../render.yaml` (LF→CRLF warnings only, harmless).
- Flutter: `C:\flutter\bin\dart.bat analyze lib` works; `C:\flutter\bin\flutter.bat analyze --no-pub` times out at 300000 ms; neither `flutter` nor `dart` is on PATH.
- Local Capital.com credentials are invalid (`error.invalid.api.key`) — no live API calls from this machine; use Dukascopy parquet `Backend/data/dukascopy/XAUUSD_M1_2026.parquet` (161262 M1 rows, ends `2026-06-17 02:47:00`).

## Deployment (Render)
- Build: `cd Backend && pip install -r requirements.txt`; Start: `cd Backend && uvicorn main:app --host 0.0.0.0 --port $PORT`.
- `render.yaml` holds env; **Render dashboard env overrides files** — always check there before assuming config (especially `PULL_BIG_ALIGN_ENABLED`, `PULL_*`, `CLID_*`).
- UptimeRobot free monitor uses `HEAD /health`. Auto-deploy on `main` may be enabled; pushing triggers redeploy.
- Frontend failover URLs: `https://quantorafx-scalping-machine.onrender.com`, `https://gold-scalper-22xr.onrender.com` (`/health` check, request failover on timeout/408/429/5xx).
- Local `CLID` / overseer changes are uncommitted and NOT deployed until pushed + redeployed. Do not stage the unrelated `D gold_scalper_app/...` deletions or untracked `Backend\_dbg_*.py` / `Backend\_*.py` / `PullH1Scalper.mq5`.

## Live baseline strategy (executable truth in `config.py` + `render.yaml`)
- `PullPrevH1Scalper` only, bigalign OFF (`PULL_BIG_ALIGN_ENABLED=false`), `max_hold=0` (no time kill).
- Enabled: `XAUUSD`, `US100`, `US500`, `US30`; blacklisted `DE40,JP225`. `PULL_TRAIL_STOP_*` true for all 4 enabled symbols (`PULL_SLIP_GUARD_ATR=0.75`). Round-trip cost `XAUUSD=0.38`, `US100=2.0`, `US30=2.0`, `US500=0.8`.
- Liquidity filter ON: `liq_sweep_atr=0.10`, `liq_retake_atr=0.05`, `liq_reclaim_entry=True`, `max_age=3`. `PULL_CONTINUATION_REENTRY=True`, `PULL_REVERSE_ON_FLIP=True`, `PULL_PUMP_ATR=0.5`.
- Entry: M5 pullback in direction of last COMPLETED H1 body. Regime from prior 3–4 M5 bars: `optimistic` (floor waits `wave >= pump_atr*ATR`), `pessimistic` (tiny-profit floor).
- Exit priority: `pump_tip` → `trail` → `signal_flip` → optional `max_hold(0=off)`. Engine exits take precedence over bot profit floor; profit floor never triggers from a loss; `signal_flip` can close at a loss and arms opposite `reason=reversal`; broker stop verified via read-back (`_verify_pull_stop`) because demo API silently ignores `stopLevel` on POST.
- `capital_client.get_rates()` returns BID OHLC + `spread`, naive UTC `time` column, RangeIndex; `bot.py` resamples by `time`. Do not assume a datetime index.

## CLID overseer (authority over the baseline)
- `app/clid_interpreter.py`: `CandleLanguageInterpreter`, completed OHLC only (`index < floor(as_of, timeframe)`), `_resampled_cache` for causal replay, 8 signed factors (`DISPLACEMENT`, `CONVICTION`, `REJECTION_ASYMMETRY`, `FOLLOW_THROUGH`, `STRUCTURAL_LOCATION`, `CONTEXT_ALIGNMENT`, `SEQUENCE_PHASE`, `VOLATILITY_AMPLIFIER`), `revision`, `ambiguity`, `confidence`, `decision_implication`, `data_quality`. Rejection sign = upper-wick pressure weakens upward control; lower-wick weakens downward control.
- `_clid_observe()` (in `_pull_refresh()`) dedupes by completed M5 bar; logs `[CLID {sym}] ... REV= ... AMB=`.
- `_clid_overseer(sym, direction, mode)` (`bot.py:1091`) gates EVERY baseline action:
  - `entry` veto on `impulse_trap` (`disp>0.40 & -0.25<conv<0 & rej>-0.30`), `structural_opposition`, `context_conflict`, `high_conf_opposition`, `reversal_warning`.
  - `early_close` (`clid_early_close`) BEFORE `signal_flip` when aligned `conv<-0.05 & rej<0` — **DISABLED** (`CLID_OVERSEER_EARLY_CLOSE_ENABLED=false`), validated net-negative.
  - `hold` overrides tiny `trail`/profit-floor exits (capped `CLID_OVERSEER_HOLD_MAX_BARS=6`) while aligned `conv>0.05 & rej<0 & disp>0.40 & aligned hyp`; `pump_tip` and `signal_flip` always approved.
  - Fail-closed on missing/stale (>2 bars) reading unless `CLID_OVERSEER_FAIL_OPEN=true`.
  - Veto calls `eng.cancel_entry()` so a rejected pending enter does not repeat on the next tick.
- `_clid_early_entry()` exists but is **DISABLED** (`CLID_OVERSEER_EARLY_ENTRY_ENABLED=false`), validated not net-positive at the strategy's horizon.
- Config (`config.py` + `render.yaml`): `CLID_ENABLED=true`, `CLID_LOG_ENABLED=true`, `CLID_BASE_MINUTES=5`, `CLID_CONTEXT_MINUTES=60`, `CLID_OVERSEER_ENABLED=true`, `CLID_OVERSEER_FAIL_OPEN=false`, `CLID_OVERSEER_EARLY_CLOSE_ENABLED=false`, `CLID_OVERSEER_EARLY_ENTRY_ENABLED=false`, `CLID_OVERSEER_HOLD_MAX_BARS=6`.
- Decisions logged `[CLID OVERSEER {sym}] ...`, exposed in `get_state_summary()["clid"]` and `["clid_overseer"]`. `[CLID]` lines on live Capital.com are still unverified.

## Validation & gotchas
- Full characteristic validation (May 2026 119 trades + Jun 3–9 17 trades = 136, exact live PULL+liquidity, bias-align off): baseline 93.4% WR / PF 0.98 / -0.38R (9 `signal_flip` losses -16.46R). **Only two characteristics are robust in BOTH periods: the full 5-check entry veto (`V_ALL_5_OR`, +7.50R, PF 0.98→2.63, 6/9 flips stopped) and aligned `CONVICTION < -0.05` veto (+4.93R, PF +0.71).** `hold` adds +1.14R / PF 2.37→2.63 on the veto stream and never hurts. Combined veto+hold: 72 trades / 95.8% WR / PF 2.90 / +8.26R.
- Rejected: `early_close` (all variants net-negative: -0.38R→-7.02R, PF 0.98→0.65), `early_entry` (+12-bar PF 0.97 both months), and every individual veto check / factor / confidence / decision / ambiguity / hypothesis filter outside the combined OR veto (each fails in at least one period; `impulse_trap` alone wins only in June, `structural_opposition` only in May).
- Historical XAUUSD causal weeks (2008 M5 readings each): W1 `2026-06-03→06-10` -252.29 (bearish 307 vs bullish 149), W2 `2026-06-10→06-17` +108.93 (bullish 762 vs bearish 284). `MAPPING VIOLATIONS: 0`, `DETERMINISM_SAME_STREAM: True`, `INCREMENTAL_VS_FULL: True`.
- **Backtest look-ahead trap**: `atr.reindex(m5, ffill).shift(1)` lags only ONE M5 bar (peeks current H1). Must shift by one full H1 hour (`atr.shift(1).reindex(m5, ffill)`); honest PF broke even-to-losing, so BASE is a mechanical signal, not a proven edge.
- `PullPrevH1Scalper._max_cache_bars=20000` trims `set_history`; full-year replay must be chunked by day or cache raised. `CandleLanguageInterpreter` caps M1 cache at 12000.
- `Backend/app/api.py` exact exposure of CLID via state summary not confirmed in route code; `get_state_summary()` returns it.
