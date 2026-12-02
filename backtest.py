"""NSE Nifty 500 swing-breakout backtest.

Uses the breakout rules and CFG from scan.py, then simulates a cash-funded
portfolio with risk-based position sizing. Outputs:
  - backtest_stats.json       summary and portfolio statistics
  - backtest_trades.csv       all strategy trades (including portfolio skips)
  - backtest_equity.csv       daily marked-to-market portfolio equity

Important limitations:
  - Yahoo Finance data and today's Nifty 500 constituents can contain errors
    and create survivorship/look-ahead-universe bias.
  - Results are a research simulation, not a prediction or investment advice.
  - The default 0.25% round-trip cost is an estimate; actual costs vary.
"""

import json
import math
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import yfinance as yf

import scan
from scan import CFG

# ----------------------------- SETTINGS -----------------------------
PERIOD = "5y"
YEARS = 5
MAX_HOLD = 10                 # trading sessions after entry
GAP_SKIP = 0.02               # skip if next open > 2% above signal close
COST_PCT = 0.25               # estimated total round-trip costs, percent
MIN_HISTORY = 300

INITIAL_CAPITAL = 1_000_000   # ₹10 lakh
RISK_PER_TRADE_PCT = 1.0      # risk budget as % of current portfolio equity
MAX_POSITIONS = 5
MAX_ALLOCATION_PCT = 20.0     # max capital allocated to one position
# --------------------------------------------------------------------


def _normalise_yf_frame(frame):
    """Flatten yfinance's occasional one-ticker MultiIndex columns."""
    if isinstance(frame.columns, pd.MultiIndex):
        # yfinance can return (Price, Ticker) or (Ticker, Price).
        if "Close" in frame.columns.get_level_values(0):
            frame.columns = frame.columns.get_level_values(0)
        elif "Close" in frame.columns.get_level_values(-1):
            frame.columns = frame.columns.get_level_values(-1)
    return frame


def fetch_history(symbols):
    out = {}
    for i in range(0, len(symbols), 80):
        chunk = [str(s).strip() + ".NS" for s in symbols[i:i + 80]]
        print(f"Downloading stocks {i + 1}-{i + len(chunk)} of {len(symbols)}...")
        try:
            data = yf.download(
                chunk, period=PERIOD, interval="1d", group_by="ticker",
                auto_adjust=True, progress=False, threads=True,
            )
        except Exception as exc:
            print(f"Download batch failed: {exc}")
            continue

        for ticker in chunk:
            symbol = ticker[:-3]
            try:
                if len(chunk) == 1:
                    frame = data.copy()
                elif isinstance(data.columns, pd.MultiIndex) and ticker in data.columns.get_level_values(0):
                    frame = data[ticker].copy()
                elif isinstance(data.columns, pd.MultiIndex) and ticker in data.columns.get_level_values(-1):
                    frame = data.xs(ticker, axis=1, level=-1).copy()
                else:
                    continue
                frame = _normalise_yf_frame(frame)
                needed = ["Open", "High", "Low", "Close", "Volume"]
                if all(col in frame.columns for col in needed):
                    frame = frame[needed].dropna(subset=needed)
                    if not frame.empty:
                        frame.index = pd.to_datetime(frame.index).tz_localize(None)
                        out[symbol] = frame.sort_index()
            except Exception as exc:
                print(f"{symbol}: could not parse data ({exc})")
    return out


def fetch_nifty_history():
    data = yf.download("^NSEI", period=PERIOD, interval="1d", auto_adjust=True, progress=False)
    data = _normalise_yf_frame(data)
    if "Close" not in data.columns:
        raise RuntimeError("Could not download Nifty 50 index history from Yahoo Finance.")
    data = data.dropna(subset=["Close"]).copy()
    data.index = pd.to_datetime(data.index).tz_localize(None)
    return data.sort_index()


def regime_series(nifty):
    close = nifty["Close"]
    sma50 = close.rolling(50).mean()
    sma200 = close.rolling(200).mean()
    regime = pd.Series("RISK_OFF", index=close.index, dtype="object")
    regime.loc[close > sma200] = "CAUTION"
    regime.loc[(close > sma50) & (sma50 > sma200)] = "RISK_ON"
    regime.loc[sma200.isna()] = "NA"
    return regime, close / close.shift(63) - 1


def features(df):
    """Calculate scanner metrics for each historical session without future data."""
    df = df.dropna(subset=["Open", "High", "Low", "Close", "Volume"]).copy()
    if len(df) < MIN_HISTORY:
        return None

    o, h, low, close, volume = (df[k] for k in ["Open", "High", "Low", "Close", "Volume"])
    atr = scan.atr(df)
    rsi = scan.rsi(close)
    sma20 = close.rolling(20).mean()
    sma50 = close.rolling(50).mean()
    sma200 = close.rolling(200).mean()
    pivot = h.shift(1).rolling(20).max()
    low20 = low.shift(1).rolling(20).min()
    vol20 = volume.shift(1).rolling(20).mean()
    vol10 = volume.shift(1).rolling(10).mean()
    vol50 = volume.shift(1).rolling(50).mean()
    high52 = h.rolling(252, min_periods=200).max()
    day_range = h - low
    low10 = low.rolling(10).min()

    stop_at_signal = np.maximum(close - CFG["atr_mult"] * atr, low10)
    stop_at_signal = stop_at_signal.where(stop_at_signal < close, close - CFG["atr_mult"] * atr)
    risk = close - stop_at_signal
    risk_pct = risk / close * 100

    value_cr = (close * volume).rolling(20).mean() / 1e7
    ext_pct = (close / pivot - 1) * 100
    base_depth = (pivot - low20) / pivot * 100
    vol_ratio = volume / vol20
    vol_dry = vol10 / vol50
    close_strength = ((close - low) / day_range).where(day_range > 0, 0.0)
    range_atr = day_range / atr
    ext_sma20_atr = (close - sma20) / atr
    ret63 = close / close.shift(63) - 1
    ret126 = close / close.shift(126) - 1

    liquid = value_cr >= CFG["min_value_cr"]
    trend = ((close > sma20) & (sma20 > sma50) & (sma50 > sma200)
             & (sma50 > sma50.shift(20)) & (sma200 > sma200.shift(20)))
    near_high = close >= CFG["near_high"] * high52
    tight = base_depth <= CFG["max_base_depth"]
    breakout = (close > pivot) & (ext_pct <= CFG["max_ext_pct"])
    volume_gate = vol_ratio >= CFG["vol_mult"]
    candle = (close_strength >= CFG["min_close_strength"]) & (range_atr <= CFG["max_range_atr"])
    heat = rsi.between(CFG["rsi_min"], CFG["rsi_max"]) & (ext_sma20_atr <= CFG["max_ext_sma20_atr"])
    risk_gate = risk_pct.between(CFG["min_risk_pct"], CFG["max_risk_pct"])
    pre = liquid & trend & near_high & tight & breakout & volume_gate & candle & heat & risk_gate

    valid = (liquid & sma200.notna() & high52.notna() & pivot.notna()
             & (atr > 0) & (vol50 > 0) & ret126.notna())
    rs_raw = (0.5 * ret63 + 0.5 * ret126).where(valid)

    return pd.DataFrame({
        "open": o, "high": h, "low": low, "close": close,
        "sma20": sma20, "risk": risk, "pre": pre.fillna(False),
        "rs_raw": rs_raw, "ret63": ret63, "vol_ratio": vol_ratio,
        "vol_dry": vol_dry, "close_strength": close_strength,
        "high52": high52, "base_depth": base_depth,
    }).replace([np.inf, -np.inf], np.nan)


def calculate_score(f, rank):
    return (
        (rank.clip(70, 100) - 70) / 30 * 20
        + f["vol_ratio"].clip(upper=3.5) / 3.5 * 25
        + f["close_strength"] * 15
        + np.where(f["vol_dry"] <= 0.8, 15, np.where(f["vol_dry"] <= 1.0, 8, 0))
        + ((f["close"] / f["high52"] - 0.95) / 0.05).clip(0, 1) * 15
        + np.where(f["base_depth"] <= 10, 10, 0)
    )


def simulate_symbol_trades(symbol, f, signal_indices, regimes, scores):
    """Generate independent trade outcomes; portfolio constraints are applied later."""
    opens, highs, lows, closes = (f[k].to_numpy(dtype=float) for k in ["open", "high", "low", "close"])
    sma20 = f["sma20"].to_numpy(dtype=float)
    risks = f["risk"].to_numpy(dtype=float)
    dates = f.index
    trades = []
    busy_until = -1

    for i in signal_indices:
        if i <= busy_until or i + 1 >= len(f):
            continue
        entry = opens[i + 1]
        risk_per_share = risks[i]
        signal_close = closes[i]
        if not (np.isfinite(entry) and np.isfinite(risk_per_share)
                and np.isfinite(signal_close) and risk_per_share > 0 and entry > 0):
            continue
        if entry / signal_close - 1 > GAP_SKIP:
            continue

        # Keep the signal-day rupee risk distance; entry is next day's open.
        stop = entry - risk_per_share
        target = entry + CFG["rr"] * risk_per_share
        last = min(i + MAX_HOLD, len(f) - 1)
        exit_price = None
        exit_reason = None
        exit_index = None

        for d in range(i + 1, last + 1):
            # Conservative assumption: if stop and target both trade intraday,
            # assume stop was hit first. Gaps through stop fill at the open.
            if lows[d] <= stop:
                exit_price = min(stop, opens[d])
                exit_reason, exit_index = "stop", d
                break
            if highs[d] >= target:
                exit_price = max(target, opens[d])
                exit_reason, exit_index = "target", d
                break
            if d > i + 1 and np.isfinite(sma20[d]) and closes[d] < sma20[d]:
                exit_price = closes[d]
                exit_reason, exit_index = "below_20dma", d
                break

        if exit_index is None:
            if i + MAX_HOLD >= len(f):
                continue  # exclude unfinished trades at the end of the data
            exit_index = last
            exit_price = closes[last]
            exit_reason = "time"

        net_pnl_pct = ((exit_price / entry) - 1) * 100 - COST_PCT
        trades.append({
            "symbol": symbol,
            "signal_date": dates[i].strftime("%Y-%m-%d"),
            "entry_date": dates[i + 1].strftime("%Y-%m-%d"),
            "exit_date": dates[exit_index].strftime("%Y-%m-%d"),
            "entry": round(float(entry), 4),
            "exit": round(float(exit_price), 4),
            "stop": round(float(stop), 4),
            "target": round(float(target), 4),
            "risk_per_share": round(float(risk_per_share), 4),
            "reason": exit_reason,
            "days": int(exit_index - i),
            "pnl_pct": round(float(net_pnl_pct), 4),
            "r_multiple": round(float((exit_price - entry - entry * COST_PCT / 100) / risk_per_share), 4),
            "regime": str(regimes[i]),
            "score": round(float(scores[i]), 2) if np.isfinite(scores[i]) else 0.0,
            "portfolio_status": "NOT_SIMULATED",
        })
        busy_until = exit_index
    return trades


def generate_all_trades(feats, regime, nifty_ret63):
    """Create date-by-date cross-sectional RS ranks and trade candidates."""
    rs_wide = pd.concat({symbol: frame["rs_raw"] for symbol, frame in feats.items()}, axis=1)
    rank_wide = rs_wide.rank(axis=1, pct=True) * 100
    all_trades = []

    for symbol, frame in feats.items():
        rank = rank_wide[symbol].reindex(frame.index)
        market_regime = regime.reindex(frame.index, method="ffill")
        nifty_return = nifty_ret63.reindex(frame.index, method="ffill")
        score = calculate_score(frame, rank)
        valid = frame["pre"] & (rank >= CFG["rs_min_rank"]) & (frame["ret63"] > nifty_return)
        signals = valid & (
            (market_regime == "RISK_ON")
            | ((market_regime == "CAUTION") & (score >= CFG["grade_a_score"]))
        )
        indices = np.flatnonzero(signals.fillna(False).to_numpy())
        if len(indices):
            all_trades.extend(simulate_symbol_trades(
                symbol, frame, indices, market_regime.to_numpy(), score.to_numpy()
            ))

    if not all_trades:
        return pd.DataFrame()
    return pd.DataFrame(all_trades).sort_values(["entry_date", "score"], ascending=[True, False]).reset_index(drop=True)


def simulate_portfolio(trades, feats):
    """Cash-funded portfolio simulation with risk sizing and daily mark-to-market."""
    if trades.empty:
        return pd.DataFrame(), pd.DataFrame(), trades

    candidates = trades.copy()
    candidates["entry_dt"] = pd.to_datetime(candidates["entry_date"])
    candidates["exit_dt"] = pd.to_datetime(candidates["exit_date"])
    candidates = candidates.sort_values(["entry_dt", "score"], ascending=[True, False])
    calendar = sorted(set().union(*[set(frame.index) for frame in feats.values()]))
    by_entry = {d: group.to_dict("records") for d, group in candidates.groupby("entry_dt")}

    cash = float(INITIAL_CAPITAL)
    open_positions = []
    executed = []
    equity_rows = []
    cost_fraction = (COST_PCT / 100) / 2.0  # half estimated cost on entry and exit

    for date in calendar:
        # Entries happen at the open. Exits on today's close are not yet free cash.
        todays = by_entry.get(date, [])
        for trade in todays:
            if len(open_positions) >= MAX_POSITIONS:
                trade["portfolio_status"] = "SKIPPED_MAX_POSITIONS"
                executed.append(trade)
                continue
            entry = float(trade["entry"])
            risk_share = float(trade["risk_per_share"])
            if entry <= 0 or risk_share <= 0 or cash <= 0:
                trade["portfolio_status"] = "SKIPPED_INVALID_OR_NO_CASH"
                executed.append(trade)
                continue

            # Mark-to-market equity at the prior session close.
            market_value = 0.0
            for pos in open_positions:
                # Use the last completed session's mark, never today's close
                # to size a position that is entered at today's open.
                market_value += pos["qty"] * pos["last_mark"]
            equity_now = cash + market_value
            risk_budget = equity_now * RISK_PER_TRADE_PCT / 100
            allocation_cap = equity_now * MAX_ALLOCATION_PCT / 100
            qty_by_risk = math.floor(risk_budget / risk_share)
            qty_by_allocation = math.floor(allocation_cap / entry)
            qty_by_cash = math.floor(cash / (entry * (1 + cost_fraction)))
            qty = max(0, min(qty_by_risk, qty_by_allocation, qty_by_cash))
            if qty < 1:
                trade["portfolio_status"] = "SKIPPED_SIZE_TOO_SMALL"
                executed.append(trade)
                continue

            entry_value = qty * entry
            entry_cost = entry_value * cost_fraction
            cash -= entry_value + entry_cost
            position = {
                "symbol": trade["symbol"], "qty": qty, "entry": entry,
                "entry_value": entry_value, "entry_cost": entry_cost,
                "exit_dt": trade["exit_dt"], "exit": float(trade["exit"]),
                "pnl_pct": float(trade["pnl_pct"]), "last_mark": entry, "trade": trade,
            }
            open_positions.append(position)
            trade["portfolio_status"] = "EXECUTED"
            trade["quantity"] = int(qty)
            trade["position_value"] = round(entry_value, 2)
            trade["risk_budget_rupees"] = round(risk_budget, 2)
            executed.append(trade)

        # Close positions at their simulated exit price on the exit date.
        remaining = []
        for pos in open_positions:
            if pos["exit_dt"] == date:
                exit_value = pos["qty"] * pos["exit"]
                exit_cost = exit_value * cost_fraction
                cash += exit_value - exit_cost
            else:
                remaining.append(pos)
        open_positions = remaining

        # Daily mark-to-market equity (cash + current market value of open positions).
        market_value = 0.0
        for pos in open_positions:
            frame = feats.get(pos["symbol"])
            if frame is not None and date in frame.index:
                pos["last_mark"] = float(frame.at[date, "close"])
            market_value += pos["qty"] * pos["last_mark"]
        equity_rows.append({
            "date": date.strftime("%Y-%m-%d"),
            "cash": round(cash, 2),
            "open_positions": len(open_positions),
            "market_value": round(market_value, 2),
            "equity": round(cash + market_value, 2),
        })

    # Any positions remaining at the end are marked to market but not counted as closed.
    equity = pd.DataFrame(equity_rows)
    result = pd.DataFrame(executed)
    if not result.empty:
        result = result.drop(columns=["entry_dt", "exit_dt"], errors="ignore")
    return result, equity, trades


def trade_stats(frame, pnl_col="pnl_pct"):
    if frame is None or frame.empty:
        return {"trades": 0}
    pnl = pd.to_numeric(frame[pnl_col], errors="coerce").dropna()
    wins = pnl[pnl > 0]
    losses = pnl[pnl <= 0]
    gross_profit = float(wins.sum())
    gross_loss = float(-losses.sum())
    return {
        "trades": int(len(pnl)),
        "win_rate_pct": round(float((pnl > 0).mean() * 100), 2),
        "average_trade_pct": round(float(pnl.mean()), 3),
        "average_win_pct": round(float(wins.mean()), 3) if len(wins) else 0.0,
        "average_loss_pct": round(float(losses.mean()), 3) if len(losses) else 0.0,
        "profit_factor": round(gross_profit / gross_loss, 3) if gross_loss > 0 else None,
        "expectancy_R": round(float(frame["r_multiple"].mean()), 3) if "r_multiple" in frame else None,
    }


def equity_stats(equity):
    if equity is None or equity.empty:
        return {"initial_capital": INITIAL_CAPITAL, "final_equity": INITIAL_CAPITAL}
    values = equity["equity"].astype(float)
    peaks = values.cummax().clip(lower=INITIAL_CAPITAL)
    drawdown = (values / peaks - 1) * 100
    final_value = float(values.iloc[-1])
    return {
        "initial_capital": INITIAL_CAPITAL,
        "final_equity": round(final_value, 2),
        "net_profit_rupees": round(final_value - INITIAL_CAPITAL, 2),
        "return_pct": round((final_value / INITIAL_CAPITAL - 1) * 100, 2),
        "max_drawdown_pct": round(float(drawdown.min()), 2),
        "max_drawdown_rupees": round(float((peaks - values).max()), 2),
        "max_positions": MAX_POSITIONS,
        "risk_per_trade_pct": RISK_PER_TRADE_PCT,
        "max_allocation_per_position_pct": MAX_ALLOCATION_PCT,
    }


def build_stats(all_trades, portfolio_trades, equity, last_date):
    executed = portfolio_trades[portfolio_trades["portfolio_status"] == "EXECUTED"].copy() if not portfolio_trades.empty else pd.DataFrame()
    last_dt = pd.Timestamp(last_date)
    cutoff = last_dt - pd.Timedelta(days=365)
    recent = executed[pd.to_datetime(executed["entry_date"]) >= cutoff] if not executed.empty else executed

    by_year = {}
    by_regime = {}
    if not executed.empty:
        executed["entry_year"] = pd.to_datetime(executed["entry_date"]).dt.year
        by_year = {str(int(year)): trade_stats(group) for year, group in executed.groupby("entry_year")}
        by_regime = {str(reg): trade_stats(group) for reg, group in executed.groupby("regime")}

    skipped = {}
    if not portfolio_trades.empty:
        skipped = portfolio_trades["portfolio_status"].value_counts().to_dict()

    return {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "data_period": PERIOD,
        "years_requested": YEARS,
        "strategy": {
            "max_hold_trading_days": MAX_HOLD,
            "gap_skip_pct": GAP_SKIP * 100,
            "round_trip_cost_estimate_pct": COST_PCT,
            "reward_risk_target": CFG["rr"],
            "entry": "Next trading session open",
            "same_day_stop_and_target": "Stop assumed first",
        },
        "portfolio": equity_stats(equity),
        "all_independent_signals": trade_stats(all_trades),
        "executed_portfolio_trades": trade_stats(executed),
        "last_12_months_executed": trade_stats(recent),
        "executed_by_year": by_year,
        "executed_by_market_regime": by_regime,
        "portfolio_trade_status_counts": skipped,
        "data_warnings": [
            "Current Nifty 500 membership creates survivorship bias.",
            "Yahoo Finance data quality and corporate-action adjustments may be imperfect.",
            "Transaction costs are estimates and may differ from actual broker charges.",
            "Daily OHLC cannot reveal the exact intraday order of stop and target; stop-first is assumed.",
            "Portfolio equity is marked using daily closes; open trades at the final date remain marked, not closed.",
        ],
    }


def main():
    print("Loading current Nifty 500 symbols...")
    symbols = scan.load_symbols()
    if not symbols:
        sys.exit("No symbols returned by scan.load_symbols().")

    data = fetch_history(symbols)
    nifty = fetch_nifty_history()
    if len(nifty) < 220:
        sys.exit("Not enough Nifty history to calculate the 200-day market regime.")
    regime, nifty_ret63 = regime_series(nifty)

    feats = {}
    for symbol, frame in data.items():
        try:
            feature_frame = features(frame)
            if feature_frame is not None and not feature_frame.empty:
                feats[symbol] = feature_frame
        except Exception as exc:
            print(f"Feature calculation failed for {symbol}: {exc}")

    if not feats:
        sys.exit("No usable stock history fetched. Check Yahoo Finance/network limits.")

    print(f"Fetched usable history for {len(feats)} stocks. Generating historical signals...")
    all_trades = generate_all_trades(feats, regime, nifty_ret63)
    if all_trades.empty:
        print("No trades found with current scanner rules.")
        with open("backtest_stats.json", "w", encoding="utf-8") as fp:
            json.dump({"overall": {"trades": 0}, "verdict": "No trades found."}, fp, indent=2)
        all_trades.to_csv("backtest_trades.csv", index=False)
        return

    portfolio_trades, equity, _ = simulate_portfolio(all_trades, feats)
    portfolio_trades.to_csv("backtest_trades.csv", index=False)
    equity.to_csv("backtest_equity.csv", index=False)
    report = build_stats(all_trades, portfolio_trades, equity, nifty.index[-1])

    executed = report["executed_portfolio_trades"]
    pf = executed.get("profit_factor")
    expectancy = executed.get("expectancy_R")
    if executed.get("trades", 0) < 50:
        verdict = "Too few executed portfolio trades for a reliable conclusion (target 50+)."
    elif expectancy is not None and expectancy > 0.1 and pf is not None and pf > 1.2:
        verdict = "Promising historical result after estimated costs; validate out-of-sample before live use."
    elif expectancy is not None and expectancy > 0:
        verdict = "Marginal historical edge; do not assume it will persist."
    else:
        verdict = "No positive historical edge in this test; do not trade these rules without revision."
    report["verdict"] = verdict

    with open("backtest_stats.json", "w", encoding="utf-8") as fp:
        json.dump(report, fp, indent=2, allow_nan=False)

    portfolio = report["portfolio"]
    summary = (
        f"NSE Swing Backtest ({PERIOD})\n"
        f"Executed trades: {executed.get('trades', 0)} | "
        f"Win rate: {executed.get('win_rate_pct', 0)}% | "
        f"Profit factor: {executed.get('profit_factor')}\n"
        f"Capital: ₹{portfolio['initial_capital']:,.0f} | "
        f"Final equity: ₹{portfolio['final_equity']:,.0f} | "
        f"Return: {portfolio.get('return_pct', 0)}%\n"
        f"Max drawdown: {portfolio.get('max_drawdown_pct', 0)}% | "
        f"Expectancy: {executed.get('expectancy_R')}R\n"
        f"Verdict: {verdict}\n"
        "Research simulation only; survivorship bias and data limitations apply."
    )
    print("\n" + summary)
    scan.send_telegram(summary)


if __name__ == "__main__":
    main()
