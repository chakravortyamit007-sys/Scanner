"""
Backtest for the swing scanner (uses the SAME rules as scan.py), NSE Nifty 500.

What it does
  1. Downloads ~5 years of daily data for the Nifty 500 + Nifty 50 index.
  2. Replays every past day: finds breakout signals using scan.py's rules.
  3. Simulates each trade: enter NEXT day's open, stop / 2R target /
     close-below-20DMA / time exit. Costs and gap-skip are included.
  4. Saves backtest_stats.json (read by scan.py) and backtest_trades.csv.

Limits: Yahoo data can have errors, today's Nifty 500 list leaves out stocks that
dropped out (survivorship bias), so treat results as OPTIMISTIC.
For learning/personal use only. Not investment advice.
"""
import json
import sys
from datetime import datetime

import numpy as np
import pandas as pd
import yfinance as yf

import scan
from scan import CFG

# ----------------------------- SETTINGS -----------------------------
PERIOD = "5y"        # history to download
YEARS = 5
MAX_HOLD = 10        # time exit after this many trading days
GAP_SKIP = 0.02      # skip trade if next open is >2% above signal close
COST_PCT = 0.25      # round-trip brokerage + taxes + slippage, in %
MIN_HISTORY = 300    # need this many days per stock
# --------------------------------------------------------------------


def fetch_history(symbols):
    out = {}
    for i in range(0, len(symbols), 100):
        chunk = [s + ".NS" for s in symbols[i:i + 100]]
        print(f"Downloading {i + 1}-{i + len(chunk)} of {len(symbols)}...")
        data = yf.download(
            chunk, period=PERIOD, interval="1d", group_by="ticker",
            auto_adjust=True, progress=False, threads=True,
        )
        for t in chunk:
            try:
                out[t[:-3]] = data[t] if len(chunk) > 1 else data
            except KeyError:
                continue
    return out


def fetch_nifty_history():
    d = yf.download("^NSEI", period=PERIOD, interval="1d", auto_adjust=True, progress=False)
    if isinstance(d.columns, pd.MultiIndex):
        d.columns = d.columns.get_level_values(0)
    return d.dropna(subset=["Close"])


def regime_series(nifty):
    """Same market filter as scan.py, for every past day."""
    c = nifty["Close"]
    s50, s200 = c.rolling(50).mean(), c.rolling(200).mean()
    reg = pd.Series("RISK_OFF", index=c.index, dtype="object")
    reg.loc[c > s200] = "CAUTION"
    reg.loc[(c > s50) & (s50 > s200)] = "RISK_ON"
    reg.loc[s200.isna()] = "NA"
    return reg, c / c.shift(63) - 1


def features(df):
    """Compute every scan.py metric for EVERY day at once (vectorised)."""
    df = df.dropna(subset=["Open", "High", "Low", "Close", "Volume"])
    if len(df) < MIN_HISTORY:
        return None
    o, h, l, c, v = df["Open"], df["High"], df["Low"], df["Close"], df["Volume"]

    a = scan.atr(df)
    rs = scan.rsi(c)
    sma20, sma50, sma200 = c.rolling(20).mean(), c.rolling(50).mean(), c.rolling(200).mean()
    pivot = h.shift(1).rolling(20).max()
    low20 = l.shift(1).rolling(20).min()
    vol20 = v.shift(1).rolling(20).mean()
    vol10 = v.shift(1).rolling(10).mean()
    vol50 = v.shift(1).rolling(50).mean()
    high52 = h.rolling(252, min_periods=200).max()
    day_range = h - l
    low10 = l.rolling(10).min()

    stop = np.maximum(c - CFG["atr_mult"] * a, low10)
    stop = stop.where(stop < c, c - CFG["atr_mult"] * a)
    risk = c - stop
    risk_pct = risk / c * 100

    value_cr = (c * v).rolling(20).mean() / 1e7
    ext_pct = (c / pivot - 1) * 100
    base_depth = (pivot - low20) / pivot * 100
    vol_ratio = v / vol20
    vol_dry = vol10 / vol50
    close_strength = ((c - l) / day_range).where(day_range > 0, 0.0)
    range_atr = day_range / a
    ext_sma20_atr = (c - sma20) / a
    ret63 = c / c.shift(63) - 1
    ret126 = c / c.shift(126) - 1

    liquid = value_cr >= CFG["min_value_cr"]
    trend = ((c > sma20) & (sma20 > sma50) & (sma50 > sma200)
             & (sma50 > sma50.shift(20)) & (sma200 > sma200.shift(20)))
    near_high = c >= CFG["near_high"] * high52
    tight = base_depth <= CFG["max_base_depth"]
    brk = (c > pivot) & (ext_pct <= CFG["max_ext_pct"])
    volg = vol_ratio >= CFG["vol_mult"]
    candle = (close_strength >= CFG["min_close_strength"]) & (range_atr <= CFG["max_range_atr"])
    heat = (rs.between(CFG["rsi_min"], CFG["rsi_max"])
            & (ext_sma20_atr <= CFG["max_ext_sma20_atr"]))
    risk_ok = risk_pct.between(CFG["min_risk_pct"], CFG["max_risk_pct"])
    pre = liquid & trend & near_high & tight & brk & volg & candle & heat & risk_ok

    valid = (liquid & sma200.notna() & high52.notna() & pivot.notna()
             & (a > 0) & (vol50 > 0) & ret126.notna())
    rs_raw = (0.5 * ret63 + 0.5 * ret126).where(valid)

    return pd.DataFrame({
        "open": o, "high": h, "low": l, "close": c, "sma20": sma20,
        "risk": risk, "pre": pre, "rs_raw": rs_raw, "ret63": ret63,
        "vol_ratio": vol_ratio, "vol_dry": vol_dry, "close_strength": close_strength,
        "high52": high52, "base_depth": base_depth,
    })


def simulate(sym, f, idx, reg_vals, score_vals):
    """Walk forward from each signal and record the trade outcome."""
    O, H, L, C = (f[k].to_numpy() for k in ["open", "high", "low", "close"])
    S20, R = f["sma20"].to_numpy(), f["risk"].to_numpy()
    dates = f.index
    n = len(f)
    trades = []
    busy_until = -1

    for i in idx:
        if i < busy_until or i + 1 >= n:
            continue
        entry = O[i + 1]
        risk = R[i]
        if not (np.isfinite(entry) and np.isfinite(risk) and risk > 0):
            continue
        if entry / C[i] - 1 > GAP_SKIP:
            continue                      # gapped up too much: skip
        stop = entry - risk               # stop re-based on the REAL entry
        target = entry + CFG["rr"] * risk
        if entry <= stop:
            continue

        last = min(i + MAX_HOLD, n - 1)
        exit_px = reason = d_exit = None
        for d in range(i + 1, last + 1):
            if L[d] <= stop:              # stop first if both hit the same day (conservative)
                exit_px, reason, d_exit = min(stop, O[d]), "stop", d
                break
            if H[d] >= target:
                exit_px, reason, d_exit = max(target, O[d]), "target", d
                break
            if d > i + 1 and C[d] < S20[d]:
                exit_px, reason, d_exit = C[d], "trail", d
                break
        if d_exit is None:
            if i + MAX_HOLD > n - 1:
                continue                  # trade still open at end of data
            exit_px, reason, d_exit = C[last], "time", last

        cost = entry * COST_PCT / 100
        trades.append({
            "symbol": sym,
            "signal_date": dates[i].strftime("%Y-%m-%d"),
            "entry_date": dates[i + 1].strftime("%Y-%m-%d"),
            "exit_date": dates[d_exit].strftime("%Y-%m-%d"),
            "entry": round(entry, 2), "exit": round(exit_px, 2),
            "reason": reason, "days": int(d_exit - i),
            "pnl_pct": round((exit_px / entry - 1) * 100 - COST_PCT, 2),
            "r": round((exit_px - entry - cost) / risk, 2),
            "regime": reg_vals[i], "score": round(float(score_vals[i]), 1),
        })
        busy_until = d_exit
    return trades


def run_backtest(feats, regime, nifty_ret63):
    rs_wide = pd.concat({s: f["rs_raw"] for s, f in feats.items()}, axis=1)
    rank = rs_wide.rank(axis=1, pct=True) * 100
    all_trades = []

    for sym, f in feats.items():
        rr = rank[sym].reindex(f.index)
        reg = regime.reindex(f.index, method="ffill")
        nret = nifty_ret63.reindex(f.index, method="ffill")
        ok = f["pre"] & (rr >= CFG["rs_min_rank"]) & (f["ret63"] > nret)
        if not ok.any():
            continue
        score = (
            (rr.clip(70, 100) - 70) / 30 * 20
            + f["vol_ratio"].clip(upper=3.5) / 3.5 * 25
            + f["close_strength"] * 15
            + np.where(f["vol_dry"] <= 0.8, 15, np.where(f["vol_dry"] <= 1.0, 8, 0))
            + ((f["close"] / f["high52"] - 0.95) / 0.05).clip(0, 1) * 15
            + np.where(f["base_depth"] <= 10, 10, 0)
        )
        sig = ok & ((reg == "RISK_ON")
                    | ((reg == "CAUTION") & (score >= CFG["grade_a_score"])))
        idx = np.flatnonzero(sig.to_numpy())
        if len(idx):
            all_trades += simulate(sym, f, idx, reg.to_numpy(), score.to_numpy())

    return pd.DataFrame(all_trades)


def stats(t):
    if t is None or len(t) == 0:
        return {"n": 0}
    wins, losses = t[t["pnl_pct"] > 0], t[t["pnl_pct"] <= 0]
    gross_win, gross_loss = wins["pnl_pct"].sum(), -losses["pnl_pct"].sum()
    ts = t.sort_values("exit_date")
    streak = worst = 0
    for x in ts["pnl_pct"]:
        streak = streak + 1 if x <= 0 else 0
        worst = max(worst, streak)
    cum = ts["r"].cumsum()
    return {
        "n": int(len(t)),
        "win_rate": round(len(wins) / len(t) * 100, 1),
        "avg_win": round(float(wins["pnl_pct"].mean()), 2) if len(wins) else 0.0,
        "avg_loss": round(float(losses["pnl_pct"].mean()), 2) if len(losses) else 0.0,
        "avg_pct": round(float(t["pnl_pct"].mean()), 2),
        "expectancy_R": round(float(t["r"].mean()), 2),
        "profit_factor": round(gross_win / gross_loss, 2) if gross_loss > 0 else None,
        "max_losing_streak": int(worst),
        "max_drawdown_R": round(float((cum.cummax() - cum).max()), 1),
        "avg_days": round(float(t["days"].mean()), 1),
    }


def verdict(o):
    if o.get("n", 0) < 50:
        return "Too few trades to judge (need 50+)."
    pf = o.get("profit_factor") or 0
    if o["expectancy_R"] > 0.1 and pf > 1.2:
        return "Edge looks positive after costs (still optimistic: survivorship bias)."
    if o["expectancy_R"] > 0:
        return "Marginal edge. Be careful, test more."
    return "No edge after costs. Do NOT trade these rules as they are."


def build_stats(trades, last_date):
    t = trades.copy()
    t["entry_dt"] = pd.to_datetime(t["entry_date"])
    recent = t[t["entry_dt"] >= pd.Timestamp(last_date) - pd.Timedelta(days=365)]
    by_year = {str(y): stats(g) for y, g in t.groupby(t["entry_dt"].dt.year)}
    by_regime = {r: stats(g) for r, g in t.groupby("regime")}
    reasons = (t["reason"].value_counts(normalize=True) * 100).round(1).to_dict()
    overall = stats(t)
    return {
        "generated": datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC"),
        "years": YEARS,
        "settings": {"max_hold_days": MAX_HOLD, "cost_pct": COST_PCT,
                     "gap_skip_pct": GAP_SKIP * 100, "rr": CFG["rr"]},
        "overall": overall,
        "recent_12m": stats(recent),
        "by_regime": by_regime,
        "by_year": by_year,
        "exit_reasons_pct": reasons,
        "verdict": verdict(overall),
    }


def summary_text(s):
    o, r = s["overall"], s["recent_12m"]
    lines = [f"Backtest ({s['years']}y, {o['n']} trades)",
             f"Win rate {o['win_rate']}% | Avg {o['avg_pct']:+.2f}%/trade | "
             f"Expectancy {o['expectancy_R']:+.2f}R | PF {o['profit_factor']}",
             f"Avg win {o['avg_win']:+.1f}% / avg loss {o['avg_loss']:+.1f}% | "
             f"Worst streak {o['max_losing_streak']} | Max drawdown {o['max_drawdown_R']}R"]
    if r.get("n"):
        lines.append(f"Last 12m: {r['n']} trades, win {r['win_rate']}%, "
                     f"expectancy {r['expectancy_R']:+.2f}R")
    lines += [s["verdict"], "Costs included. Optimistic: survivorship bias."]
    return "\n".join(lines)


def main():
    symbols = scan.load_symbols()
    data = fetch_history(symbols)
    nifty = fetch_nifty_history()
    regime, nifty_ret63 = regime_series(nifty)

    feats = {}
    for sym, df in data.items():
        try:
            f = features(df)
            if f is not None:
                feats[sym] = f
        except Exception as e:
            print(f"{sym}: {e}")
    if not feats:
        sys.exit("No usable data fetched.")
    print(f"Backtesting {len(feats)} stocks...")

    trades = run_backtest(feats, regime, nifty_ret63)
    if trades.empty:
        print("No trades found with the current rules.")
        with open("backtest_stats.json", "w") as fp:
            json.dump({"generated": datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC"),
                       "years": YEARS, "overall": {"n": 0},
                       "verdict": "No trades found."}, fp, indent=2)
        return

    trades.sort_values("entry_date").to_csv("backtest_trades.csv", index=False)
    s = build_stats(trades, nifty.index[-1])
    with open("backtest_stats.json", "w") as fp:
        json.dump(s, fp, indent=2)

    text = summary_text(s)
    print("\n" + text)
    scan.send_telegram(text)


if __name__ == "__main__":
    main()
