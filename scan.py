"""
Swing-trade scanner v2 for NSE (Nifty 500) - stricter rules.

Two lists are produced after market close:
  1) CONFIRMED BREAKOUTS  - stocks that broke out today with quality filters
  2) WATCHLIST            - tight setups just below the pivot (not broken out yet)

Also checks overall market health (Nifty) because most breakouts fail in weak markets.
For learning/personal use only. Not investment advice.
"""
import io
import os
import sys

import numpy as np
import pandas as pd
import requests
import yfinance as yf

NIFTY500_URL = "https://archives.nseindia.com/content/indices/ind_nifty500list.csv"
HEADERS = {"User-Agent": "Mozilla/5.0"}

# ------------------------- TUNE THESE RULES -------------------------
CFG = {
    # liquidity
    "min_value_cr": 10,          # avg daily traded value >= Rs 10 crore
    # relative strength (vs whole universe and vs Nifty)
    "rs_min_rank": 70,           # stock must be in top 30% by 3m/6m return
    # location
    "near_high": 0.95,           # within 5% of 52-week high
    "max_base_depth": 15.0,      # last 20-day range (pivot to low) <= 15% = tight base
    # breakout quality
    "max_ext_pct": 4.0,          # close at most 4% above pivot (don't chase)
    "vol_mult": 1.8,             # breakout-day volume >= 1.8x 20-day average
    "min_close_strength": 0.70,  # close in top 30% of the day's range
    "max_range_atr": 2.5,        # breakout candle not wider than 2.5 ATR (no exhaustion)
    "max_ext_sma20_atr": 3.0,    # not stretched more than 3 ATR above 20-day average
    "rsi_min": 58,
    "rsi_max": 75,
    # risk
    "atr_mult": 2.0,             # stop = close - 2 ATR (or 10-day low if tighter)
    "min_risk_pct": 2.0,         # skip if stop is too tight (noise)
    "max_risk_pct": 8.0,         # skip if stop is too far
    "rr": 2.0,                   # target = 2 x risk
    # watchlist (setup forming, not yet broken out)
    "watch_below_pivot": 0.97,   # close within 3% below pivot
    "watch_dry_max": 0.9,        # last-10-day volume <= 0.9x 50-day average (volume dry-up)
    "watch_rsi_min": 50,
    "watch_rsi_max": 70,
    # output
    "grade_a_score": 70,         # A grade if score >= this
    "top_n": 8,
    "watch_n": 8,
}
# --------------------------------------------------------------------


def load_symbols():
    try:
        r = requests.get(NIFTY500_URL, headers=HEADERS, timeout=30)
        r.raise_for_status()
        df = pd.read_csv(io.StringIO(r.text))
        return df["Symbol"].dropna().astype(str).str.strip().tolist()
    except Exception as e:
        print("Could not fetch Nifty 500 list:", e)
        if os.path.exists("symbols.txt"):
            with open("symbols.txt") as f:
                return [s.strip() for s in f if s.strip()]
        sys.exit("No symbol list available. Add a symbols.txt (one NSE symbol per line).")


def fetch(symbols):
    out = {}
    for i in range(0, len(symbols), 100):
        chunk = [s + ".NS" for s in symbols[i:i + 100]]
        data = yf.download(
            chunk, period="2y", interval="1d", group_by="ticker",
            auto_adjust=True, progress=False, threads=True,
        )
        for t in chunk:
            try:
                out[t[:-3]] = data[t] if len(chunk) > 1 else data
            except KeyError:
                continue
    return out


def fetch_nifty():
    d = yf.download("^NSEI", period="2y", interval="1d", auto_adjust=True, progress=False)
    if isinstance(d.columns, pd.MultiIndex):
        d.columns = d.columns.get_level_values(0)
    return d.dropna(subset=["Close"])


def rsi(close, n=14):
    delta = close.diff()
    up = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    down = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / down)


def atr(df, n=14):
    prev_close = df["Close"].shift(1)
    tr = pd.concat(
        [df["High"] - df["Low"],
         (df["High"] - prev_close).abs(),
         (df["Low"] - prev_close).abs()], axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def market_regime(nifty):
    """RISK_ON: Nifty > 50DMA > 200DMA. CAUTION: above 200DMA only. RISK_OFF: below 200DMA."""
    c = nifty["Close"]
    close, s50, s200 = c.iloc[-1], c.rolling(50).mean().iloc[-1], c.rolling(200).mean().iloc[-1]
    ret63 = float(c.iloc[-1] / c.iloc[-64] - 1)
    if close > s50 > s200:
        regime = "RISK_ON"
    elif close > s200:
        regime = "CAUTION"
    else:
        regime = "RISK_OFF"
    return regime, ret63, round(float(close), 2)


def analyse(sym, df, nifty_ret63):
    """Compute all metrics for one stock. Returns None if not enough data / illiquid."""
    df = df.dropna(subset=["Open", "High", "Low", "Close", "Volume"])
    if len(df) < 210:
        return None
    h, l, c, v = df["High"], df["Low"], df["Close"], df["Volume"]

    close = float(c.iloc[-1])
    value_cr = float((c * v).iloc[-20:].mean() / 1e7)
    if value_cr < CFG["min_value_cr"]:
        return None

    sma20 = c.rolling(20).mean()
    sma50 = c.rolling(50).mean()
    sma200 = c.rolling(200).mean()
    atr_now = float(atr(df).iloc[-1])
    rsi_now = float(rsi(c).iloc[-1])
    high52 = float(h.iloc[-252:].max())
    pivot = float(h.iloc[-21:-1].max())          # highest high of previous 20 days
    low20 = float(l.iloc[-21:-1].min())
    vol20 = float(v.iloc[-21:-1].mean())
    vol10 = float(v.iloc[-11:-1].mean())
    vol50 = float(v.iloc[-51:-1].mean())

    vals = [sma20.iloc[-1], sma50.iloc[-1], sma200.iloc[-1], sma50.iloc[-21],
            sma200.iloc[-21], atr_now, rsi_now, high52, pivot, low20, vol20, vol10, vol50]
    if any(np.isnan(x) for x in vals) or vol20 <= 0 or vol50 <= 0 or atr_now <= 0 or pivot <= 0:
        return None

    day_range = float(h.iloc[-1] - l.iloc[-1])
    close_strength = (close - float(l.iloc[-1])) / day_range if day_range > 0 else 0.0

    low10 = float(l.iloc[-10:].min())
    stop = max(close - CFG["atr_mult"] * atr_now, low10)
    if stop >= close:
        stop = close - CFG["atr_mult"] * atr_now
    risk = close - stop
    ret63 = float(c.iloc[-1] / c.iloc[-64] - 1)
    ret126 = float(c.iloc[-1] / c.iloc[-127] - 1)

    return {
        "symbol": sym,
        "date": df.index[-1].strftime("%Y-%m-%d"),
        "close": close,
        "sma20": float(sma20.iloc[-1]),
        "sma50": float(sma50.iloc[-1]),
        "sma200": float(sma200.iloc[-1]),
        "sma50_up": bool(sma50.iloc[-1] > sma50.iloc[-21]),
        "sma200_up": bool(sma200.iloc[-1] > sma200.iloc[-21]),
        "rsi": rsi_now,
        "atr": atr_now,
        "high52": high52,
        "pivot": pivot,
        "ext_pct": (close / pivot - 1) * 100,
        "base_depth": (pivot - low20) / pivot * 100,
        "vol_ratio": float(v.iloc[-1]) / vol20,
        "vol_dry": vol10 / vol50,
        "close_strength": close_strength,
        "range_atr": day_range / atr_now,
        "ext_sma20_atr": (close - float(sma20.iloc[-1])) / atr_now,
        "ret63": ret63,
        "nifty_ret63": nifty_ret63,
        "rs_raw": 0.5 * ret63 + 0.5 * ret126,
        "stop": stop,
        "target": close + CFG["rr"] * risk,
        "risk_pct": risk / close * 100,
    }


# ------------------------- RULE GATES (all must pass) -------------------------
def _trend(m):
    return bool(m["close"] > m["sma20"] > m["sma50"] > m["sma200"]
                and m["sma50_up"] and m["sma200_up"])


def _rel_strength(m):
    return bool(m["rs_rank"] >= CFG["rs_min_rank"] and m["ret63"] > m["nifty_ret63"])


def _near_high(m):
    return bool(m["close"] >= CFG["near_high"] * m["high52"])


def _tight_base(m):
    return bool(m["base_depth"] <= CFG["max_base_depth"])


BREAKOUT_GATES = [
    ("uptrend (20>50>200, rising)", _trend),
    ("relative strength", _rel_strength),
    ("near 52w high", _near_high),
    ("tight base", _tight_base),
    ("closed above pivot, not extended",
     lambda m: bool(m["close"] > m["pivot"] and m["ext_pct"] <= CFG["max_ext_pct"])),
    ("volume surge",
     lambda m: bool(m["vol_ratio"] >= CFG["vol_mult"])),
    ("strong candle",
     lambda m: bool(m["close_strength"] >= CFG["min_close_strength"]
                    and m["range_atr"] <= CFG["max_range_atr"])),
    ("not overheated (RSI, stretch)",
     lambda m: bool(CFG["rsi_min"] <= m["rsi"] <= CFG["rsi_max"]
                    and m["ext_sma20_atr"] <= CFG["max_ext_sma20_atr"])),
    ("risk size ok",
     lambda m: bool(CFG["min_risk_pct"] <= m["risk_pct"] <= CFG["max_risk_pct"])),
]

WATCH_GATES = [
    ("uptrend (20>50>200, rising)", _trend),
    ("relative strength", _rel_strength),
    ("near 52w high", _near_high),
    ("tight base", _tight_base),
    ("just below pivot",
     lambda m: bool(CFG["watch_below_pivot"] * m["pivot"] <= m["close"] <= m["pivot"])),
    ("volume dry-up",
     lambda m: bool(m["vol_dry"] <= CFG["watch_dry_max"])),
    ("RSI in range",
     lambda m: bool(CFG["watch_rsi_min"] <= m["rsi"] <= CFG["watch_rsi_max"])),
]


def apply_gates(rows, gates, label):
    """Apply gates one by one and print how many stocks survive each (the 'funnel')."""
    print(f"\n{label} funnel (start: {len(rows)} liquid stocks)")
    for name, fn in gates:
        rows = [m for m in rows if fn(m)]
        print(f"  after {name:<34} -> {len(rows)}")
    return rows


def score(m):
    """0-100 quality score used only for ranking and A/B grade."""
    s = 0.0
    s += (min(max(m["rs_rank"], 70), 100) - 70) / 30 * 20           # relative strength
    s += min(m["vol_ratio"], 3.5) / 3.5 * 25                         # volume surge
    s += m["close_strength"] * 15                                    # close near high of day
    s += 15 if m["vol_dry"] <= 0.8 else (8 if m["vol_dry"] <= 1.0 else 0)  # quiet base
    s += min(max((m["close"] / m["high52"] - 0.95) / 0.05, 0), 1) * 15      # at 52w high
    s += 10 if m["base_depth"] <= 10 else 0                          # very tight base
    return round(s, 1)


def send_telegram(text):
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        print("Telegram not configured; printing only.")
        return
    for i in range(0, len(text), 3800):
        requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            data={"chat_id": chat_id, "text": text[i:i + 3800]},
            timeout=30,
        )


def build_message(regime, nifty_close, breakouts, watch, date):
    icon = {"RISK_ON": "GREEN", "CAUTION": "AMBER", "RISK_OFF": "RED"}[regime]
    lines = [f"Swing scan {date}", f"Market: {icon} ({regime}), Nifty {nifty_close}", ""]

    if regime == "RISK_OFF":
        lines.append("Nifty is below its 200-day average. Breakout alerts paused - "
                     "most breakouts fail in weak markets.")
    elif regime == "CAUTION":
        lines.append("Caution: showing only grade A. Use half position size.")

    if regime != "RISK_OFF":
        lines.append("")
        lines.append(f"CONFIRMED BREAKOUTS ({len(breakouts)})")
        if not breakouts:
            lines.append("  None passed all rules today.")
        for m in breakouts:
            lines.append(
                f"{m['symbol']} [{m['grade']} {m['score']}]\n"
                f"  Close {m['close']:.2f} | Pivot {m['pivot']:.2f} | Vol {m['vol_ratio']:.1f}x | RSI {m['rsi']:.0f}\n"
                f"  SL {m['stop']:.2f} ({m['risk_pct']:.1f}%) | Target {m['target']:.2f}"
            )

    lines.append("")
    lines.append(f"WATCHLIST - not broken out yet ({len(watch)})")
    lines.append("Buy only if it CLOSES above the trigger with volume >= "
                 f"{CFG['vol_mult']}x average.")
    for m in watch:
        lines.append(
            f"{m['symbol']}: trigger above {m['pivot']:.2f} (close {m['close']:.2f}, "
            f"{(m['pivot'] / m['close'] - 1) * 100:.1f}% away)"
        )
    lines += ["", "Rules-based shortlist, not advice. Check chart and news. "
                  "Skip if it gaps up >2% at open."]
    return "\n".join(lines)


def main():
    symbols = load_symbols()
    print(f"Scanning {len(symbols)} symbols...")

    nifty = fetch_nifty()
    regime, nifty_ret63, nifty_close = market_regime(nifty)
    print(f"Market regime: {regime} (Nifty {nifty_close})")

    data = fetch(symbols)
    metrics = []
    for sym, df in data.items():
        try:
            m = analyse(sym, df, nifty_ret63)
            if m:
                metrics.append(m)
        except Exception as e:
            print(f"{sym}: {e}")

    if not metrics:
        sys.exit("No usable data fetched.")

    all_df = pd.DataFrame(metrics)
    all_df["rs_rank"] = all_df["rs_raw"].rank(pct=True) * 100
    rows = all_df.to_dict("records")
    date = rows[0]["date"]

    breakouts = apply_gates(rows, BREAKOUT_GATES, "BREAKOUT")
    for m in breakouts:
        m["score"] = score(m)
        m["grade"] = "A" if m["score"] >= CFG["grade_a_score"] else "B"
    breakouts.sort(key=lambda m: m["score"], reverse=True)
    if regime == "CAUTION":
        breakouts = [m for m in breakouts if m["grade"] == "A"]
    if regime == "RISK_OFF":
        breakouts = []

    watch = apply_gates(rows, WATCH_GATES, "WATCHLIST")
    watch = [m for m in watch if m["symbol"] not in {b["symbol"] for b in breakouts}]
    watch.sort(key=lambda m: (m["rs_rank"], -m["vol_dry"]), reverse=True)

    out = []
    for m in breakouts:
        out.append({"type": "breakout", **m})
    for m in watch:
        out.append({"type": "watch", **m})
    if out:
        pd.DataFrame(out).round(2).to_csv("results.csv", index=False)

    msg = build_message(regime, nifty_close, breakouts[:CFG["top_n"]],
                        watch[:CFG["watch_n"]], date)
    print("\n" + msg)
    send_telegram(msg)


if __name__ == "__main__":
    main()
