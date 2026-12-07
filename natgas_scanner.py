#!/usr/bin/env python3
"""
NATGASMINI (MCX) clear-trend backtest + alert scanner.

  python natgas_scanner.py backtest --csv data.csv     # test the rules on past data
  python natgas_scanner.py scan                        # live check via Angel One, alert on Telegram
  python natgas_scanner.py scan --csv data.csv         # dry run on a CSV (no Angel, no Telegram)

Alerts only: it never places orders. Not financial advice.
"""
import argparse
import json
import os
import sys
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, date

import numpy as np
import pandas as pd

IST = "Asia/Kolkata"
LOT = 250  # mmBtu per NATGASMINI lot (check the exchange contract spec)
STATE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "natgas_state.json")


@dataclass
class Cfg:
    ema_fast: int = 5
    ema_mid: int = 15
    ema_slow: int = 50
    st_period: int = 10
    st_mult: float = 3.0
    min_gap_pct: float = 0.4   # (EMA5 - EMA50) / close, in %, must be at least this wide
    slope_bars: int = 3        # EMA50 must be rising/falling over this many bars
    confirm: int = 2           # conditions must hold for this many closed candles
    skip_thursday: bool = True  # no NEW signal after 19:00 IST on Thursday (EIA storage data)
    cost_pts: float = 0.5      # round-trip cost + slippage per trade, in price points


BASELINE = Cfg(min_gap_pct=0.0, confirm=1, skip_thursday=False)

# ----------------------------------------------------------------------------- data


def _to_ist_index(ts: pd.Series) -> pd.DatetimeIndex:
    if pd.api.types.is_numeric_dtype(ts):
        return pd.DatetimeIndex(pd.to_datetime(ts, unit="s", utc=True)).tz_convert(IST)
    try:
        t = pd.to_datetime(ts)
    except (ValueError, TypeError):
        t = pd.to_datetime(ts, utc=True)
    t = pd.DatetimeIndex(t)
    return t.tz_localize(IST) if t.tz is None else t.tz_convert(IST)


def load_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    if "time" not in df.columns and "date" in df.columns:
        df = df.rename(columns={"date": "time"})
    need = {"time", "open", "high", "low", "close"}
    if not need.issubset(df.columns):
        sys.exit(f"CSV needs columns {sorted(need)}; found {list(df.columns)}")
    df.index = _to_ist_index(df["time"])
    if "volume" not in df.columns:
        df["volume"] = 0.0
    df = df[["open", "high", "low", "close", "volume"]].astype(float).sort_index()
    return df[~df.index.duplicated()]


def to_4h(df1h: pd.DataFrame) -> pd.DataFrame:
    """MCX session starts 09:00 IST, so 4h bars start 09:00, 13:00, 17:00, 21:00, 01:00."""
    agg = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    return df1h.resample("4h", offset="9h").agg(agg).dropna(subset=["open"])


# ----------------------------------------------------------------------------- indicators


def supertrend(df: pd.DataFrame, period: int, mult: float):
    """SuperTrend like TradingView (ATR uses Wilder smoothing). dir: +1 up/green, -1 down/red."""
    h, l, c = df["high"].values, df["low"].values, df["close"].values
    pc = np.r_[c[0], c[:-1]]
    tr = np.maximum(h - l, np.maximum(abs(h - pc), abs(l - pc)))
    atr = pd.Series(tr).ewm(alpha=1 / period, adjust=False).mean().values
    hl2 = (h + l) / 2
    ub, lb = hl2 + mult * atr, hl2 - mult * atr
    n = len(c)
    fub, flb, d = ub.copy(), lb.copy(), np.ones(n, dtype=int)
    for i in range(1, n):
        fub[i] = ub[i] if (ub[i] < fub[i - 1] or c[i - 1] > fub[i - 1]) else fub[i - 1]
        flb[i] = lb[i] if (lb[i] > flb[i - 1] or c[i - 1] < flb[i - 1]) else flb[i - 1]
        if d[i - 1] == -1 and c[i] > fub[i - 1]:
            d[i] = 1
        elif d[i - 1] == 1 and c[i] < flb[i - 1]:
            d[i] = -1
        else:
            d[i] = d[i - 1]
    return d, np.where(d == 1, flb, fub)


def add_indicators(df: pd.DataFrame, cfg: Cfg) -> pd.DataFrame:
    d = df.copy()
    for name, n in (("e5", cfg.ema_fast), ("e15", cfg.ema_mid), ("e50", cfg.ema_slow)):
        d[name] = d["close"].ewm(span=n, adjust=False).mean()
    d["st_dir"], d["st_line"] = supertrend(d, cfg.st_period, cfg.st_mult)
    return d


def trend_state(d: pd.DataFrame, cfg: Cfg) -> np.ndarray:
    """+1 = clear uptrend, -1 = clear downtrend, 0 = no clear trend."""
    c = d["close"]
    gap = (d["e5"] - d["e50"]) / c * 100
    slope = d["e50"] - d["e50"].shift(cfg.slope_bars)
    up = ((c > d["e50"]) & (d["e5"] > d["e15"]) & (d["e15"] > d["e50"]) & (d["st_dir"] == 1)
          & (slope > 0) & (gap >= cfg.min_gap_pct))
    dn = ((c < d["e50"]) & (d["e5"] < d["e15"]) & (d["e15"] < d["e50"]) & (d["st_dir"] == -1)
          & (slope < 0) & (gap <= -cfg.min_gap_pct))
    k = cfg.confirm
    up_c = up.rolling(k).sum().fillna(0) == k
    dn_c = dn.rolling(k).sum().fillna(0) == k
    state = up_c.astype(int).values - dn_c.astype(int).values

    if cfg.skip_thursday:
        blocked = (d.index.dayofweek == 3) & (d.index.hour >= 19)
        for i in range(1, len(state)):
            if state[i] != 0 and state[i - 1] != state[i] and blocked[i]:
                state[i] = 0
    return state


# ----------------------------------------------------------------------------- backtest


def backtest(df: pd.DataFrame, cfg: Cfg, warmup: int = 120) -> pd.DataFrame:
    """Signal on candle close, fill at next candle open. Exit when SuperTrend flips against the trade."""
    d = add_indicators(df, cfg)
    state = trend_state(d, cfg)
    o, sdir = d["open"].values, d["st_dir"].values
    trades, pos, entry, et = [], 0, 0.0, None
    for i in range(warmup, len(d) - 1):
        if pos != 0 and sdir[i] != pos:
            trades.append((et, d.index[i + 1], pos, entry, o[i + 1]))
            pos = 0
        if pos == 0 and state[i] != 0:
            pos, entry, et = int(state[i]), o[i + 1], d.index[i + 1]
    if pos != 0:
        trades.append((et, d.index[-1], pos, entry, d["close"].iloc[-1]))
    t = pd.DataFrame(trades, columns=["entry_time", "exit_time", "side", "entry", "exit"])
    t["pnl_pts"] = t["side"] * (t["exit"] - t["entry"]) - cfg.cost_pts
    return t


def stats(t: pd.DataFrame) -> dict:
    if t.empty:
        return {"trades": 0}
    w, l = t.loc[t.pnl_pts > 0, "pnl_pts"], t.loc[t.pnl_pts <= 0, "pnl_pts"]
    eq = t["pnl_pts"].cumsum()
    return {
        "trades": len(t),
        "win%": round(100 * len(w) / len(t), 1),
        "avg_win": round(w.mean(), 2) if len(w) else 0.0,
        "avg_loss": round(l.mean(), 2) if len(l) else 0.0,
        "profit_factor": round(w.sum() / abs(l.sum()), 2) if len(l) and l.sum() != 0 else float("inf"),
        "expect_pts": round(t["pnl_pts"].mean(), 2),
        "total_pts": round(t["pnl_pts"].sum(), 1),
        "total_Rs_per_lot": round(t["pnl_pts"].sum() * LOT),
        "max_drawdown_pts": round((eq.cummax() - eq).max(), 1),
    }


def show(title: str, s: dict):
    print(f"  {title:<26}", "  ".join(f"{k}={v}" for k, v in s.items()))


def cmd_backtest(df4h: pd.DataFrame, cfg: Cfg):
    print(f"Data: {len(df4h)} four-hour candles, {df4h.index[0]:%Y-%m-%d} to {df4h.index[-1]:%Y-%m-%d}")
    cut = df4h.index[int(len(df4h) * 0.7)]
    out = None
    for label, c in (("CLEAR-TREND RULES", cfg), ("BASELINE (no filters)", BASELINE)):
        t = backtest(df4h, c)
        print(f"\n{label}")
        show("all", stats(t))
        show("first 70% (train)", stats(t[t.entry_time < cut]))
        show("last 30% (test)", stats(t[t.entry_time >= cut]))
        show("long only", stats(t[t.side == 1]))
        show("short only", stats(t[t.side == -1]))
        if out is None:
            out = t
    out.to_csv("trades.csv", index=False)
    print("\nTrades saved to trades.csv. Judge the TEST line, not 'all'. Under ~50 trades = too few to trust.")


# ----------------------------------------------------------------------------- live scan


def angel_login():
    import pyotp
    from SmartApi import SmartConnect
    s = SmartConnect(api_key=os.environ["ANGEL_API_KEY"])
    r = s.generateSession(os.environ["ANGEL_CLIENT_CODE"], os.environ["ANGEL_PIN"],
                          pyotp.TOTP(os.environ["ANGEL_TOTP_SECRET"]).now())
    if not r.get("status"):
        sys.exit(f"Angel login failed: {r.get('message')}")
    return s


def current_contract(name: str = "NATGASMINI") -> dict:
    import requests
    url = "https://margincalculator.angelbroking.com/OpenAPI_File/files/OpenAPIScripMaster.json"
    rows = [r for r in requests.get(url, timeout=90).json()
            if r.get("exch_seg") == "MCX" and r.get("name") == name and r.get("instrumenttype") == "FUTCOM"]
    for r in rows:
        r["_exp"] = datetime.strptime(r["expiry"].title(), "%d%b%Y").date()
    rows = sorted([r for r in rows if r["_exp"] >= date.today()], key=lambda r: r["_exp"])
    if not rows:
        sys.exit(f"No live {name} contract found in the scrip master")
    return rows[0]


def fetch_1h(sess, token: str, days: int = 60) -> pd.DataFrame:
    now = pd.Timestamp.now(tz=IST)
    r = sess.getCandleData({"exchange": "MCX", "symboltoken": token, "interval": "ONE_HOUR",
                            "fromdate": (now - timedelta(days=days)).strftime("%Y-%m-%d %H:%M"),
                            "todate": now.strftime("%Y-%m-%d %H:%M")})
    data = r.get("data") or []
    if not data:
        sys.exit(f"No candle data returned: {r}")
    df = pd.DataFrame(data, columns=["time", "open", "high", "low", "close", "volume"])
    df.index = _to_ist_index(df["time"])
    return df[["open", "high", "low", "close", "volume"]].astype(float).sort_index()


def send_telegram(text: str):
    tok, chat = os.environ.get("TG_BOT_TOKEN"), os.environ.get("TG_CHAT_ID")
    if not (tok and chat):
        print("[Telegram not configured] " + text)
        return
    import requests
    requests.post(f"https://api.telegram.org/bot{tok}/sendMessage",
                  data={"chat_id": chat, "text": text}, timeout=30).raise_for_status()


def cmd_scan(cfg: Cfg, csv: str | None):
    expiry = None
    if csv:
        df4h = to_4h(load_csv(csv)) if _is_hourly(csv) else load_csv(csv)
    else:
        sess = angel_login()
        c = current_contract()
        expiry = c["_exp"]
        df4h = to_4h(fetch_1h(sess, c["token"]))
        print(f"Contract {c['symbol']} expiry {expiry}")

    # keep closed candles only
    now = pd.Timestamp.now(tz=IST)
    df4h = df4h[df4h.index + pd.Timedelta(hours=4) <= now] if not csv else df4h
    d = add_indicators(df4h, cfg)
    state = trend_state(d, cfg)
    last, s = d.iloc[-1], int(state[-1])
    print(f"{d.index[-1]}  close={last.close:.2f} EMA5={last.e5:.2f} EMA15={last.e15:.2f} "
          f"EMA50={last.e50:.2f} ST={last.st_line:.2f} -> state={s:+d}")

    prev = json.load(open(STATE_FILE))["state"] if os.path.exists(STATE_FILE) else 0
    if expiry and (expiry - date.today()).days <= 3:
        print("Within 3 days of expiry: no alerts.")
        return
    if s != 0 and s != prev and not csv:
        word = "UPTREND" if s == 1 else "DOWNTREND"
        send_telegram(
            f"NATGASMINI clear {word} (4h)\n"
            f"Close {last.close:.2f} | EMA5 {last.e5:.2f} | EMA15 {last.e15:.2f} | EMA50 {last.e50:.2f}\n"
            f"SuperTrend {last.st_line:.2f} (the level that ends this trend)\n"
            f"Alert only, not advice.")
    if not csv:
        json.dump({"state": s, "bar": str(d.index[-1])}, open(STATE_FILE, "w"))


def _is_hourly(path: str) -> bool:
    idx = load_csv(path).index
    return len(idx) > 2 and (idx[1] - idx[0]) < pd.Timedelta(hours=2)


# ----------------------------------------------------------------------------- cli


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["backtest", "scan"])
    p.add_argument("--csv", help="CSV with columns time,open,high,low,close[,volume] (1h or 4h)")
    p.add_argument("--min-gap", type=float, help="min EMA5-EMA50 gap in %% (default 0.4)")
    p.add_argument("--confirm", type=int, help="candles the trend must hold (default 2)")
    a = p.parse_args()

    cfg = Cfg()
    if a.min_gap is not None:
        cfg = replace(cfg, min_gap_pct=a.min_gap)
    if a.confirm is not None:
        cfg = replace(cfg, confirm=a.confirm)

    if a.mode == "backtest":
        if not a.csv:
            sys.exit("backtest needs --csv")
        df = load_csv(a.csv)
        cmd_backtest(to_4h(df) if _is_hourly(a.csv) else df, cfg)
    else:
        cmd_scan(cfg, a.csv)


if __name__ == "__main__":
    main()
