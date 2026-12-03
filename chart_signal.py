"""
CHART SIGNAL: draws a 4h KuCoin Futures chart (candles, volume, volume profile, trade levels) for the coins given in env SYMBOLS (for example "DOGE,THETA")
and writes a short numeric summary. Read-only: it never touches any bot state file. Output: charts/<COIN>.png and charts/<COIN>.txt
Open trades of the BRT-S paper paths (brt_*_state.json) for the coin are drawn as lines: entry, stop, target, broken level.
Usage: SYMBOLS="DOGE,THETA" python chart_signal.py      |      python chart_signal.py --selftest
"""
import glob
import json
import os
import sys
import tempfile
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests

KLINE_URL = "https://api-futures.kucoin.com/api/v1/kline/query"
GRAN = 240
BAR_MS = GRAN * 60 * 1000
N_BARS = 150
PIV = 5
VP_BINS = 60


def kucoin_symbol(coin):
    c = coin.strip().upper().replace("/USDT", "").replace("USDTM", "").replace("USDT", "")
    if c == "BTC":
        c = "XBT"
    return c + "USDTM"


def fetch(symbol, now_ms=None):
    now_ms = now_ms or int(time.time() * 1000)
    params = {"symbol": symbol, "granularity": GRAN, "from": now_ms - (N_BARS + 2) * BAR_MS, "to": now_ms}
    last = None
    for attempt in range(4):
        try:
            r = requests.get(KLINE_URL, params=params, timeout=20)
            if r.status_code == 200 and r.json().get("code") == "200000":
                return parse_rows(r.json().get("data") or [])
            last = f"HTTP {r.status_code} {r.text[:120]}"
        except Exception as e:
            last = repr(e)
        time.sleep(2 ** attempt)
    raise RuntimeError(f"FETCH_FAILED {symbol}: {last}")


def parse_rows(rows):
    out = []
    for r in rows:
        if not isinstance(r, (list, tuple)) or len(r) < 6:
            continue
        t = int(r[0])
        if t < 10_000_000_000:
            t *= 1000
        out.append((t, float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[5])))
    out.sort()
    df = pd.DataFrame(out, columns=["t", "o", "h", "l", "c", "v"]).drop_duplicates("t")
    df["ts"] = pd.to_datetime(df["t"], unit="ms", utc=True)
    return df.reset_index(drop=True)


def atr14(df):
    pc = df["c"].shift(1)
    tr = pd.concat([df["h"] - df["l"], (df["h"] - pc).abs(), (df["l"] - pc).abs()], axis=1).max(axis=1)
    return tr.rolling(14).mean()


def swings(df):
    h, l = df["h"].to_numpy(), df["l"].to_numpy()
    ph, pl = [], []
    for p in range(PIV, len(df) - PIV):
        if h[p] > h[p - PIV:p].max() and h[p] >= h[p + 1:p + PIV + 1].max():
            ph.append((p, float(h[p])))
        if l[p] < l[p - PIV:p].min() and l[p] <= l[p + 1:p + PIV + 1].min():
            pl.append((p, float(l[p])))
    return ph, pl


def profile(df, bins=VP_BINS):
    hh, ll, vv = df["h"].to_numpy(), df["l"].to_numpy(), df["v"].to_numpy()
    pmin, pmax = float(ll.min()), float(hh.max())
    w = (pmax - pmin) / bins
    edges = pmin + w * np.arange(bins + 1)
    rng = np.maximum(hh - ll, w * 1e-6)
    top = ll + rng
    ov = np.clip(np.minimum(top[:, None], edges[1:][None, :]) - np.maximum(ll[:, None], edges[:-1][None, :]), 0.0, None)
    prof = (ov / rng[:, None] * vv[:, None]).sum(0)
    poc = int(np.argmax(prof))
    lo_b = hi_b = poc
    acc, tot = float(prof[poc]), float(prof.sum())
    while acc < 0.7 * tot and (lo_b > 0 or hi_b < bins - 1):
        up = prof[hi_b + 1] if hi_b < bins - 1 else -1
        dn = prof[lo_b - 1] if lo_b > 0 else -1
        if up >= dn:
            hi_b += 1
            acc += up
        else:
            lo_b -= 1
            acc += dn
    return edges, prof, float(edges[poc] + 0.5 * w), float(edges[lo_b]), float(edges[hi_b + 1])


def open_trades(symbol, folder="."):
    found = []
    for f in sorted(glob.glob(os.path.join(folder, "brt_*_state.json"))):
        try:
            d = json.load(open(f))
        except Exception:
            continue
        for k, v in (d.get("open") or {}).items():
            if str(v.get("symbol", k.split("|")[0])) == symbol:
                found.append((os.path.basename(f).replace("brt_", "").replace("_state.json", ""), v))
    return found


def summary(coin, symbol, df, trades):
    a = atr14(df)
    last, atr = float(df["c"].iloc[-1]), float(a.iloc[-1])
    ph, pl = swings(df)
    ch = lambda n: (last / float(df["c"].iloc[-1 - n]) - 1) * 100 if len(df) > n else float("nan")
    vol20 = float(df["v"].iloc[-21:-1].mean())
    edges, prof, poc, val, vah = profile(df)
    L = [f"{coin} ({symbol}) 4h, last bar {df['ts'].iloc[-1]:%Y-%m-%d %H:%M} UTC (may still be forming), close {last:.6g}, ATR14 {atr:.4g} ({atr / last * 100:.2f}% of price)",
         f"change: 6 bars {ch(6):+.2f}% | 12 bars {ch(12):+.2f}% | 42 bars (7d) {ch(42):+.2f}%",
         f"range {N_BARS} bars: low {df['l'].min():.6g} high {df['h'].max():.6g}; close is {(last - df['l'].min()) / (df['h'].max() - df['l'].min()) * 100:.0f}% of the range",
         f"move from the 30-bar low: {(last - float(df['l'].iloc[-30:].min())) / atr:+.1f} ATR | from the 30-bar high: {(last - float(df['h'].iloc[-30:].max())) / atr:+.1f} ATR",
         f"last bar volume = {float(df['v'].iloc[-1]) / vol20:.2f}x the previous 20-bar average",
         f"volume profile ({N_BARS} bars): POC {poc:.6g} | value area {val:.6g} .. {vah:.6g} | price is {'inside' if val <= last <= vah else 'outside'} the value area"]
    if len(ph) >= 2 and len(pl) >= 2:
        hi_dir = "higher" if ph[-1][1] > ph[-2][1] else "lower"
        lo_dir = "higher" if pl[-1][1] > pl[-2][1] else "lower"
        L.append(f"swings (confirmed, 5 bars each side): last highs {ph[-2][1]:.6g} -> {ph[-1][1]:.6g} ({hi_dir} high); last lows {pl[-2][1]:.6g} -> {pl[-1][1]:.6g} ({lo_dir} low)")
    big = df[(df["h"] - df["l"]) >= 3 * a.shift(1)].tail(3)
    for _, r in big.iterrows():
        L.append(f"spike bar (range >= 3 ATR): {r['ts']:%m-%d %H:%M} {'bullish' if r['c'] > r['o'] else 'bearish'} range {(r['h'] - r['l']) / r['c'] * 100:.1f}%")
    for name, v in trades:
        side, entry, sl = v["side"], float(v["entry"]), float(v["sl"])
        risk = abs(entry - sl)
        r_now = (last - entry) / risk if side == "LONG" else (entry - last) / risk
        tp = f" tp {float(v['tp']):.6g}" if v.get("tp") else " (trailing, no fixed target)"
        L.append(f"TRADE {name}: {side} entry {entry:.6g} sl {sl:.6g}{tp} | risk {risk / entry * 100:.2f}% | now {r_now:+.2f}R | entry vs POC {(entry - poc) / atr:+.1f} ATR")
    if not trades:
        L.append("no open BRT-S paper trade for this coin")
    return "\n".join(L)


def draw(coin, symbol, df, trades, path):
    a = atr14(df)
    edges, prof, poc, val, vah = profile(df)
    ph, pl = swings(df)
    fig = plt.figure(figsize=(12, 8), dpi=110)
    gs = fig.add_gridspec(2, 2, width_ratios=[5, 1], height_ratios=[4, 1], hspace=0.05, wspace=0.02)
    ax = fig.add_subplot(gs[0, 0])
    axv = fig.add_subplot(gs[1, 0], sharex=ax)
    axp = fig.add_subplot(gs[0, 1], sharey=ax)
    x = np.arange(len(df))
    up = df["c"] >= df["o"]
    for i in x:
        col = "#2e9e6b" if up.iloc[i] else "#d6453d"
        ax.vlines(i, df["l"].iloc[i], df["h"].iloc[i], color=col, lw=0.8)
        ax.add_patch(plt.Rectangle((i - 0.3, min(df["o"].iloc[i], df["c"].iloc[i])), 0.6, max(abs(df["c"].iloc[i] - df["o"].iloc[i]), 1e-12), color=col))
    axv.bar(x, df["v"], color=np.where(up, "#2e9e6b", "#d6453d"), width=0.6)
    axv.plot(x, df["v"].rolling(20).mean(), color="#888", lw=1)
    axp.barh(edges[:-1] + (edges[1] - edges[0]) / 2, prof, height=(edges[1] - edges[0]) * 0.9, color="#7a8cc7", alpha=0.7)
    for ax_ in (ax, axp):
        ax_.axhline(poc, color="#e0a800", lw=1, ls="--")
    ax.axhspan(val, vah, color="#7a8cc7", alpha=0.08)
    for p, v in ph[-4:]:
        ax.plot(p, v, marker="v", color="#d6453d", ms=6)
    for p, v in pl[-4:]:
        ax.plot(p, v, marker="^", color="#2e9e6b", ms=6)
    ax.plot(x, df["c"].ewm(span=50, adjust=False).mean(), color="#b565d9", lw=1, label="EMA50")
    xr = len(df) + 2
    for name, v in trades:
        ax.axhline(float(v["entry"]), color="#1f77b4", lw=1.2)
        ax.text(xr, float(v["entry"]), f"entry {name}", color="#1f77b4", fontsize=7, va="center")
        ax.axhline(float(v["sl"]), color="#d6453d", lw=1.2, ls=":")
        ax.text(xr, float(v["sl"]), "SL", color="#d6453d", fontsize=7, va="center")
        if v.get("tp"):
            ax.axhline(float(v["tp"]), color="#2e9e6b", lw=1.2, ls=":")
            ax.text(xr, float(v["tp"]), "TP", color="#2e9e6b", fontsize=7, va="center")
        if v.get("level"):
            ax.axhline(float(v["level"]), color="#888", lw=0.8, ls="-.")
            ax.text(xr, float(v["level"]), "broken level", color="#666", fontsize=7, va="center")
    ax.set_xlim(-1, len(df) + 20)
    lo, hi = float(df["l"].min()), float(df["h"].max())
    for name, v in trades:
        lo, hi = min(lo, float(v["sl"])), max(hi, float(v["sl"]))
        if v.get("tp"):
            lo, hi = min(lo, float(v["tp"])), max(hi, float(v["tp"]))
    pad = (hi - lo) * 0.04
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_title(f"{coin}/USDT KuCoin Futures 4h | yellow dashed = POC, blue band = value area, triangles = confirmed swings", fontsize=10)
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(alpha=0.15)
    axv.grid(alpha=0.15)
    ticks = list(range(0, len(df), 12))
    axv.set_xticks(ticks)
    axv.set_xticklabels([f"{df['ts'].iloc[t]:%m-%d}" for t in ticks], fontsize=7)
    plt.setp(ax.get_xticklabels(), visible=False)
    plt.setp(axp.get_yticklabels(), visible=False)
    axp.set_xticks([])
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def run_one(coin, outdir, df=None, folder="."):
    symbol = kucoin_symbol(coin)
    df = df if df is not None else fetch(symbol)
    if len(df) < 60:
        raise RuntimeError(f"too few candles for {symbol}: {len(df)}")
    trades = open_trades(symbol, folder)
    os.makedirs(outdir, exist_ok=True)
    name = coin.strip().upper()
    draw(name, symbol, df, trades, os.path.join(outdir, f"{name}.png"))
    with open(os.path.join(outdir, f"{name}.txt"), "w", encoding="utf-8") as fh:
        fh.write(summary(name, symbol, df, trades) + "\n")
    return symbol


def synthetic(seed, n=160):
    r = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(r.normal(0, 0.012, n)))
    o = np.r_[c[0], c[:-1]]
    h = np.maximum(o, c) * (1 + r.uniform(0, 0.008, n))
    l = np.minimum(o, c) * (1 - r.uniform(0, 0.008, n))
    t = (1_800_000_000_000 + np.arange(n) * BAR_MS)
    df = pd.DataFrame({"t": t, "o": o, "h": h, "l": l, "c": c, "v": r.uniform(100, 1000, n)})
    df["ts"] = pd.to_datetime(df["t"], unit="ms", utc=True)
    return df


def selftest():
    n_ok = 0

    def ck(cond, msg):
        nonlocal n_ok
        if not cond:
            raise AssertionError(msg)
        n_ok += 1
    ck(kucoin_symbol("doge") == "DOGEUSDTM" and kucoin_symbol("BTC") == "XBTUSDTM" and kucoin_symbol("sol/usdt") == "SOLUSDTM" and kucoin_symbol("PEPEUSDTM") == "PEPEUSDTM", "symbol mapping")
    df = parse_rows([[1800000000, "1", "2", "0.5", "1.5", "10", "5"], [1800014400000, "1.5", "2.5", "1", "2", "12", "6"], [1800014400000, "1.5", "2.5", "1", "2", "12", "6"]])
    ck(len(df) == 2 and df["t"].iloc[0] == 1800000000000 and df["h"].iloc[1] == 2.5, "kline parsing (seconds -> ms, dedupe)")
    with tempfile.TemporaryDirectory() as td:
        st = {"open": {"AAAUSDTM|x": {"symbol": "AAAUSDTM", "side": "SHORT", "entry": 100.0, "sl": 103.0, "tp": 94.0, "level": 101.0}, "BBBUSDTM|y": {"symbol": "BBBUSDTM", "side": "LONG", "entry": 5.0, "sl": 4.5}}, "closed": []}
        json.dump(st, open(os.path.join(td, "brt_paper_state.json"), "w"))
        json.dump({"open": {}, "closed": []}, open(os.path.join(td, "brt_trail_state.json"), "w"))
        ck(len(open_trades("AAAUSDTM", td)) == 1 and open_trades("AAAUSDTM", td)[0][0] == "paper" and len(open_trades("CCCUSDTM", td)) == 0, "open trade lookup")
        for seed in (1, 2, 3):
            out = os.path.join(td, f"out{seed}")
            run_one("AAA", out, synthetic(seed), td)
            run_one("CCC", out, synthetic(seed + 10), td)
            ck(os.path.getsize(os.path.join(out, "AAA.png")) > 20000, f"chart drawn (seed {seed})")
            txt = open(os.path.join(out, "AAA.txt")).read()
            ck("TRADE paper: SHORT entry 100 sl 103 tp 94" in txt and "volume profile" in txt and "no open BRT-S paper trade" in open(os.path.join(out, "CCC.txt")).read(), f"summary content (seed {seed})")
        ph, pl = swings(synthetic(5))
        ck(len(ph) > 3 and len(pl) > 3, "swings found")
        e, p, poc, val, vah = profile(synthetic(6))
        ck(val <= poc <= vah and abs(p.sum() - synthetic(6)["v"].sum()) < 1e-6 * synthetic(6)["v"].sum(), "profile: POC inside value area, volume conserved")
        try:
            run_one("ZZZ", os.path.join(td, "short"), synthetic(7, n=30), td)
            ck(False, "short history must raise")
        except RuntimeError:
            ck(True, "short history raises")
    print(f"CHART SELFTEST PASSED ({n_ok} checks)")


def main():
    if "--selftest" in sys.argv[1:]:
        selftest()
        return
    coins = [c for c in os.environ.get("SYMBOLS", "").replace(";", ",").replace(" ", ",").split(",") if c.strip()]
    if not coins:
        raise SystemExit("SYMBOLS is empty, for example SYMBOLS=DOGE,THETA")
    failed = []
    for c in coins:
        try:
            print("OK", c, run_one(c, "charts"))
        except Exception as e:
            print("FAILED", c, e)
            failed.append(c)
    if failed and len(failed) == len(coins):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
