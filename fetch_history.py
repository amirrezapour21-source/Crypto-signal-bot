# READ-ONLY history downloader for BRT-S optimization (step 1).
# Downloads 4H KuCoin futures candles (about 3 years) for every coin the bot watches
# (symbol list is read from brt_paper_state.json, never written) and BTC.
# Writes ONLY: data/hist4h/<SYMBOL>.csv.gz and data/hist4h/_summary.txt
# Usage: python fetch_history.py            (real run, needs KuCoin access)
#        python fetch_history.py --selftest (synthetic data, no network)

import gzip
import io
import json
import os
import sys
import time

import pandas as pd
import requests

KLINE_URL = "https://api-futures.kucoin.com/api/v1/kline/query"
BAR_MS = 4 * 60 * 60 * 1000
MAX_REQ_BARS = 200  # KuCoin returns at most 200 bars per request
DAYS = 1095
OUT_DIR = os.path.join("data", "hist4h")
SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "brt-history/1.0"})


def parse_rows(rows):
    out = []
    for r in rows or []:
        if not isinstance(r, (list, tuple)) or len(r) < 6:
            continue
        try:
            t = int(r[0])
            if t < 10_000_000_000:
                t *= 1000
            o, h, l, c, v = (float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[5]))
        except (TypeError, ValueError):
            continue
        if min(o, h, l, c) <= 0 or h < max(o, c) or l > min(o, c):
            continue
        out.append((t, o, h, l, c, v))
    if not out:
        return pd.DataFrame(columns=["ts_ms", "open", "high", "low", "close", "volume"])
    df = pd.DataFrame(out, columns=["ts_ms", "open", "high", "low", "close", "volume"])
    return df.drop_duplicates("ts_ms").sort_values("ts_ms").reset_index(drop=True)


def fetch_chunk(symbol, start_ms, end_ms):
    params = {"symbol": symbol, "granularity": 240, "from": int(start_ms), "to": int(end_ms)}
    last = None
    for attempt in range(1, 5):
        try:
            r = SESSION.get(KLINE_URL, params=params, timeout=25)
            if r.status_code == 200:
                p = r.json()
                if isinstance(p, dict) and p.get("code") == "200000":
                    return p.get("data") or []
                last = RuntimeError("unexpected payload " + str(p)[:150])
            else:
                last = RuntimeError("HTTP %s" % r.status_code)
        except Exception as e:  # noqa: BLE001
            last = e
        time.sleep(min(2 ** (attempt - 1), 6))
    raise RuntimeError("FETCH_FAILED %s: %s" % (symbol, last))


def fetch_range(symbol, start_ms, end_ms, fetcher=None, pause=0.15):
    fetcher = fetcher or fetch_chunk
    frames = []
    cur = start_ms
    while cur < end_ms:
        nxt = min(end_ms, cur + (MAX_REQ_BARS - 1) * BAR_MS)
        df = parse_rows(fetcher(symbol, cur, nxt))
        if not df.empty:
            frames.append(df)
        cur = nxt + BAR_MS
        time.sleep(pause)
    if not frames:
        return parse_rows([])
    return pd.concat(frames).drop_duplicates("ts_ms").sort_values("ts_ms").reset_index(drop=True)


def load_symbols(path="brt_paper_state.json"):
    with open(path, encoding="utf-8") as f:
        s = json.load(f)
    syms = set((s.get("symbols") or {}).keys())
    syms.add("XBTUSDTM")
    return sorted(syms)


def save(df, symbol):
    os.makedirs(OUT_DIR, exist_ok=True)
    fp = os.path.join(OUT_DIR, symbol + ".csv.gz")
    df.to_csv(fp, index=False, compression="gzip")
    return fp


def run(symbols, fetcher=None, pause=0.15, now_ms=None):
    now_ms = now_ms or int(time.time() * 1000)
    end_ms = (now_ms // BAR_MS) * BAR_MS
    start_ms = end_ms - DAYS * 24 * 3600 * 1000
    lines, failed = [], []
    for sym in symbols:
        try:
            df = fetch_range(sym, start_ms, end_ms, fetcher, pause)
        except Exception as e:  # noqa: BLE001
            failed.append(sym)
            lines.append("%s FAILED %s" % (sym, str(e)[:80]))
            continue
        if df.empty:
            failed.append(sym)
            lines.append("%s EMPTY" % sym)
            continue
        save(df, sym)
        first = pd.to_datetime(df["ts_ms"].iloc[0], unit="ms", utc=True)
        last = pd.to_datetime(df["ts_ms"].iloc[-1], unit="ms", utc=True)
        gaps = int((df["ts_ms"].diff().dropna() > BAR_MS).sum())
        lines.append("%s bars=%d first=%s last=%s gaps=%d" % (sym, len(df), first.date(), last.date(), gaps))
    head = ["HISTORY DOWNLOAD (read-only)", "coins asked: %d, failed: %d" % (len(symbols), len(failed)), ""]
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "_summary.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(head + lines) + "\n")
    return lines, failed


def selftest():
    import tempfile
    global OUT_DIR
    OUT_DIR = os.path.join(tempfile.mkdtemp(), "hist4h")
    base = 1_700_000_000_000 // BAR_MS * BAR_MS

    def fake(symbol, a, b):
        rows = []
        t = a
        while t <= b and len(rows) < 200:  # like KuCoin: at most 200 bars per request
            p = 100 + (t // BAR_MS) % 50
            rows.append([t // 1000, p, p + 2, p - 2, p + 1, 10])
            t += BAR_MS
        rows.append(["bad"])
        return rows

    lines, failed = run(["AAAUSDTM", "XBTUSDTM"], fetcher=fake, pause=0, now_ms=base + 5 * BAR_MS)
    assert not failed, failed
    df = pd.read_csv(os.path.join(OUT_DIR, "AAAUSDTM.csv.gz"))
    assert len(df) > 6000 and df["ts_ms"].is_monotonic_increasing and df["ts_ms"].is_unique
    assert (df["high"] >= df["low"]).all()
    assert (df["ts_ms"].diff().dropna() == BAR_MS).all(), "gaps in downloaded data"
    assert os.path.exists(os.path.join(OUT_DIR, "_summary.txt"))

    def boom(symbol, a, b):
        raise RuntimeError("x")

    _, failed2 = run(["ZZZUSDTM"], fetcher=boom, pause=0, now_ms=base + 5 * BAR_MS)
    assert failed2 == ["ZZZUSDTM"]
    print("SELFTEST OK", len(df), "bars")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
        sys.exit(0)
    syms = load_symbols()
    lines, failed = run(syms)
    print("\n".join(lines))
    print("failed:", failed)
    if len(failed) > len(syms) // 2:
        sys.exit(1)
