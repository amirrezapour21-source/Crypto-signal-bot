# READ-ONLY entry-timing analysis for BRT-S paper trades.
# Reads closed trades from the state files (never writes them), downloads 4H KuCoin futures
# candles, and measures for every closed trade how much of the move had ALREADY happened
# before the entry and how much was still left after it.
# Output: analyze_entry_timing_result.txt  (only file written)
# Usage: python analyze_entry_timing.py            (real run, needs KuCoin access)
#        python analyze_entry_timing.py --selftest (synthetic data, no network)

import json
import os
import statistics as st
import sys
import time

import numpy as np
import pandas as pd
import requests

KLINE_URL = "https://api-futures.kucoin.com/api/v1/kline/query"
BAR_MS = 4 * 60 * 60 * 1000
PRE_BARS = 30      # look-back window for "where did this move start"
POST_BARS = 30     # look-forward window for "how much move was left"
MAX_REQ_BARS = 400
OUT_FILE = "analyze_entry_timing_result.txt"

STATE_FILES = [
    ("MAIN", "brt_paper_state.json"),
    ("TRAIL", "brt_trail_state.json"),
    ("LONG-F", "brt_mom_long_f_state.json"),
    ("LONG-B", "brt_mom_long_b_state.json"),
    ("REV-LONG", "brt_rev_long_state.json"),
]

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "brt-entry-timing/1.0"})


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
        return pd.DataFrame()
    df = pd.DataFrame(out, columns=["ts_ms", "open", "high", "low", "close", "volume"])
    df["ts"] = pd.to_datetime(df["ts_ms"], unit="ms", utc=True)
    return df.drop_duplicates("ts").sort_values("ts").reset_index(drop=True)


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


def fetch_range(symbol, start_ms, end_ms, fetcher=None):
    fetcher = fetcher or fetch_chunk
    frames = []
    cur = start_ms
    while cur < end_ms:
        nxt = min(end_ms, cur + (MAX_REQ_BARS - 1) * BAR_MS)
        df = parse_rows(fetcher(symbol, cur, nxt))
        if not df.empty:
            frames.append(df)
        cur = nxt + BAR_MS
        time.sleep(0.15)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames).drop_duplicates("ts").sort_values("ts").reset_index(drop=True)


def load_trades(base_dir="."):
    trades = []
    for path_name, fname in STATE_FILES:
        fp = os.path.join(base_dir, fname)
        if not os.path.exists(fp):
            continue
        with open(fp, encoding="utf-8") as f:
            s = json.load(f)
        for t in s.get("closed", []):
            try:
                trades.append({
                    "path": path_name,
                    "symbol": t["symbol"],
                    "side": t["side"],
                    "entry": float(t["entry"]),
                    "entry_ts": pd.Timestamp(t["entry_ts"]),
                    "exit_ts": pd.Timestamp(t["exit_ts"]),
                    "signal_ts": t.get("signal_ts", ""),
                    "atr": float(t["atr"]),
                    "net_r": float(t["net_r"]),
                    "exit_reason": t.get("exit_reason", ""),
                })
            except (KeyError, TypeError, ValueError):
                continue
    return trades


def measure(trade, df):
    """Return metrics for one trade or None. df = 4H candles of the symbol."""
    idx = df.index[df["ts"] == trade["entry_ts"]]
    if len(idx) == 0:
        return None
    i0 = int(idx[0])
    if i0 < 10:
        return None
    pre = df.iloc[max(0, i0 - PRE_BARS):i0]
    post = df.iloc[i0:i0 + POST_BARS]
    if pre.empty or post.empty:
        return None
    e, atr = trade["entry"], trade["atr"]
    if atr <= 0 or e <= 0:
        return None
    if trade["side"] == "SHORT":
        ref = float(pre["high"].max())
        ref_i = int(pre["high"].values.argmax())
        pre_move = ref - e
        left = e - float(post["low"].min())
    else:
        ref = float(pre["low"].min())
        ref_i = int(pre["low"].values.argmin())
        pre_move = e - ref
        left = float(post["high"].max()) - e
    pre_move = max(pre_move, 0.0)
    left = max(left, 0.0)
    pre_atr = pre_move / atr
    left_atr = left / atr
    total = pre_atr + left_atr
    share = pre_atr / total if total > 0 else float("nan")
    return {
        "pre_pct": 100.0 * pre_move / e,
        "left_pct": 100.0 * left / e,
        "pre_atr": pre_atr,
        "left_atr": left_atr,
        "share_done": share,
        "bars_since_extreme": len(pre) - ref_i,
        "post_bars": len(post),
    }


def med(x):
    x = [v for v in x if v == v]
    return st.median(x) if x else float("nan")


def avg(x):
    x = [v for v in x if v == v]
    return st.mean(x) if x else float("nan")


def summarize(title, rows, lines):
    lines.append("")
    lines.append("== %s  (n=%d)" % (title, len(rows)))
    if not rows:
        return
    lines.append("median move BEFORE entry: %.2f ATR (%.1f%% of price)" % (
        med([r["pre_atr"] for r in rows]), med([r["pre_pct"] for r in rows])))
    lines.append("median move LEFT after entry (next %d bars): %.2f ATR (%.1f%%)" % (
        POST_BARS, med([r["left_atr"] for r in rows]), med([r["left_pct"] for r in rows])))
    lines.append("median share of the move already done at entry: %.0f%%" % (100 * med([r["share_done"] for r in rows])))
    late = sum(1 for r in rows if r["share_done"] > 0.5)
    lines.append("trades where more than half of the move was already done: %d of %d" % (late, len(rows)))
    for name, grp in (("winners (net R > 0)", [r for r in rows if r["net_r"] > 0]),
                      ("losers (net R <= 0)", [r for r in rows if r["net_r"] <= 0])):
        if grp:
            lines.append("  %s n=%d: median share done %.0f%%, median before %.2f ATR, median left %.2f ATR" % (
                name, len(grp), 100 * med([r["share_done"] for r in grp]),
                med([r["pre_atr"] for r in grp]), med([r["left_atr"] for r in grp])))
    for lo, hi, lab in ((0.0, 0.34, "early   (<34% done)"), (0.34, 0.67, "middle  (34-67% done)"), (0.67, 1.01, "late    (>67% done)")):
        grp = [r for r in rows if lo <= r["share_done"] < hi]
        if grp:
            lines.append("  %s n=%d avg net R %.2f wins %d" % (lab, len(grp), avg([r["net_r"] for r in grp]), sum(1 for r in grp if r["net_r"] > 0)))


def run(base_dir=".", fetcher=None, now=None):
    trades = load_trades(base_dir)
    lines = ["ENTRY TIMING ANALYSIS (read-only)", "trades loaded: %d" % len(trades)]
    if not trades:
        lines.append("no closed trades found")
        return lines
    by_sym = {}
    for t in trades:
        by_sym.setdefault(t["symbol"], []).append(t)
    now_ms = int((now or pd.Timestamp.now(tz="UTC")).timestamp() * 1000)
    frames, failed = {}, []
    for sym, ts in by_sym.items():
        start = int(min(t["entry_ts"] for t in ts).timestamp() * 1000) - (PRE_BARS + 2) * BAR_MS
        end = min(now_ms, int(max(t["exit_ts"] for t in ts).timestamp() * 1000) + (POST_BARS + 2) * BAR_MS)
        try:
            frames[sym] = fetch_range(sym, start, end, fetcher)
        except Exception as e:  # noqa: BLE001
            failed.append("%s: %s" % (sym, e))
    rows = []
    skipped = 0
    for t in trades:
        df = frames.get(t["symbol"])
        m = measure(t, df) if df is not None and not df.empty else None
        if m is None:
            skipped += 1
            continue
        m.update({"path": t["path"], "symbol": t["symbol"], "side": t["side"], "net_r": t["net_r"],
                  "signal_ts": t["signal_ts"], "entry_ts": t["entry_ts"]})
        rows.append(m)
    lines.append("measured: %d, skipped (no candle data): %d" % (len(rows), skipped))
    if failed:
        lines.append("fetch failures: %d" % len(failed))
        lines.extend("  " + f for f in failed[:20])
    summarize("ALL PATHS", rows, lines)
    for path_name, _ in STATE_FILES:
        grp = [r for r in rows if r["path"] == path_name]
        if grp:
            summarize(path_name, grp, lines)
            cnt = {}
            for r in grp:
                cnt[r["signal_ts"]] = cnt.get(r["signal_ts"], 0) + 1
            top = max(cnt, key=cnt.get)
            if cnt[top] >= 3:
                summarize("%s without its biggest cluster (%s, %d trades)" % (path_name, top, cnt[top]),
                          [r for r in grp if r["signal_ts"] != top], lines)
    lines.append("")
    lines.append("DETAIL (path symbol side entry_time before_ATR left_ATR share_done% net_R)")
    for r in sorted(rows, key=lambda x: (x["path"], x["entry_ts"])):
        lines.append("%s %s %s %s %.2f %.2f %.0f %.2f" % (
            r["path"], r["symbol"].replace("USDTM", ""), r["side"], r["entry_ts"].strftime("%m-%d %H:%M"),
            r["pre_atr"], r["left_atr"], 100 * r["share_done"], r["net_r"]))
    return lines


def selftest():
    """Synthetic check: a short entered after a 6-ATR drop with 2 ATR still left, and a long entered at the start."""
    import tempfile
    base = pd.Timestamp("2026-12-01T00:00:00Z")
    n = 120
    ts = [base + pd.Timedelta(hours=4 * i) for i in range(n)]
    price = np.full(n, 100.0)
    for i in range(n):
        if i < 50:
            price[i] = 100.0
        elif i < 80:
            price[i] = 100.0 - (i - 50) * 0.3   # drop of ~9 in 30 bars... then flat-ish
        else:
            price[i] = 100.0 - 9.0 - min(i - 80, 10) * 0.2
    rows = []
    for i, t in enumerate(ts):
        o = price[i]
        c = price[i] - 0.1
        rows.append([int(t.timestamp() * 1000), o, o + 0.2, c - 0.2, c, 100.0])
    atr = 1.5
    entry_i = 80
    entry = rows[entry_i][1]
    d = tempfile.mkdtemp()
    state = {"closed": [{
        "symbol": "TESTUSDTM", "side": "SHORT", "entry": entry, "entry_ts": ts[entry_i].isoformat(),
        "exit_ts": ts[entry_i + 5].isoformat(), "signal_ts": ts[entry_i - 1].isoformat(), "atr": atr,
        "net_r": 1.0, "exit_reason": "TP"}] }
    with open(os.path.join(d, "brt_paper_state.json"), "w", encoding="utf-8") as f:
        json.dump(state, f)

    def fake_fetch(symbol, s, e):
        return [r for r in rows if s <= r[0] <= e]

    lines = run(d, fetcher=fake_fetch, now=ts[-1] + pd.Timedelta(hours=4))
    text = "\n".join(lines)
    assert "measured: 1" in text, text
    df = parse_rows(rows)
    m = measure({"side": "SHORT", "entry": entry, "entry_ts": ts[entry_i], "atr": atr, "path": "X"}, df)
    assert m is not None
    # high in the 30 bars before entry is ~100.2 (flat part) -> before move ~ 100.2 - entry
    assert 5.0 < m["pre_atr"] < 7.5, m
    assert 0.5 < m["left_atr"] < 2.5, m
    assert 0.6 < m["share_done"] < 0.95, m
    # mirrored long
    rows2 = [[r[0], 200.0 - r[1], 200.0 - r[3], 200.0 - r[2], 200.0 - r[4], r[5]] for r in rows]
    m2 = measure({"side": "LONG", "entry": rows2[entry_i][1], "entry_ts": ts[entry_i], "atr": atr, "path": "X"}, parse_rows(rows2))
    assert m2 is not None and abs(m2["share_done"] - m["share_done"]) < 0.1, (m, m2)
    # missing candle -> None, not a crash
    assert measure({"side": "SHORT", "entry": 1.0, "entry_ts": pd.Timestamp("2020-01-01T00:00:00Z"), "atr": 1.0, "path": "X"}, df) is None
    print("SELFTEST OK")
    print(text)


def main():
    if "--selftest" in sys.argv:
        selftest()
        return
    lines = run(".")
    text = "\n".join(lines)
    print(text)
    with open(OUT_FILE, "w", encoding="utf-8") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
