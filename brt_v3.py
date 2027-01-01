"""BRT-S V3 (paper only). The bot reads the chart structure (swing lows and highs of the last 40 candles) and enters
when a reversal starts, not after several strong candles. Based on rules professional traders agree on (Jan 2027).
All fixed, no tuning.
Rules:
- Universe: 44 liquid coins.
- Market direction (BTC 4h): UP when close > EMA50 and EMA20 > EMA50; DOWN when close < EMA50 and EMA20 < EMA50;
  otherwise FLAT = no new signals at all. LONG only when BTC is UP, SHORT only when BTC is DOWN.
- Swing points: a swing low (high) is a candle whose low (high) is the lowest (highest) of itself and 2 candles on each side.
- LONG = higher low + break: the last swing low is higher than the swing low before it (both inside the last 40 candles).
  The highest high between the two swing lows is the break level. The signal candle is the FIRST candle that closes above it.
  SHORT is the mirror: lower high, then the first close below the lowest low between the two swing highs.
- Signal candle: in trend direction, closes in the top (LONG) or bottom (SHORT) 30% of its range, body >= 0.3 ATR.
- Not late: the signal candle close must be at most 1.0 ATR beyond the break level.
- Entry = open of the next candle (only if the bot runs within 90 minutes of that open). The message also gives a limit
  price (= entry) and a skip price (0.3R beyond the entry) so the trade can be checked by hand before entering.
- Stop = beyond the last swing low (LONG) or swing high (SHORT) +/- 0.25 ATR. Must be 2%-6% of price.
- Room: the nearest previous swing (highest high for LONG / lowest low for SHORT of the 60 candles before the signal)
  must be at least 1.5x the risk away from the entry, otherwise the signal is skipped. A new high/low = no limit.
- Take profit = 3x the risk. After +1R the stop moves to the entry price. Max 30 candles.
- New signals only at 11:30, 15:30 and 19:30 Tehran time (London open and London-New York overlap).
- At most 2 new signals per 4h candle (closest to the break first). One open position per coin.
Own state file brt_v3_state.json. Other bots are not touched. Paper only, no real orders."""
import html
import json
import os
import sys

import numpy as np
import pandas as pd

import crypto_signal_bot_brt_short_v1 as E

STATE_FILE = "brt_v3_state.json"
TAG = "V3"
UNIVERSE = [s + "USDTM" for s in (
    "XBT ETH XRP BNB SOL DOGE ADA TRX AVAX LINK TON SHIB DOT BCH LTC UNI NEAR APT ARB OP SUI HBAR AAVE INJ "
    "FIL TAO HYPE XLM PEPE ATOM ETC ICP RENDER WLD ENA ONDO SEI TIA JUP FET ZEC EGLD VET CAKE").split()]
BTC = "XBTUSDTM"
BAR = pd.Timedelta(hours=4)
ALLOWED_ENTRY_HOURS = (8, 12, 16)  # UTC: London open (11:30 Tehran), London-New York overlap (15:30, 19:30 Tehran)
MAX_PER_CANDLE = 2
RISK_MIN, RISK_MAX = 0.02, 0.06
TP_R = 3.0
BE_R = 1.0
HOLD = 30
MAX_STRETCH_ATR = 1.0
CLOSE_POS = 0.70
MIN_BODY_ATR = 0.3
STOP_BUF = 0.25
STRUCT_LOOKBACK = 40
PIVOT_N = 2
ROOM_LOOKBACK = 60
ROOM_MIN_R = 1.5
LIMIT_SKIP_R = 0.3
FEE_RT = 0.002
MAX_ENTRY_DELAY_MIN = 90


# ---------------- signals ----------------
def add_ema(d):
    d = d.copy()
    d["e20"] = d["close"].ewm(span=20, adjust=False).mean()
    d["e50"] = d["close"].ewm(span=50, adjust=False).mean()
    return d


def btc_trend(btc_d):
    """'up', 'down' or 'flat' from the last completed BTC 4h candle."""
    if btc_d is None or len(btc_d) < 120:
        return "flat"
    x = add_ema(btc_d)
    c, e20, e50 = float(x["close"].iloc[-1]), float(x["e20"].iloc[-1]), float(x["e50"].iloc[-1])
    if c > e50 and e20 > e50:
        return "up"
    if c < e50 and e20 < e50:
        return "down"
    return "flat"


def pivots(x, i):
    """Swing lows and highs among candles i-STRUCT_LOOKBACK .. i-PIVOT_N (each needs PIVOT_N candles on both sides)."""
    lows, highs = [], []
    lo_arr, hi_arr = x["low"].to_numpy(), x["high"].to_numpy()
    for j in range(max(PIVOT_N, i - STRUCT_LOOKBACK), i - PIVOT_N + 1):
        lo_w = lo_arr[j - PIVOT_N:j + PIVOT_N + 1]
        hi_w = hi_arr[j - PIVOT_N:j + PIVOT_N + 1]
        if lo_arr[j] == lo_w.min() and lo_arr[j] < lo_arr[j - PIVOT_N:j].min():
            lows.append(j)
        if hi_arr[j] == hi_w.max() and hi_arr[j] > hi_arr[j - PIVOT_N:j].max():
            highs.append(j)
    return lows, highs


def candidate(symbol, d, btc_tr):
    """Signal on the last row of d (completed candles). Returns dict without entry price, or None."""
    if btc_tr not in ("up", "down") or len(d) < 120:
        return None
    x = d.reset_index(drop=True)
    i = len(x) - 1
    a = float(x["atr"].iloc[i])
    if not (np.isfinite(a) and a > 0):
        return None
    o, h, l, c = (float(x[k].iloc[i]) for k in ("open", "high", "low", "close"))
    rng = h - l
    if not (rng > 0):
        return None
    lows, highs = pivots(x, i)
    if btc_tr == "up":
        if len(lows) < 2:
            return None
        p1, p2 = lows[-2], lows[-1]
        low2 = float(x["low"].iloc[p2])
        if not (low2 > float(x["low"].iloc[p1]) and p2 - p1 >= 3):
            return None
        if float(x["low"].iloc[p2 + 1:i + 1].min()) <= low2:
            return None
        level = float(x["high"].iloc[p1:p2 + 1].max())
        if not (c > level and float(x["close"].iloc[p2 + 1:i].max()) <= level):
            return None
        if not (c > o and (c - l) / rng >= CLOSE_POS and (c - o) >= MIN_BODY_ATR * a):
            return None
        if c - level > MAX_STRETCH_ATR * a:
            return None
        return {"symbol": symbol, "side": "LONG", "atr": a, "stop": low2 - STOP_BUF * a,
                "stretch": (c - level) / a, "break_level": level,
                "room_level": float(x["high"].iloc[max(0, i - ROOM_LOOKBACK):i].max())}
    if len(highs) < 2:
        return None
    p1, p2 = highs[-2], highs[-1]
    high2 = float(x["high"].iloc[p2])
    if not (high2 < float(x["high"].iloc[p1]) and p2 - p1 >= 3):
        return None
    if float(x["high"].iloc[p2 + 1:i + 1].max()) >= high2:
        return None
    level = float(x["low"].iloc[p1:p2 + 1].min())
    if not (c < level and float(x["close"].iloc[p2 + 1:i].min()) >= level):
        return None
    if not (c < o and (h - c) / rng >= CLOSE_POS and (o - c) >= MIN_BODY_ATR * a):
        return None
    if level - c > MAX_STRETCH_ATR * a:
        return None
    return {"symbol": symbol, "side": "SHORT", "atr": a, "stop": high2 + STOP_BUF * a,
            "stretch": (level - c) / a, "break_level": level,
            "room_level": float(x["low"].iloc[max(0, i - ROOM_LOOKBACK):i].min())}


def make_position(c, entry, signal_ts, entry_ts):
    side_n = 1 if c["side"] == "LONG" else -1
    sl = float(c["stop"])
    risk = side_n * (entry - sl)
    if not (risk > 0 and RISK_MIN <= risk / entry <= RISK_MAX):
        return None
    level = float(c["room_level"])
    room = side_n * (level - entry)  # distance from the entry to the previous swing; <= 0 means a new high/low
    if 0 < room < ROOM_MIN_R * risk:
        return None
    tp = entry + side_n * TP_R * risk
    return {"id": f"{c['symbol']}|{signal_ts.isoformat()}", "symbol": c["symbol"], "side": c["side"],
            "signal_ts": signal_ts.isoformat(), "entry_ts": entry_ts.isoformat(), "entry": entry, "sl": sl,
            "sl0": sl, "tp": tp, "risk": risk, "risk_pct": risk / entry, "atr": c["atr"], "be": False,
            "bars": 0, "last_bar_ts": None, "stretch": c["stretch"],
            "strategy": ("Structure break: higher low + breakout (4H)" if c["side"] == "LONG"
                         else "Structure break: lower high + breakdown (4H)")}


# ---------------- monitoring ----------------
def monitor(pos, d):
    """Process every completed candle after last_bar_ts. Returns closed dict or None. Mutates pos."""
    side_n = 1 if pos["side"] == "LONG" else -1
    entry, risk, tp = float(pos["entry"]), float(pos["risk"]), float(pos["tp"])
    entry_ts = pd.Timestamp(pos["entry_ts"])
    last = pd.Timestamp(pos["last_bar_ts"]) if pos["last_bar_ts"] else None
    for _, r in d.iterrows():
        ts = r["ts"]
        if ts < entry_ts or (last is not None and ts <= last):
            continue
        pos["bars"] = int(pos["bars"]) + 1
        pos["last_bar_ts"] = ts.isoformat()
        o, hi, lo, cl = float(r["open"]), float(r["high"]), float(r["low"]), float(r["close"])
        sl = float(pos["sl"])
        exit_price = reason = None
        stop_name = "BE" if pos["be"] else "SL"
        if side_n == 1:
            if pos["bars"] > 1 and o <= sl:
                exit_price, reason = o, stop_name
            elif lo <= sl:
                exit_price, reason = sl, stop_name
            elif pos["bars"] > 1 and o >= tp:
                exit_price, reason = o, "TP"
            elif hi >= tp:
                exit_price, reason = tp, "TP"
        else:
            if pos["bars"] > 1 and o >= sl:
                exit_price, reason = o, stop_name
            elif hi >= sl:
                exit_price, reason = sl, stop_name
            elif pos["bars"] > 1 and o <= tp:
                exit_price, reason = o, "TP"
            elif lo <= tp:
                exit_price, reason = tp, "TP"
        if reason is None:
            if not pos["be"]:
                reached = (hi >= entry + BE_R * risk) if side_n == 1 else (lo <= entry - BE_R * risk)
                if reached:
                    pos["be"] = True
                    pos["sl"] = entry
            if pos["bars"] >= HOLD:
                exit_price, reason = cl, "TIMEOUT"
        if reason is not None:
            gross_r = side_n * (exit_price - entry) / risk
            net_r = gross_r - FEE_RT / (risk / entry)
            c = dict(pos)
            c.update({"exit_ts": ts.isoformat(), "exit_price": exit_price, "exit_reason": reason,
                      "gross_r": gross_r, "net_r": net_r, "bars_held": pos["bars"],
                      "result_pct": side_n * (exit_price - entry) / entry * 100})
            return c
    return None


# ---------------- messages ----------------
def sym_txt(symbol):
    return html.escape(E.tg_symbol(symbol))


def msg_signal(pos):
    side_n = 1 if pos["side"] == "LONG" else -1
    tp_pct = side_n * (pos["tp"] - pos["entry"]) / pos["entry"] * 100
    skip_price = pos["entry"] + side_n * LIMIT_SKIP_R * pos["risk"]
    return "\n".join([
        f"📊 <b>{sym_txt(pos['symbol'])}/USDT — SIGNAL ({TAG})</b>", "",
        f"{E.side_icon(pos['side'])} <b>Direction:</b> {pos['side']}",
        f"📈 <b>Strategy:</b> {html.escape(pos['strategy'])}", "",
        f"📍 <b>Entry:</b> <code>{E.fmt_price(pos['entry'])}</code>",
        f"🛑 <b>Stop Loss:</b> <code>{E.fmt_price(pos['sl0'])}</code> ({pos['risk_pct'] * 100:.1f}%)", "",
        "🎯 <b>Take Profit:</b>",
        f"TP ({TP_R:.0f}R) → <code>{E.fmt_price(pos['tp'])}</code> (+{tp_pct:.1f}%)", "",
        f"⚖️ <b>Risk/Reward:</b> 1:{TP_R:.2f}",
        f"🧾 <b>Limit order:</b> set a limit at the Entry price. Skip if price already moved past <code>{E.fmt_price(skip_price)}</code>.",
        f"🔒 After +{BE_R:.0f}R the stop moves to the entry price. Max {HOLD} candles.",
        "⚠️ <b>Risk Level:</b> PAPER TEST", "", "🏦 <b>Exchange:</b> KuCoin Futures",
    ])


def msg_entry(pos):
    return (f"➕ <b>ENTRY EXECUTED ({TAG}) — {sym_txt(pos['symbol'])}/USDT</b>\n\n"
            f"📍 Entry: <code>{E.fmt_price(pos['entry'])}</code>\n"
            f"{E.side_icon(pos['side'])} <b>{pos['side']} ACTIVE</b>\n\n"
            f"🎯 TP ({TP_R:.0f}R): <code>{E.fmt_price(pos['tp'])}</code>\n"
            f"🛑 SL: <code>{E.fmt_price(pos['sl0'])}</code>")


def msg_close(c):
    sym = sym_txt(c["symbol"])
    win = c["net_r"] > 0
    if c["exit_reason"] == "TP":
        head = f"🏆 <b>TP HIT ({TAG}) — {sym}/USDT</b>"
    elif c["exit_reason"] == "BE":
        head = f"⚖️ <b>STOP AT ENTRY, NO LOSS ({TAG}) — {sym}/USDT</b>"
    elif c["exit_reason"] == "TIMEOUT":
        head = f"⏱️ <b>TIMEOUT ({TAG}) — {sym}/USDT</b>"
    else:
        head = f"🛑 <b>STOP LOSS HIT ({TAG}) — {sym}/USDT</b>"
    return (f"{head}\n\n{E.side_icon(c['side'])} {c['side']}\n"
            f"📍 Entry: <code>{E.fmt_price(c['entry'])}</code>\n"
            f"🚪 Exit: <code>{E.fmt_price(c['exit_price'])}</code>\n\n"
            f"📊 Result: {c['result_pct']:+.2f}% ({c['gross_r']:+.2f}R)\n\n"
            f"{'🟢' if win else '🔴'} <b>TRADE CLOSED</b>")


# ---------------- state ----------------
def new_state():
    return {"strategy": "brt_v3", "version": 1, "created_at": E.utc_now().isoformat(), "open": {},
            "closed": [], "errors": [], "last_candle": None, "skipped": []}


def load_state():
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, encoding="utf-8") as f:
            return json.load(f)
    return new_state()


def save_state(state):
    tmp = STATE_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, sort_keys=True)
        f.write("\n")
    os.replace(tmp, STATE_FILE)


# ---------------- one run ----------------
def run_once(state, get_raw, now, outbox):
    """get_raw(symbol, now) -> raw candles DataFrame (including the forming candle). Pure logic, no network here."""
    frames, forming, errors = {}, {}, []
    for sym in UNIVERSE:
        try:
            raw = get_raw(sym, now)
            done = E.completed_only(raw, now)
            ok, status = E.check_contiguous(done)
            if not ok:
                raise RuntimeError(status)
            frames[sym] = E.prepare(done)
            cut = pd.Timestamp(now).floor("4h")
            fr = raw[raw["ts"] == cut]
            if len(fr) == 1:
                forming[sym] = float(fr.iloc[0]["open"])
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{sym}:{str(exc)[:60]}")
    if errors:
        state["errors"] = (state.get("errors", []) + [{"at": pd.Timestamp(now).isoformat(), "items": errors}])[-20:]
    # 1) monitor open positions
    closed_now = 0
    for pid, pos in list(state["open"].items()):
        d = frames.get(pos["symbol"])
        if d is None:
            continue
        c = monitor(pos, d)
        if c is not None:
            state["closed"].append(c)
            del state["open"][pid]
            outbox.append(msg_close(c))
            closed_now += 1
    state["closed"] = state["closed"][-5000:]
    # 2) new signals on the last completed candle
    opened = 0
    if BTC in frames and frames:
        last_ts = max(d["ts"].iloc[-1] for d in frames.values())
        signal_ts = pd.Timestamp(last_ts)
        entry_ts = signal_ts + BAR
        delay_min = (pd.Timestamp(now) - entry_ts).total_seconds() / 60.0
        if state.get("last_candle") != signal_ts.isoformat() and 0 <= delay_min <= MAX_ENTRY_DELAY_MIN:
            trend = btc_trend(frames[BTC])
            busy = {p["symbol"] for p in state["open"].values()}
            cands = []
            if entry_ts.hour in ALLOWED_ENTRY_HOURS:
                for sym, d in frames.items():
                    if sym in busy or sym not in forming or d["ts"].iloc[-1] != signal_ts:
                        continue
                    c = candidate(sym, d, trend)
                    if c is None:
                        continue
                    pos = make_position(c, forming[sym], signal_ts, entry_ts)
                    if pos is None:
                        continue
                    cands.append(pos)
            cands.sort(key=lambda p: p["stretch"])
            for pos in cands[:MAX_PER_CANDLE]:
                state["open"][pos["id"]] = pos
                outbox.append(msg_signal(pos))
                outbox.append(msg_entry(pos))
                opened += 1
            state["last_candle"] = signal_ts.isoformat()
            state["last_regime"] = trend
            state["last_candidates"] = len(cands)
        elif state.get("last_candle") != signal_ts.isoformat() and delay_min > MAX_ENTRY_DELAY_MIN:
            state["skipped"] = (state.get("skipped", []) + [{"candle": signal_ts.isoformat(), "reason": "ENTRY_DELAY_EXCEEDED"}])[-50:]
            state["last_candle"] = signal_ts.isoformat()
    return {"opened": opened, "closed": closed_now, "errors": len(errors), "open": len(state["open"])}


def main():
    state = load_state()
    now = E.utc_now()
    print("BRT-S V3 (paper)", "RUN_TIME_UTC =", now.isoformat(), "| open", len(state["open"]), "closed", len(state["closed"]))
    outbox = []

    def get_raw(sym, n):
        return E.fetch_raw(sym, n)

    res = run_once(state, get_raw, now, outbox)
    print("RESULT", res, "| BTC trend", state.get("last_regime"))
    save_state(state)
    E.OUTBOX.extend(outbox)
    E.send_outbox()
    if res["errors"] > len(UNIVERSE) // 3:
        sys.exit(1)


if __name__ == "__main__":
    main()
