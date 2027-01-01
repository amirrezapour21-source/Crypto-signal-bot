"""BRT-S V3 (paper only). Trend pullback entries, built from the rules that Al Brooks and other professional
traders agree on (Jan 2027). All fixed, no tuning.
Rules:
- Universe: 44 liquid coins.
- Market direction (BTC 4h): UP when close > EMA50 and EMA20 > EMA50; DOWN when close < EMA50 and EMA20 < EMA50;
  otherwise FLAT = no new signals at all. LONG only when BTC is UP, SHORT only when BTC is DOWN.
- The coin itself must trade in the same direction (LONG: close > EMA50, EMA20 > EMA50, EMA20 rising; SHORT mirrored).
- Pullback: within the last 6 candles price touched the EMA20 zone (within 0.5 ATR), at least 2 of the 5 candles before
  the signal candle went against the trend, and the pullback did not go deeper than 1 ATR beyond the EMA50.
- Signal candle: in trend direction, closes in the top (LONG) or bottom (SHORT) 30% of its range, body >= 0.3 ATR.
- Not late: signal candle close must be at most 1.5 ATR away from the EMA20.
- Entry = open of the next candle (only if the bot runs within 90 minutes of that open).
- Stop = beyond the pullback extreme (lowest low / highest high of the last 6 candles) +/- 0.25 ATR. Must be 2%-8% of price.
- Take profit = 3x the risk. After +1R the stop moves to the entry price. Max 30 candles.
- New signals only at 11:30, 15:30 and 19:30 Tehran time (London open and London-New York overlap).
- At most 2 new signals per 4h candle (least stretched first). One open position per coin.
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
RISK_MIN, RISK_MAX = 0.02, 0.08
TP_R = 3.0
BE_R = 1.0
HOLD = 30
TOUCH_ATR = 0.5
MAX_STRETCH_ATR = 1.5
CLOSE_POS = 0.70
MIN_BODY_ATR = 0.3
STOP_BUF = 0.25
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


def candidate(symbol, d, btc_tr):
    """Signal on the last row of d (completed candles). Returns dict without entry price, or None."""
    if btc_tr not in ("up", "down") or len(d) < 120:
        return None
    x = add_ema(d)
    i = len(x) - 1
    a = float(x["atr"].iloc[i])
    if not (np.isfinite(a) and a > 0):
        return None
    o, h, l, c = (float(x[k].iloc[i]) for k in ("open", "high", "low", "close"))
    e20, e50 = float(x["e20"].iloc[i]), float(x["e50"].iloc[i])
    e20_before = float(x["e20"].iloc[i - 3])
    rng = h - l
    if not (rng > 0):
        return None
    win = x.iloc[i - 5:i + 1]
    prev = x.iloc[i - 5:i]
    if btc_tr == "up":
        if not (e20 > e50 and c > e50 and e20 > e20_before):
            return None
        if not (c > o and (c - l) / rng >= CLOSE_POS and (c - o) >= MIN_BODY_ATR * a):
            return None
        low_min = float(win["low"].min())
        if low_min > e20 + TOUCH_ATR * a:
            return None
        if int((prev["close"] < prev["open"]).sum()) < 2:
            return None
        if low_min < e50 - a:
            return None
        if c - e20 > MAX_STRETCH_ATR * a:
            return None
        return {"symbol": symbol, "side": "LONG", "atr": a, "stop": low_min - STOP_BUF * a,
                "stretch": abs(c - e20) / a}
    if not (e20 < e50 and c < e50 and e20 < e20_before):
        return None
    if not (c < o and (h - c) / rng >= CLOSE_POS and (o - c) >= MIN_BODY_ATR * a):
        return None
    high_max = float(win["high"].max())
    if high_max < e20 - TOUCH_ATR * a:
        return None
    if int((prev["close"] > prev["open"]).sum()) < 2:
        return None
    if high_max > e50 + a:
        return None
    if e20 - c > MAX_STRETCH_ATR * a:
        return None
    return {"symbol": symbol, "side": "SHORT", "atr": a, "stop": high_max + STOP_BUF * a,
            "stretch": abs(c - e20) / a}


def make_position(c, entry, signal_ts, entry_ts):
    side_n = 1 if c["side"] == "LONG" else -1
    sl = float(c["stop"])
    risk = side_n * (entry - sl)
    if not (risk > 0 and RISK_MIN <= risk / entry <= RISK_MAX):
        return None
    tp = entry + side_n * TP_R * risk
    return {"id": f"{c['symbol']}|{signal_ts.isoformat()}", "symbol": c["symbol"], "side": c["side"],
            "signal_ts": signal_ts.isoformat(), "entry_ts": entry_ts.isoformat(), "entry": entry, "sl": sl,
            "sl0": sl, "tp": tp, "risk": risk, "risk_pct": risk / entry, "atr": c["atr"], "be": False,
            "bars": 0, "last_bar_ts": None, "stretch": c["stretch"],
            "strategy": "Trend pullback to EMA20 (4H)"}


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
    return "\n".join([
        f"📊 <b>{sym_txt(pos['symbol'])}/USDT — SIGNAL ({TAG})</b>", "",
        f"{E.side_icon(pos['side'])} <b>Direction:</b> {pos['side']}",
        f"📈 <b>Strategy:</b> {html.escape(pos['strategy'])}", "",
        f"📍 <b>Entry:</b> <code>{E.fmt_price(pos['entry'])}</code>",
        f"🛑 <b>Stop Loss:</b> <code>{E.fmt_price(pos['sl0'])}</code> ({pos['risk_pct'] * 100:.1f}%)", "",
        "🎯 <b>Take Profit:</b>",
        f"TP ({TP_R:.0f}R) → <code>{E.fmt_price(pos['tp'])}</code> (+{tp_pct:.1f}%)", "",
        f"⚖️ <b>Risk/Reward:</b> 1:{TP_R:.2f}",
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
