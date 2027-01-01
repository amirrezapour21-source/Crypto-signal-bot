"""BRT-S V2 (paper only). One path that replaces the weak paths, built from the 3-year replay (Dec 2026).
Rules (all fixed, no tuning):
- Universe: 44 liquid coins only.
- LONG: momentum breakout (4h close above the highest high of the previous 30 candles, green body >= 0.8 ATR)
  ONLY when the BTC 4h close is above BOTH its EMA50 and EMA200 (real bull market). Stop = 1.5 ATR below entry.
  Exit = trailing stop 4 ATR behind the best price, max 60 candles.
- SHORT: the existing break-and-retest short (engine setup). Stop = beyond level/candle high + 0.25 ATR.
  Exit = trailing stop 3 ATR, max 60 candles.
- New signals only at 11:30, 15:30 and 19:30 Tehran time (London open and London-New York overlap).
- Stop distance must be 2%-8% of price, otherwise the signal is skipped.
- At most 2 new signals per 4h candle (smallest stop first). One open position per coin (long and short never together).
- Entry = open of the candle after the signal, only if the bot runs within 90 minutes of that open.
Own state file brt_v2_state.json. Other bots are not touched. Paper only, no real orders."""
import html
import json
import os
import sys

import numpy as np
import pandas as pd

import crypto_signal_bot_brt_short_v1 as E

STATE_FILE = "brt_v2_state.json"
TAG = "V2"
UNIVERSE = [s + "USDTM" for s in (
    "XBT ETH XRP BNB SOL DOGE ADA TRX AVAX LINK TON SHIB DOT BCH LTC UNI NEAR APT ARB OP SUI HBAR AAVE INJ "
    "FIL TAO HYPE XLM PEPE ATOM ETC ICP RENDER WLD ENA ONDO SEI TIA JUP FET ZEC EGLD VET CAKE").split()]
BTC = "XBTUSDTM"
BAR = pd.Timedelta(hours=4)
MAX_PER_CANDLE = 2
RISK_MIN, RISK_MAX = 0.02, 0.08
LONG_STOP_ATR, LONG_TRAIL = 1.5, 4.0
SHORT_TRAIL = 3.0
HOLD = 60
MIN_SHORT_BODY_ATR = 0.2
ALLOWED_ENTRY_HOURS = (8, 12, 16)  # UTC: new signals only at London open (11:30 Tehran) and London-New York overlap (15:30, 19:30 Tehran)
FEE_RT = 0.002
MAX_ENTRY_DELAY_MIN = 90


# ---------------- signals ----------------
def mom_setup(d, i):
    if i < 200:
        return False
    a = float(d["atr"].iloc[i])
    if not (np.isfinite(a) and a > 0):
        return False
    o, c = float(d["open"].iloc[i]), float(d["close"].iloc[i])
    if c <= o or (c - o) < 0.8 * a:
        return False
    return c > float(d["high"].iloc[i - 30:i].max())


def btc_bull(btc_d):
    """True if the last completed BTC close is above EMA50 and EMA200."""
    if btc_d is None or len(btc_d) < 250:
        return False
    cl = btc_d["close"]
    e50 = cl.ewm(span=50, adjust=False).mean().iloc[-1]
    e200 = cl.ewm(span=200, adjust=False).mean().iloc[-1]
    c = cl.iloc[-1]
    return bool(c > e50 and c > e200)


def candidate(symbol, d, bull):
    """Signal on the last row of d (completed candles). Returns dict without entry price, or None."""
    i = len(d) - 1
    a = float(d["atr"].iloc[i])
    if not (np.isfinite(a) and a > 0):
        return None
    if bull and mom_setup(d, i):
        return {"symbol": symbol, "side": "LONG", "atr": a, "kind": "LONG"}
    s = E.setup_at(d, i)
    if s is not None and s[0] == -1:
        # weak signal candle (body in the short direction below 0.2 ATR): skip (live + 11-month test: avg -0.45R, n=74)
        if (float(d["open"].iloc[i]) - float(d["close"].iloc[i])) / a < MIN_SHORT_BODY_ATR:
            return None
        return {"symbol": symbol, "side": "SHORT", "atr": a, "kind": "SHORT", "level": float(s[1]),
                "hi": float(d["high"].iloc[i])}
    return None


def make_position(c, entry, signal_ts, entry_ts):
    a = c["atr"]
    if c["side"] == "LONG":
        sl = entry - LONG_STOP_ATR * a
        trail = LONG_TRAIL
        strategy = "Momentum breakout in bull market (4H) + trailing stop"
    else:
        sl = max(c["hi"], c["level"]) + E.STOP_BUF * a
        trail = SHORT_TRAIL
        strategy = "Break & Retest short (4H) + trailing stop"
    side_n = 1 if c["side"] == "LONG" else -1
    risk = side_n * (entry - sl)
    if not (risk > 0 and RISK_MIN <= risk / entry <= RISK_MAX):
        return None
    return {"id": f"{c['symbol']}|{signal_ts.isoformat()}", "symbol": c["symbol"], "side": c["side"],
            "signal_ts": signal_ts.isoformat(), "entry_ts": entry_ts.isoformat(), "entry": entry, "sl": sl,
            "sl0": sl, "risk": risk, "risk_pct": risk / entry, "atr": a, "trail_atr": trail, "best": entry,
            "bars": 0, "last_bar_ts": None, "strategy": strategy}


# ---------------- monitoring ----------------
def monitor(pos, d):
    """Process every completed candle after last_bar_ts. Returns closed dict or None. Mutates pos."""
    side_n = 1 if pos["side"] == "LONG" else -1
    entry, risk = float(pos["entry"]), float(pos["risk"])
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
        if side_n == 1:
            if pos["bars"] > 1 and o <= sl:
                exit_price = o
            elif lo <= sl:
                exit_price = sl
        else:
            if pos["bars"] > 1 and o >= sl:
                exit_price = o
            elif hi >= sl:
                exit_price = sl
        if exit_price is not None:
            reason = "SL"
        else:
            pos["best"] = max(float(pos["best"]), hi) if side_n == 1 else min(float(pos["best"]), lo)
            a = float(r["atr"]) if "atr" in r else float("nan")
            if np.isfinite(a) and a > 0:
                ns = float(pos["best"]) - side_n * float(pos["trail_atr"]) * a
                pos["sl"] = max(sl, ns) if side_n == 1 else min(sl, ns)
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
    exit_txt = (f"The stop follows price at {pos['trail_atr']:.0f} ATR and moves only in profit direction. "
                f"Max {HOLD} candles.")
    return "\n".join([
        f"📊 <b>{sym_txt(pos['symbol'])}/USDT — SIGNAL ({TAG})</b>", "",
        f"{E.side_icon(pos['side'])} <b>Direction:</b> {pos['side']}",
        f"📈 <b>Strategy:</b> {html.escape(pos['strategy'])}", "",
        f"📍 <b>Entry:</b> <code>{E.fmt_price(pos['entry'])}</code>",
        f"🛑 <b>Initial Stop:</b> <code>{E.fmt_price(pos['sl0'])}</code> ({pos['risk_pct'] * 100:.1f}%)", "",
        f"🎯 <b>Exit:</b> no fixed target. {exit_txt}",
        "⚠️ <b>Risk Level:</b> PAPER TEST", "", "🏦 <b>Exchange:</b> KuCoin Futures",
    ])


def msg_entry(pos):
    return (f"➕ <b>ENTRY EXECUTED ({TAG}) — {sym_txt(pos['symbol'])}/USDT</b>\n\n"
            f"📍 Entry: <code>{E.fmt_price(pos['entry'])}</code>\n"
            f"{E.side_icon(pos['side'])} <b>{pos['side']} ACTIVE</b>\n\n"
            f"🛑 Initial SL: <code>{E.fmt_price(pos['sl0'])}</code>\n"
            f"🎯 Trailing {pos['trail_atr']:.0f} ATR, max {HOLD} candles")


def msg_close(c):
    sym = sym_txt(c["symbol"])
    win = c["net_r"] > 0
    if c["exit_reason"] == "TIMEOUT":
        head = f"⏱️ <b>TIMEOUT ({TAG}) — {sym}/USDT</b>"
    elif win:
        head = f"🏆 <b>TRAILING STOP, PROFIT ({TAG}) — {sym}/USDT</b>"
    else:
        head = f"🛑 <b>STOP LOSS HIT ({TAG}) — {sym}/USDT</b>"
    return (f"{head}\n\n{E.side_icon(c['side'])} {c['side']}\n"
            f"📍 Entry: <code>{E.fmt_price(c['entry'])}</code>\n"
            f"🚪 Exit: <code>{E.fmt_price(c['exit_price'])}</code>\n\n"
            f"📊 Result: {c['result_pct']:+.2f}% ({c['gross_r']:+.2f}R)\n\n"
            f"{'🟢' if win else '🔴'} <b>TRADE CLOSED</b>")


# ---------------- state ----------------
def new_state():
    return {"strategy": "brt_v2", "version": 1, "created_at": E.utc_now().isoformat(), "open": {},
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
            bull = btc_bull(frames[BTC])
            busy = {p["symbol"] for p in state["open"].values()}
            cands = []
            for sym, d in frames.items():
                if sym in busy or sym not in forming or d["ts"].iloc[-1] != signal_ts:
                    continue
                c = candidate(sym, d, bull)
                if c is None:
                    continue
                if entry_ts.hour not in ALLOWED_ENTRY_HOURS:
                    continue
                pos = make_position(c, forming[sym], signal_ts, entry_ts)
                if pos is None:
                    continue
                cands.append(pos)
            cands.sort(key=lambda p: p["risk_pct"])
            for pos in cands[:MAX_PER_CANDLE]:
                state["open"][pos["id"]] = pos
                outbox.append(msg_signal(pos))
                outbox.append(msg_entry(pos))
                opened += 1
            state["last_candle"] = signal_ts.isoformat()
            state["last_regime"] = "bull" if bull else "not_bull"
            state["last_candidates"] = len(cands)
        elif state.get("last_candle") != signal_ts.isoformat() and delay_min > MAX_ENTRY_DELAY_MIN:
            state["skipped"] = (state.get("skipped", []) + [{"candle": signal_ts.isoformat(), "reason": "ENTRY_DELAY_EXCEEDED"}])[-50:]
            state["last_candle"] = signal_ts.isoformat()
    return {"opened": opened, "closed": closed_now, "errors": len(errors), "open": len(state["open"])}


def main():
    state = load_state()
    now = E.utc_now()
    print("BRT-S V2 (paper)", "RUN_TIME_UTC =", now.isoformat(), "| open", len(state["open"]), "closed", len(state["closed"]))
    outbox = []

    def get_raw(sym, n):
        return E.fetch_raw(sym, n)

    res = run_once(state, get_raw, now, outbox)
    print("RESULT", res, "| regime", state.get("last_regime"))
    save_state(state)
    E.OUTBOX.extend(outbox)
    E.send_outbox()
    if res["errors"] > len(UNIVERSE) // 3:
        sys.exit(1)


if __name__ == "__main__":
    main()
