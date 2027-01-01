import copy

import pandas as pd

import crypto_signal_bot_brt_short_v1 as E

# ---- LONG off (SHORT only) ----
_orig_setup_at = E.setup_at


MIN_SHORT_BODY_ATR = 0.2  # weak signal candle = skip (live + 11-month test, 2026-12-31)
ALLOWED_ENTRY_HOURS = (8, 12, 16)  # UTC: new SHORT signals only at London open (11:30 Tehran) and London-New York overlap (15:30, 19:30 Tehran)


def setup_at_short_only(d, i):
    r = _orig_setup_at(d, i)
    if r is None or r[0] != -1:
        return None
    try:
        if (pd.Timestamp(d["ts"].iloc[i]) + pd.Timedelta(hours=4)).hour not in ALLOWED_ENTRY_HOURS:
            return None
    except Exception:  # noqa: BLE001
        pass
    try:
        atr = float(d["atr"].iloc[i])
        if atr > 0 and (float(d["open"].iloc[i]) - float(d["close"].iloc[i])) / atr < MIN_SHORT_BODY_ATR:
            return None
    except Exception:  # noqa: BLE001
        pass
    return r


E.setup_at = setup_at_short_only

# ============================================================
# 2026-12-30 rules for the old shorts (main + TRAIL share this file):
# 1) only the 40 big coins may give NEW signals
# 2) at most 2 new signals per 4H run: the 2 with the WIDEST stop
#    (tested on 2 history windows: widest-first was a little better in both)
# 3) because of (2) a burst of many shorts in one candle cannot happen
# Open trades on coins outside the 40 are still followed until they close.
# ============================================================
UNIVERSE = [s + "USDTM" for s in (
    "XBT ETH XRP BNB SOL DOGE ADA TRX AVAX LINK TON SHIB DOT BCH LTC UNI NEAR APT ARB OP SUI HBAR AAVE INJ "
    "FIL TAO HYPE XLM PEPE ATOM ETC ICP RENDER WLD ENA ONDO SEI TIA JUP FET ZEC EGLD VET CAKE").split()]
MAX_PER_RUN = 2
RANK_SIGN = -1  # -1 = widest stop first, 1 = smallest stop first

for _s in UNIVERSE:
    if _s not in E.SYMS:
        E.EXTRA_SYMS.append(_s)
        E.SYMS.append(_s)

_orig_load_state = E.load_state


def load_state_filtered():
    state, is_new = _orig_load_state()
    keep = set(UNIVERSE) | {p.get("symbol") for p in state["open"].values()}
    E.SYMS[:] = [s for s in E.SYMS if s in keep]
    return state, is_new


E.load_state = load_state_filtered

_orig_handle = E.handle_signal
_pending = []


def handle_signal_deferred(state, symbol, d, raw, idx, now):
    if symbol not in UNIVERSE:
        return "OUT_OF_UNIVERSE"
    if symbol in [p.get("symbol") for p in state["open"].values()]:
        return _orig_handle(state, symbol, d, raw, idx, now)
    _pending.append((symbol, d, raw, idx, now))
    return "DEFERRED"


E.handle_signal = handle_signal_deferred


def flush(state):
    if not _pending:
        return
    cands = []
    for symbol, d, raw, idx, now in _pending:
        tmp = copy.deepcopy(state)
        n_out = len(E.OUTBOX)
        res = _orig_handle(tmp, symbol, d, raw, idx, now)
        del E.OUTBOX[n_out:]
        risk = None
        if res == "OPENED":
            new_pos = [p for k, p in tmp["open"].items() if k not in state["open"]]
            if new_pos:
                risk = float(new_pos[0]["risk_pct"])
        cands.append((symbol, d, raw, idx, now, res, risk))
    _pending.clear()
    good = []
    for symbol, d, raw, idx, now, res, risk in cands:
        if res != "OPENED" or risk is None:
            _orig_handle(state, symbol, d, raw, idx, now)  # records the normal reason
        else:
            good.append((risk, symbol, d, raw, idx, now))
    good.sort(key=lambda x: RANK_SIGN * x[0])
    for k, (risk, symbol, d, raw, idx, now) in enumerate(good):
        if k < MAX_PER_RUN:
            _orig_handle(state, symbol, d, raw, idx, now)
        else:
            E.add_missed(state, symbol, d.iloc[idx]["ts"], "NOT_TOP_2", {"risk_pct": round(risk, 5)})


_orig_fingerprint = E.state_fingerprint
_calls = {"n": 0}


def fingerprint_with_flush(state):
    # main() calls this once before the symbol loop and once after it.
    # The second call is the moment to open the chosen signals.
    _calls["n"] += 1
    if _calls["n"] == 2:
        flush(state)
    return _orig_fingerprint(state)


E.state_fingerprint = fingerprint_with_flush

if __name__ == "__main__":
    E.main()
