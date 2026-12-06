"""BRT-S MOM-LONG-B (paper). Same entry idea as MOM-LONG (momentum breakout, no retest), but ONLY when the
BTC trend is up: the BTC 4h close of the signal candle must be above the BTC 4h EMA50.
Exit, stop, risk limits are identical to MOM-LONG. If BTC data is missing or fails to load, no signal is given.
Own state file brt_mom_long_b_state.json and Telegram label MOM-LONG-B. Other bots are not touched."""
import numpy as np
import pandas as pd

import brt_mom_long as M

E = M.E
T = M.T
E.STATE_FILE = "brt_mom_long_b_state.json"
T.TAG = "MOM-LONG-B"
BTC_SYMBOL = "XBTUSDTM"
EMA_N = 50

_new_state = E.new_state


def new_state_b():
    st = _new_state()
    st["strategy"] = "brt_mom_long_b_trail_v1"
    return st


E.new_state = new_state_b

_BTC = {"loaded": False, "df": None}


def btc_frame():
    """BTC 4h completed candles with EMA50, loaded once per run. None if unavailable."""
    if _BTC["loaded"]:
        return _BTC["df"]
    _BTC["loaded"] = True
    try:
        now = E.utc_now()
        raw = E.fetch_raw(BTC_SYMBOL, now)
        done = E.completed_only(raw, now)
        if len(done) < 100:
            return None
        done = done.copy().reset_index(drop=True)
        done["ema"] = done["close"].ewm(span=EMA_N, adjust=False).mean()
        _BTC["df"] = done[["ts", "close", "ema"]].set_index("ts")
    except Exception as exc:
        print("BTC_FILTER_UNAVAILABLE", repr(exc))
        _BTC["df"] = None
    return _BTC["df"]


def btc_up(ts):
    b = btc_frame()
    if b is None:
        return False
    t = pd.Timestamp(ts)
    if t.tzinfo is None:
        t = t.tz_localize("UTC")
    if t not in b.index:
        return False
    row = b.loc[t]
    return bool(np.isfinite(row["ema"]) and row["close"] > row["ema"])


def setup_at_b(d, i):
    base = M.setup_at_mom(d, i)
    if base is None:
        return None
    if not btc_up(d["ts"].iloc[i]):
        return None
    return base


E.setup_at = setup_at_b

if __name__ == "__main__":
    E.main()
