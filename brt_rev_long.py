"""BRT-S REV-LONG (paper, forward test only). LONG reversal after a sharp crash, pre-registered rule (no tuning):
1) CRASH: the lowest low of the last 6 candles (including the signal candle) is at least 4 ATR below the highest high of the 30 candles before that window.
2) FIRST BOUNCE: the previous candle is red, the signal candle is green with a body of at least 0.5 ATR and closes above the previous candle's high.
Entry = next candle open. Initial stop = crash low minus the engine buffer (risk must be 1%-12% of price, else the signal is skipped).
Exit = trailing stop 3 ATR behind the best price, max 60 candles (same as TRAIL). One position per symbol.
Own state file brt_rev_long_state.json and Telegram label REV-LONG. Other bots are not touched."""
import numpy as np

import brt_trail_short as T

E = T.E
E.STATE_FILE = "brt_rev_long_state.json"
T.TAG = "REV-LONG"
WIN, PRIOR, CRASH_ATR, BODY_ATR = 6, 30, 4.0, 0.5

_new_state = E.new_state


def new_state_rev():
    st = _new_state()
    st["strategy"] = "brt_rev_long_trail_v1"
    return st


E.new_state = new_state_rev


def setup_at_rev(d, i):
    if i < WIN + PRIOR + 1:
        return None
    a = float(d["atr"].iloc[i])
    if not (np.isfinite(a) and a > 0):
        return None
    o, c, h = d["open"].to_numpy(float), d["close"].to_numpy(float), d["high"].to_numpy(float)
    lo = d["low"].to_numpy(float)
    if not (c[i] > o[i] and (c[i] - o[i]) >= BODY_ATR * a):
        return None
    if not (c[i - 1] < o[i - 1] and c[i] > h[i - 1]):
        return None
    crash_low = float(lo[i - WIN + 1:i + 1].min())
    prior_high = float(h[i - WIN - PRIOR + 1:i - WIN + 1].max())
    if not (np.isfinite(crash_low) and np.isfinite(prior_high)):
        return None
    if (prior_high - crash_low) < CRASH_ATR * a:
        return None
    return (1, crash_low)


E.setup_at = setup_at_rev


def msg_signal_rev(pos):
    return T.msg_signal_trail(pos).replace("Break &amp; Retest (4H)", "Reversal after crash (4H)")


E.msg_signal = msg_signal_rev

if __name__ == "__main__":
    E.main()
