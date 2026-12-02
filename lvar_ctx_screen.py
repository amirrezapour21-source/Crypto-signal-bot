"""
BRT-S STRUCTURE + SPIKE SCREEN. Questions (fixed BEFORE the run), taken from a trading teacher's rules:
  (a) a trade WITH the coin's own market structure should win more than a trade against it (structure = the last two confirmed swing highs and swing lows of the coin on the 4h chart);
  (b) a trade AGAINST a recent spike should be avoided.
Same signals, same 3 ATR trailing exit, same costs, same 70 coins, same train/test split as lvar_entry_screen.py. Only WHICH signals are taken changes.
Everything uses only bars up to and including the signal bar i (swing points need PIV=5 bars on each side, so the latest usable swing is at bar i-5); entry = next bar open, no look-ahead.
Variants (natural definitions, nothing tuned):
  BOTH    reference = every signal
  ST      full structure: SHORT needs a lower swing high AND a lower swing low (last two confirmed swings of each kind); LONG needs a higher swing high AND a higher swing low
  STH     half structure: SHORT needs only a lower swing high; LONG needs only a higher swing low
  SPK     no counter-spike: skip the signal if in the 12 bars before the signal bar there was a bar with range >= 3 ATR (ATR of the bar before it) that closed AGAINST the trade
          (a bullish spike for a SHORT, a bearish spike for a LONG)
  STSPK   ST and SPK together
Selection rule (fixed in advance): a variant is BETTER than BOTH only if, on BOTH TRAIN (entries 2022-11..2024-12) and TEST (2025-01..2026-10), its average net R is higher,
the removed trades have a negative average net R, and it keeps at least 60% of BOTH's trades. Four variants are tested, so one good number is weak evidence; the forward paper test stays the final judge.
Usage: python lvar_ctx_screen.py [--selftest]
"""
import sys

selftest = "--selftest" in sys.argv[1:]
txt = open("lvar_entry_screen.py", encoding="utf-8").read()
cut = txt.index('sys.argv = ["lvar_entry_screen.py"]')
sys.argv = ["lvar_entry_screen.py"]
ns = {"__name__": "lvar_entry_chain"}
exec(compile(txt[:cut], "lvar_entry_head", "exec"), ns)
src = ns["src"]


def rep(a, b):
    global src
    if src.count(a) != 1:
        raise SystemExit(f"CTX PATCH FAILED (count={src.count(a)}): {a[:70]}")
    src = src.replace(a, b)


CTXFUNC = r'''
SPK_BARS = 12
SPK_ATR = 3.0


def _ctx_nan():
    return {"st_full": float("nan"), "st_half": float("nan"), "spk_ctr": float("nan")}


def ctx_fields(o, h, l, c, atr, i, side):
    """market structure (last two confirmed swing highs / lows) and counter-spike flag at signal bar i; uses bars <= i only.
    side = +1 LONG, -1 SHORT. st_full / st_half / spk_ctr are 1.0 / 0.0 (NaN when there is not enough history)."""
    lo = max(PIV, i - LOOKBACK)
    ph, pl = [], []
    for p in range(lo, i - PIV + 1):
        if h[p] > h[p - PIV:p].max() and h[p] >= h[p + 1:p + PIV + 1].max():
            ph.append(float(h[p]))
        if l[p] < l[p - PIV:p].min() and l[p] <= l[p + 1:p + PIV + 1].min():
            pl.append(float(l[p]))
    out = _ctx_nan()
    if len(ph) >= 2 and len(pl) >= 2:
        if side == -1:
            hi_ok, lo_ok = ph[-1] < ph[-2], pl[-1] < pl[-2]
        else:
            hi_ok, lo_ok = ph[-1] > ph[-2], pl[-1] > pl[-2]
        out["st_full"] = 1.0 if (hi_ok and lo_ok) else 0.0
        out["st_half"] = (1.0 if hi_ok else 0.0) if side == -1 else (1.0 if lo_ok else 0.0)
    if i - SPK_BARS - 1 >= 0:
        flag = 0.0
        for j in range(i - SPK_BARS, i):
            a0 = atr[j - 1]
            if not (np.isfinite(a0) and a0 > 0):
                continue
            if (h[j] - l[j]) >= SPK_ATR * a0 and ((c[j] > o[j]) if side == -1 else (c[j] < o[j])):
                flag = 1.0
                break
        out["spk_ctr"] = flag
    return out


def make_candidates('''
rep("def make_candidates(", CTXFUNC)

rep('"ext_atr": float(side * (c[i] - c[i - EXT_BARS]) / a),',
    '"ext_atr": float(side * (c[i] - c[i - EXT_BARS]) / a), **ctx_fields(o, h, l, c, atr, i, side),')

rep('VARIANTS = ("BOTH", "EXT2", "P1", "P3", "COMBO")', 'VARIANTS = ("BOTH", "ST", "STH", "SPK", "STSPK")')
rep('    "COMBO": lambda x: x["ext_atr"] <= EXT2 and _p1(x) and _p3(x),\n}',
    '    "COMBO": lambda x: x["ext_atr"] <= EXT2 and _p1(x) and _p3(x),\n'
    '    "ST": lambda x: _fin(x["st_full"]) and x["st_full"] >= 1.0,\n'
    '    "STH": lambda x: _fin(x["st_half"]) and x["st_half"] >= 1.0,\n'
    '    "SPK": lambda x: _fin(x["spk_ctr"]) and x["spk_ctr"] < 0.5,\n'
    '    "STSPK": lambda x: _fin(x["st_full"]) and x["st_full"] >= 1.0 and _fin(x["spk_ctr"]) and x["spk_ctr"] < 0.5,\n}')

src = src.replace("lvar_entry_result.txt", "lvar_ctx_result.txt").replace("lvar_entry_trades.csv", "lvar_ctx_trades.csv")
rep('"funding_sum", "touches", "mfe", "tbr_i", "dlt3"]', '"funding_sum", "touches", "mfe", "tbr_i", "dlt3", "st_full", "st_half", "spk_ctr"]')
rep("BRT-S ENTRY-QUALITY SCREEN stage A (long and short,", "BRT-S STRUCTURE + SPIKE SCREEN (variants BOTH/ST/STH/SPK/STSPK; long and short,")

EXTRA2 = r'''
def ctx_diagnostic(taken):
    L = ["", "STRUCTURE / SPIKE DIAGNOSTIC (descriptive only, all trades taken by BOTH, split by the flag; flag=1 means the condition holds)"]
    base = taken["BOTH"]
    for sd in ("SHORT", "LONG"):
        for key, label in (("st_full", "full structure agrees"), ("st_half", "half structure agrees"), ("spk_ctr", "counter-spike in last 12 bars")):
            rows = [x for x in base if x["side"] == sd and _fin(x.get(key, float("nan")))]
            for flag in (1.0, 0.0):
                g = [x for x in rows if x[key] == flag]
                tr, te = split_stats(g)
                L.append(f"  {sd:5s} {label:32s} = {int(flag)}: n={len(g):4d} avgR={_avg([x['r_net'] for x in g]):+.3f} TRAIN {_avg(tr):+.3f} TEST {_avg(te):+.3f}")
    return L


_prev_build_report2 = build_report


def build_report(cands, reg):
    L, taken = _prev_build_report2(cands, reg)
    return L + ctx_diagnostic(taken), taken


# ---------------------------------------------------------------- main run'''
rep("\n# ---------------------------------------------------------------- main run", EXTRA2)

rep("def run_selftest():", "def run_selftest_entry_unused():")
HELP = r'''
def _zigzag(points, n, width=0.5):
    """piecewise-linear close with a fixed half range; points = [(index, price)]"""
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    base = np.interp(np.arange(n), xs, ys)
    return base + width, base - width, base


def run_selftest():
    run_selftest_exit()
    n = 80
    atr1 = np.full(n, 1.0)
    # downtrend structure: highs 120 -> 115, lows 100 -> 95 (swings at bars 10, 20, 30, 40), signal bar 46 (swing at 40 is confirmed by bars 41..45)
    dn = [(0, 110), (10, 120), (20, 100), (30, 115), (40, 95), (60, 98), (79, 98)]
    h, l, c = _zigzag(dn, n)
    o = c.copy()
    f_s = ctx_fields(o, h, l, c, atr1, 46, -1)
    f_l = ctx_fields(o, h, l, c, atr1, 46, +1)
    check(f_s["st_full"] == 1.0 and f_s["st_half"] == 1.0, "downtrend structure agrees with a SHORT (lower high and lower low)")
    check(f_l["st_full"] == 0.0 and f_l["st_half"] == 0.0, "downtrend structure disagrees with a LONG")
    # uptrend mirror
    up = [(0, 110), (10, 100), (20, 120), (30, 105), (40, 125), (60, 120), (79, 120)]
    h2, l2, c2 = _zigzag(up, n)
    g_l = ctx_fields(c2.copy(), h2, l2, c2, atr1, 46, +1)
    g_s = ctx_fields(c2.copy(), h2, l2, c2, atr1, 46, -1)
    check(g_l["st_full"] == 1.0 and g_l["st_half"] == 1.0 and g_s["st_full"] == 0.0 and g_s["st_half"] == 0.0, "uptrend structure agrees with a LONG and disagrees with a SHORT")
    # mixed structure: lower high but HIGHER low -> half structure for SHORT agrees, full does not
    mx = [(0, 110), (10, 120), (20, 95), (30, 115), (40, 100), (60, 104), (79, 104)]
    h3, l3, c3 = _zigzag(mx, n)
    m_s = ctx_fields(c3.copy(), h3, l3, c3, atr1, 46, -1)
    check(m_s["st_half"] == 1.0 and m_s["st_full"] == 0.0, "lower high but higher low: half structure yes, full structure no for a SHORT")
    # not enough swings -> NaN
    flat = np.full(n, 100.0)
    fn = ctx_fields(flat.copy(), flat + 0.1, flat - 0.1, flat, atr1, 46, -1)
    check(not np.isfinite(fn["st_full"]) and not np.isfinite(fn["st_half"]), "no swings gives NaN structure")
    # look-ahead: wrecking all bars after i changes nothing; a not-yet-confirmed swing (bars i-4..i) is ignored
    h4, l4, c4 = h.copy(), l.copy(), c.copy()
    h4[47:] *= 3
    l4[47:] *= 0.2
    c4[47:] *= 2
    w = ctx_fields(c4.copy(), h4, l4, c4, atr1, 46, -1)
    check(all((w[k] == f_s[k]) or (not np.isfinite(w[k]) and not np.isfinite(f_s[k])) for k in f_s), "fields at bar i ignore later bars")
    h5 = h.copy()
    h5[44] = 500.0
    u = ctx_fields(c.copy(), h5, l, c, atr1, 46, -1)
    check(u["st_full"] == f_s["st_full"] and u["st_half"] == f_s["st_half"], "an unconfirmed swing in the last 5 bars is not used")
    h6 = h.copy()
    h6[30] = 125.0
    v = ctx_fields(c.copy(), h6, l, c, atr1, 46, -1)
    check(v["st_half"] == 0.0 and f_s["st_half"] == 1.0, "changing a confirmed swing high changes the structure (test is not blind)")
    # spikes: range >= 3 ATR against the trade within the 12 bars before the signal bar
    base_h, base_l, base_c = np.full(n, 100.5), np.full(n, 99.5), np.full(n, 100.0)
    base_o = base_c.copy()

    def spike(j, rng, bull):
        hh, ll, cc, oo = base_h.copy(), base_l.copy(), base_c.copy(), base_o.copy()
        hh[j], ll[j] = 100.0 + rng / 2, 100.0 - rng / 2
        cc[j] = 100.0 + (rng / 2 if bull else -rng / 2)
        oo[j] = 100.0 - (rng / 2 if bull else -rng / 2)
        return oo, hh, ll, cc
    i = 50
    oo, hh, ll, cc = spike(45, 3.5, True)
    check(ctx_fields(oo, hh, ll, cc, atr1, i, -1)["spk_ctr"] == 1.0 and ctx_fields(oo, hh, ll, cc, atr1, i, +1)["spk_ctr"] == 0.0, "bullish spike is against a SHORT, not against a LONG")
    oo, hh, ll, cc = spike(45, 3.5, False)
    check(ctx_fields(oo, hh, ll, cc, atr1, i, +1)["spk_ctr"] == 1.0 and ctx_fields(oo, hh, ll, cc, atr1, i, -1)["spk_ctr"] == 0.0, "bearish spike is against a LONG, not against a SHORT")
    oo, hh, ll, cc = spike(45, 2.9, True)
    check(ctx_fields(oo, hh, ll, cc, atr1, i, -1)["spk_ctr"] == 0.0, "a bar of 2.9 ATR is not a spike")
    oo, hh, ll, cc = spike(i - 13, 4.0, True)
    check(ctx_fields(oo, hh, ll, cc, atr1, i, -1)["spk_ctr"] == 0.0, "a spike 13 bars before the signal is outside the window")
    oo, hh, ll, cc = spike(i - 12, 4.0, True)
    check(ctx_fields(oo, hh, ll, cc, atr1, i, -1)["spk_ctr"] == 1.0, "a spike exactly 12 bars before the signal is inside the window")
    oo, hh, ll, cc = spike(i, 4.0, True)
    check(ctx_fields(oo, hh, ll, cc, atr1, i, -1)["spk_ctr"] == 0.0, "the signal bar itself is not part of the spike window")
    atr2 = atr1.copy()
    atr2[44] = 2.0
    oo, hh, ll, cc = spike(45, 3.5, True)
    check(ctx_fields(oo, hh, ll, cc, atr2, i, -1)["spk_ctr"] == 0.0, "the spike is measured against the ATR of the bar before it")
    # candidates carry the fields and the variant sets behave
    allc = []
    for seed in (4, 5, 6):
        allc += [dict(x, pair=f"P{seed}") for x in cands_of(walk(seed))]
    check(len(allc) > 30 and all(k in x for x in allc for k in ("st_full", "st_half", "spk_ctr")), f"candidates carry the structure and spike fields ({len(allc)})")
    nb = {v: len([x for x in allc if keep(v, x, {})]) for v in VARIANTS}
    check(nb["BOTH"] == len(allc) and nb["ST"] <= nb["STH"] and nb["STSPK"] <= min(nb["ST"], nb["SPK"]), f"ST <= STH, STSPK <= ST and SPK ({nb})")
    check(any(x["side"] == "LONG" for x in allc) and any(x["side"] == "SHORT" for x in allc), "synthetic candidates include both sides")
    nanc = {"side": "SHORT", "st_full": float("nan"), "st_half": float("nan"), "spk_ctr": float("nan")}
    check(keep("BOTH", nanc, {}) and not any(keep(v, nanc, {}) for v in VARIANTS[1:]), "signals without context data never pass a filter")
    okc = {"side": "SHORT", "st_full": 1.0, "st_half": 1.0, "spk_ctr": 0.0}
    check(all(keep(v, okc, {}) for v in VARIANTS) and not keep("SPK", dict(okc, spk_ctr=1.0), {}) and not keep("ST", dict(okc, st_full=0.0), {}) and keep("STH", dict(okc, st_full=0.0), {}), "variant logic on crafted candidates")
    rep_, taken = build_report(allc, {})
    text = "\n".join(rep_)
    check("ENTRY-QUALITY REPORT" in text and "VERDICT vs BOTH" in text and "STRUCTURE / SPIKE DIAGNOSTIC" in text, "report renders with the structure and spike diagnostic")
    check(all(f"  {v:6s} n=" in text for v in VARIANTS), "every variant appears in the report")
    print(f"ALL CTX-SCREEN SELF-TESTS PASSED ({PASSED} checks)")


if __name__ == "__main__":'''
rep('\n\nif __name__ == "__main__":', HELP)

sys.argv = ["lvar_ctx_screen.py"] + (["--selftest"] if selftest else [])
exec(compile(src, "lvar_ctx_generated", "exec"), {"__name__": "__main__"})
