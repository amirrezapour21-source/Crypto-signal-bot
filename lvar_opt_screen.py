"""
BRT-S OPTIMISATION SCREEN (exit management only). Same 4h break-and-retest ENTRIES as the live bot (same 70 coins, 4 years, costs, one position per coin, max 8 open).
Pre-registered question (fixed BEFORE the run): the live paper results show trades that reach profit and then reverse to the stop, and the user asked for a fixed take-profit.
Which exit rule keeps more of the winners? Variants (nothing else is tuned):
  R2    reference = live bot (stop, fixed 2R target, 30 bars)
  TRAIL stop trails 3 ATR behind the best price, 60 bars (previous best, same as lvar_exit_screen.py TRAIL)
  TR2 / TR25 / TR4 / TR5   the same trailing stop with 2 / 2.5 / 4 / 5 ATR
  TP6   fixed take-profit at +6% of the ENTRY PRICE (the user's request), stop unchanged, 30 bars
  TP6T  half the position closes at +6% of price, the rest keeps a 3 ATR trailing stop (never below the entry), 60 bars (extra fee 0.05% for the second exit)
Steps inside one bar: current stop first (gap = open), then target, then the stop move (conservative, 4h bars hide intrabar order).
Selection rule (fixed in advance, applied offline to the trade files): choose on TRAIN = entries 2022-11..2024-12 only, then confirm on TEST = 2025-01..2026-10.
A variant is only called better than the reference if it is better on BOTH periods. Eight variants are tested, so one good number is weak evidence.
Usage: python lvar_opt_screen.py R2|TRAIL|TR2|TR25|TR4|TR5|TP6|TP6T [--selftest]
"""
import sys

args = [a for a in sys.argv[1:] if not a.startswith("--")]
TAGS = ("R2", "TRAIL", "TR2", "TR25", "TR4", "TR5", "TP6", "TP6T")
if len(args) != 1 or args[0] not in TAGS:
    raise SystemExit("usage: python lvar_opt_screen.py R2|TRAIL|TR2|TR25|TR4|TR5|TP6|TP6T [--selftest]")
TAG = args[0]
selftest = "--selftest" in sys.argv[1:]
src = open("lvar_brt_screen.py", encoding="utf-8").read()


def rep(a, b):
    global src
    if src.count(a) != 1:
        raise SystemExit(f"PATCH FAILED (count={src.count(a)}): {a[:60]}")
    src = src.replace(a, b)


EXIT = r'''
EXIT_TAG = "__TAG__"
HOLD_TRAIL, HALF_FEE, TP_PCT = 60, 0.0005, 0.06
TRAIL_MULT = {"TRAIL": 3.0, "TR2": 2.0, "TR25": 2.5, "TR4": 4.0, "TR5": 5.0, "TP6T": 3.0}


def stop_px(o, h, l, m, k, s, stop):
    if s == 1:
        if m > k and o[m] <= stop:
            return o[m]
        if l[m] <= stop:
            return stop
    else:
        if m > k and o[m] >= stop:
            return o[m]
        if h[m] >= stop:
            return stop
    return None


def exit_sim(o, h, l, c, k, s, entry, stop0, target, hold, atr):
    """returns (r_gross, exit_bar, reason, mfe_in_R) or None"""
    risk = s * (entry - stop0)
    if risk <= 0:
        return None
    n = len(c)
    if EXIT_TAG == "R2":
        res = F.sim(o, h, l, c, k, s, entry, stop0, target, hold)
        out = None if res is None else (res[0], res[1], res[2])
    elif EXIT_TAG == "TP6":
        res = F.sim(o, h, l, c, k, s, entry, stop0, entry * (1 + s * TP_PCT), hold)
        out = None if res is None else (res[0], res[1], res[2])
    else:
        mult = TRAIL_MULT[EXIT_TAG]
        end = min(n - 1, k + HOLD_TRAIL - 1)
        tp = entry * (1 + s * TP_PCT)
        stop, half, best, r_tp, out = stop0, False, entry, 0.0, None
        for m in range(k, end + 1):
            px = stop_px(o, h, l, m, k, s, stop)
            if px is not None:
                r = s * (px - entry) / risk
                out = ((0.5 * r_tp + 0.5 * r) if half else r, m, "SL")
                break
            if EXIT_TAG == "TP6T" and not half and ((s == 1 and h[m] >= tp) or (s == -1 and l[m] <= tp)):
                half, r_tp = True, s * (tp - entry) / risk
                stop = max(stop, entry) if s == 1 else min(stop, entry)
            best = max(best, h[m]) if s == 1 else min(best, l[m])
            if np.isfinite(atr[m]):
                stop = max(stop, best - mult * atr[m]) if s == 1 else min(stop, best + mult * atr[m])
            if m == end:
                r = s * (c[m] - entry) / risk
                out = ((0.5 * r_tp + 0.5 * r) if half else r, m, "TIME")
        if out is not None and half:
            out = (out[0] - HALF_FEE * entry / risk, out[1], out[2])
    if out is None:
        return None
    seg_h, seg_l = h[k:out[1] + 1], l[k:out[1] + 1]
    mfe = (seg_h.max() - entry) / risk if s == 1 else (entry - seg_l.min()) / risk
    return out[0], out[1], out[2], float(mfe)


def giveback(rows):
    L = ["", "GIVE-BACK ANALYSIS (taken trades, mfe = best unrealised profit in R before the exit)"]
    if not rows:
        return L + ["  no trades"]
    for th in (0.5, 1.0, 1.5):
        g = [x for x in rows if x["mfe"] >= th]
        sl = sum(1 for x in g if x["reason"] == "SL")
        L.append(f"  touched +{th:.1f}R: {len(g)} of {len(rows)} trades ({100 * len(g) / len(rows):.0f}%) | of those ended in SL: {sl} ({100 * sl / max(len(g), 1):.0f}%) | avg final net R {np.mean([x['r_net'] for x in g]) if g else 0:+.3f}")
    return L


_orig_build_report = build_report


def build_report(cands, reg):
    L, taken = _orig_build_report(cands, reg)
    return L + giveback(taken["SHORT"]) + giveback(taken["BASE"]), taken


# ---------------------------------------------------------------- main run'''
rep("\n# ---------------------------------------------------------------- main run", EXIT.replace("__TAG__", TAG))
rep("res = F.sim(o, h, l, c, k, side, entry, stop, target, HOLD)", "res = exit_sim(o, h, l, c, k, side, entry, stop, target, HOLD, atr)")
rep('"funding_sum": fsum, "touches": int(npv),', '"funding_sum": fsum, "touches": int(npv), "mfe": float(res[3]),')
rep('VARIANTS = ("BASE", "REG", "EXT", "CAP", "ALL")', 'VARIANTS = ("BASE", "SHORT")')
rep('''    if variant == "BASE":
        return True
''', '''    if variant == "BASE":
        return True
    if variant == "SHORT":
        return x["side"] == "SHORT"
''')
src = src.replace("lvar_brt_screen_result.txt", f"lvar_opt_{TAG}_result.txt").replace("lvar_brt_screen_trades.csv", f"lvar_opt_{TAG}_trades.csv")
src = src.replace('L = ["BRT-S SCREEN BACKTEST - break+retest with market-direction / no-chasing / stop-cap filters, 4h bars',
                  f'L = ["BRT-S OPTIMISATION SCREEN variant {TAG} (exit rules: R2 live, TRAIL/TR2/TR25/TR4/TR5 trailing ATR multiple, TP6 fixed +6% of price, TP6T half at +6% then trailing) - same entries, only the exit differs, 4h bars')

a = src.index("def run_selftest():")
b = src.index('\n\nif __name__ == "__main__":')
src = src[:a] + '''def run_selftest():
    n = 14
    atr = np.full(n, 1.0)
    z = np.full(n, 100.0)

    def bars(s):
        o, h, l, c = z.copy(), z + 0.2, z - 0.2, z.copy()
        return o, h, l, c

    def ref_trail(o, h, l, c, k, s, entry, stop0, mult, hold, atr_):
        # the ORIGINAL trailing logic (lvar_exit_screen.py TRAIL), written independently as a reference
        risk = s * (entry - stop0)
        end = min(len(c) - 1, k + hold - 1)
        stop, best = stop0, entry
        for m in range(k, end + 1):
            if s == 1:
                if m > k and o[m] <= stop:
                    return (o[m] - entry) / risk, m
                if l[m] <= stop:
                    return (stop - entry) / risk, m
                best = max(best, h[m])
                stop = max(stop, best - mult * atr_[m])
            else:
                if m > k and o[m] >= stop:
                    return (entry - o[m]) / risk, m
                if h[m] >= stop:
                    return (entry - stop) / risk, m
                best = min(best, l[m])
                stop = min(stop, best + mult * atr_[m])
            if m == end:
                return s * (c[m] - entry) / risk, m
        return None

    for s in (1, -1):
        stop0 = 100 - 2 * s
        # A. straight to the stop = -1R for every variant
        o, h, l, c = bars(s)
        (l if s == 1 else h)[2] = 97.0 if s == 1 else 103.0
        r = exit_sim(o, h, l, c, 1, s, 100.0, stop0, 100 + 4 * s, 5, atr)
        want_a = -1.0
        if EXIT_TAG in TRAIL_MULT:   # a trailing stop may already have moved up by bar 2 (best price of the flat bar 1 is entry + 0.2)
            m_a = TRAIL_MULT[EXIT_TAG]
            st1 = max(stop0, 100.2 - m_a) if s == 1 else min(stop0, 99.8 + m_a)
            want_a = s * (st1 - 100.0) / 2.0
        check(r is not None and abs(r[0] - want_a) < 1e-9 and r[2] == "SL", f"stop in bar 2, side {s}, tag {EXIT_TAG}: want {want_a} got {r}")
        # B. TP6: price +6% is hit in bar 3 -> 3R when the stop distance is 2
        if EXIT_TAG == "TP6":
            o, h, l, c = bars(s)
            (h if s == 1 else l)[3] = 106.5 if s == 1 else 93.5
            r = exit_sim(o, h, l, c, 1, s, 100.0, stop0, 100 + 4 * s, 5, atr)
            check(r is not None and abs(r[0] - 3.0) < 1e-9 and r[2] == "TP" and r[1] == 3, f"TP6 +6% = 3R, side {s} (got {r})")
            o, h, l, c = bars(s)
            (h if s == 1 else l)[3] = 105.5 if s == 1 else 94.5   # only +5.5%: no target
            r = exit_sim(o, h, l, c, 1, s, 100.0, stop0, 100 + 4 * s, 5, atr)
            check(r is not None and r[2] == "TIME", f"TP6 not reached = time exit, side {s} (got {r})")
        # C. trailing variants: best price 110, trail m ATR, price then falls through the stop
        if EXIT_TAG in TRAIL_MULT and EXIT_TAG != "TP6T":
            m_ = TRAIL_MULT[EXIT_TAG]
            o, h, l, c = bars(s)
            (h if s == 1 else l)[1] = 110.0 if s == 1 else 90.0
            o[2] = 109.0 if s == 1 else 91.0
            (l if s == 1 else h)[2] = (110.0 - m_ - 0.1) if s == 1 else (90.0 + m_ + 0.1)
            r = exit_sim(o, h, l, c, 1, s, 100.0, stop0, 100 + 4 * s, 5, atr)
            want = (10.0 - m_) / 2.0
            check(r is not None and abs(r[0] - want) < 1e-9 and r[2] == "SL" and r[1] == 2, f"{EXIT_TAG} trails {m_} ATR: want {want} got {r}")
        # D. TP6T: half closes at +6% (3R), the rest trails 3 ATR from best 106.5 -> stop 103.5, then falls through it
        if EXIT_TAG == "TP6T":
            o, h, l, c = bars(s)
            (h if s == 1 else l)[1] = 106.5 if s == 1 else 93.5
            o[2] = 105.0 if s == 1 else 95.0
            (l if s == 1 else h)[2] = 103.0 if s == 1 else 97.0
            r = exit_sim(o, h, l, c, 1, s, 100.0, stop0, 100 + 4 * s, 5, atr)
            want = 0.5 * 3.0 + 0.5 * 1.75 - HALF_FEE * 100 / 2
            check(r is not None and abs(r[0] - want) < 1e-9, f"TP6T half at +6% then trail: want {want} got {r}")
    rng = np.random.default_rng(3)
    for _ in range(300):
        c_ = 100 + np.cumsum(rng.normal(0, 1, 70))
        o_, h_, l_ = c_ + rng.normal(0, .3, 70), c_ + abs(rng.normal(0, .8, 70)), c_ - abs(rng.normal(0, .8, 70))
        for s in (1, -1):
            e, st = o_[5], o_[5] - s * 3
            res = exit_sim(o_, h_, l_, c_, 5, s, e, st, e + s * 6, 30, np.full(70, 1.0))
            if EXIT_TAG == "R2":
                old = F.sim(o_, h_, l_, c_, 5, s, e, st, e + s * 6, 30)
                check((res is None) == (old is None) and (old is None or (abs(res[0] - old[0]) < 1e-12 and res[1] == old[1])), "R2 equals the live simulator")
            elif EXIT_TAG in TRAIL_MULT and EXIT_TAG != "TP6T":
                ref = ref_trail(o_, h_, l_, c_, 5, s, e, st, TRAIL_MULT[EXIT_TAG], HOLD_TRAIL, np.full(70, 1.0))
                check(res is not None and ref is not None and abs(res[0] - ref[0]) < 1e-12 and res[1] == ref[1], f"{EXIT_TAG} equals the independent reference trailing logic")
            if res is not None:
                check(res[3] >= -1e-9 or res[2] == "SL", "mfe is not negative")
    allc = []
    for seed in (4, 5, 6):
        allc += [dict(x, pair=f"P{seed}") for x in cands_of(walk(seed, n=9000))]
    check(len(allc) > 20 and all("mfe" in x for x in allc), "candidates carry mfe")
    rep_, taken = build_report(allc, {})
    check("GIVE-BACK ANALYSIS" in "\\n".join(rep_) and "SUMMARY" in "\\n".join(rep_), "report renders")
    print(f"ALL OPT-SCREEN SELF-TESTS PASSED ({PASSED} checks)")''' + src[b:]

sys.argv = ["lvar_opt_screen.py"] + (["--selftest"] if selftest else [])
exec(compile(src, "lvar_opt_generated", "exec"), {"__name__": "__main__"})
