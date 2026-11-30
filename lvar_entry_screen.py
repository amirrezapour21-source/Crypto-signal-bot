"""
BRT-S ENTRY-QUALITY SCREEN (stage A: 4h data only). Same 4h break-and-retest SHORT and LONG signals as the live bot, same exit (3 ATR trailing stop, 60 bars, the TRAIL exit),
same 70 coins, 4 years, costs 0.20% round trip + real funding, one position per coin, max 8 open. Only WHICH signals are taken changes.
Pre-registered question (fixed BEFORE the run): the user says the entry comes too late (after a long move down) and the bot should see whether sellers or buyers dominate.
Evidence so far: 29% of all trades are stopped within 3 bars; a prior move of 2-3 ATR before entry lost -0.13R in both periods (post-hoc, so only a hypothesis here).
Variants (nothing else is tuned; all thresholds are natural values chosen before looking at pressure data):
  BOTH   reference = every signal, short and long (live rule + trailing exit)
  EXT2   skip the signal if price already moved more than 2 ATR in the trade direction in the 6 bars before it (live filter allows 3)
  P1     pressure agrees with the trade in the signal bar: SHORT taker-buy share of quote volume < 0.50, LONG > 0.50
  P3     net aggressive flow agrees over the last 3 bars: sum(taker buy - taker sell) < 0 for SHORT, > 0 for LONG (signal bar and the 2 before it)
  COMBO  EXT2 and P1 and P3 together
Only information up to the CLOSE of the signal bar is used (entry = next bar open), so there is no look-ahead.
Selection rule (fixed in advance, applied automatically in the report): a variant is called BETTER than BOTH only if, on BOTH TRAIN (entries 2022-11..2024-12) and TEST (2025-01..2026-10),
  (1) its average net R is higher than BOTH's and (2) the trades it REMOVES have a negative average net R, and (3) it keeps at least 60% of BOTH's trades.
Four variants are tested, so one good number is weak evidence; the forward paper test stays the final judge.
Stage B (earlier entry inside the 4h bar with 1h data) is NOT part of this run.
Usage: python lvar_entry_screen.py [--selftest]
"""
import sys

selftest = "--selftest" in sys.argv[1:]
txt = open("lvar_opt_screen.py", encoding="utf-8").read()
cut = txt.index('sys.argv = ["lvar_opt_screen.py"]')
sys.argv = ["lvar_opt_screen.py", "TRAIL"]
ns = {"__name__": "lvar_opt_chain"}
exec(compile(txt[:cut], "lvar_opt_head", "exec"), ns)
src = ns["src"]


def rep(a, b):
    global src
    if src.count(a) != 1:
        raise SystemExit(f"ENTRY PATCH FAILED (count={src.count(a)}): {a[:70]}")
    src = src.replace(a, b)


# 1. taker-buy quote volume (kline column 10) is carried through the data frame
rep('out.append((int(F.norm_t(r[0])), float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[7])))',
    'out.append((int(F.norm_t(r[0])), float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[7]), (float(r[10]) if len(r) > 10 else float("nan"))))')
rep('df = pd.DataFrame(kl, columns=["time", "open", "high", "low", "close", "qv"])',
    'df = pd.DataFrame(kl, columns=["time", "open", "high", "low", "close", "qv", "tbq"])')

rep('return L + giveback(taken["SHORT"]) + giveback(taken["BASE"]), taken', 'return L + giveback(taken["BOTH"]), taken')

# 2. pressure fields on every candidate (bar i = signal bar, known at its close)
rep('    atr, vol = ind["atr"], ind["vol"]\n    piv_idx, piv_px = find_pivots(h, l)\n',
    '    atr, vol = ind["atr"], ind["vol"]\n    qv_a, tb_a = df["qv"].to_numpy(float), df["tbq"].to_numpy(float)\n    piv_idx, piv_px = find_pivots(h, l)\n')
rep('"ext_atr": float(side * (c[i] - c[i - EXT_BARS]) / a)})',
    '"ext_atr": float(side * (c[i] - c[i - EXT_BARS]) / a),\n'
    '                    "tbr_i": float(tb_a[i] / qv_a[i]) if qv_a[i] > 0 else float("nan"),\n'
    '                    "dlt3": float((2 * tb_a[i - 2:i + 1].sum() - qv_a[i - 2:i + 1].sum()) / qv_a[i - 2:i + 1].sum()) if qv_a[i - 2:i + 1].sum() > 0 else float("nan")})')

# 3. variants
rep('VARIANTS = ("BASE", "SHORT")', 'VARIANTS = ("BOTH", "EXT2", "P1", "P3", "COMBO")')
rep("# ---------------------------------------------------------------- filters", '''# ---------------------------------------------------------------- filters
EXT2 = 2.0


def _fin(v):
    return v is not None and bool(np.isfinite(v))


def _p1(x):
    if not _fin(x["tbr_i"]):
        return False
    return x["tbr_i"] < 0.5 if x["side"] == "SHORT" else x["tbr_i"] > 0.5


def _p3(x):
    if not _fin(x["dlt3"]):
        return False
    return x["dlt3"] < 0.0 if x["side"] == "SHORT" else x["dlt3"] > 0.0


ENTRY_SETS = {
    "BOTH": lambda x: True,
    "EXT2": lambda x: x["ext_atr"] <= EXT2,
    "P1": _p1,
    "P3": _p3,
    "COMBO": lambda x: x["ext_atr"] <= EXT2 and _p1(x) and _p3(x),
}
''')
rep('''    if variant == "BASE":
        return True
    if variant == "SHORT":
        return x["side"] == "SHORT"
''', '''    if variant in ENTRY_SETS:
        return bool(ENTRY_SETS[variant](x))
''')

# 4. extra report
EXTRA = r'''
TRAIN_END = int(datetime(2025, 1, 1, tzinfo=timezone.utc).timestamp())


def _avg(rs):
    return float(np.mean(rs)) if len(rs) else float("nan")


def _pf(rs):
    g = sum(r for r in rs if r > 0)
    ls = -sum(r for r in rs if r < 0)
    return g / ls if ls > 0 else float("nan")


def split_stats(rows):
    tr = [x["r_net"] for x in rows if x["entry_t"] < TRAIN_END]
    te = [x["r_net"] for x in rows if x["entry_t"] >= TRAIN_END]
    return tr, te


def entry_report(taken, cands):
    L = ["", "ENTRY-QUALITY REPORT (long and short, 3 ATR trailing exit; TRAIN = entries before 2025-01-01, TEST = from 2025-01-01)"]
    base = taken["BOTH"]
    for v in VARIANTS:
        rows = taken[v]
        tr, te = split_stats(rows)
        early = sum(1 for x in rows if x["reason"] == "SL" and round(x["days"] * 6) <= 3)
        rp = float(np.mean([x["risk_pct"] for x in rows])) * 100 if rows else float("nan")
        L.append(f"  {v:6s} n={len(rows):5d} avgR={_avg([x['r_net'] for x in rows]):+.3f} PF={_pf([x['r_net'] for x in rows]):.2f} "
                 f"win={100 * np.mean([x['r_net'] > 0 for x in rows]) if rows else float('nan'):.0f}% | TRAIN n={len(tr)} {_avg(tr):+.3f} | TEST n={len(te)} {_avg(te):+.3f} | "
                 f"stopped within 3 bars: {100 * early / max(len(rows), 1):.0f}% | avg stop distance {rp:.2f}%")
    L.append("")
    L.append("BY SIDE (avg net R, n)")
    for v in VARIANTS:
        parts = []
        for sd in ("SHORT", "LONG"):
            g = [x for x in taken[v] if x["side"] == sd]
            tr, te = split_stats(g)
            parts.append(f"{sd} n={len(g)} {_avg([x['r_net'] for x in g]):+.3f} (TRAIN {_avg(tr):+.3f} / TEST {_avg(te):+.3f})")
        L.append(f"  {v:6s} " + " | ".join(parts))
    L.append("")
    L.append("VERDICT vs BOTH (rule fixed in advance: higher avg R on BOTH periods AND removed trades negative on BOTH periods AND keeps >= 60% of trades)")
    btr, bte = split_stats(base)
    ids_base = {id(x) for x in base}
    for v in VARIANTS[1:]:
        rows = taken[v]
        tr, te = split_stats(rows)
        ids_v = {id(x) for x in rows}
        removed = [x for x in base if id(x) not in ids_v]
        rtr, rte = split_stats(removed)
        c1 = _avg(tr) > _avg(btr) and _avg(te) > _avg(bte)
        c2 = len(rtr) > 0 and len(rte) > 0 and _avg(rtr) < 0 and _avg(rte) < 0
        c3 = len(rows) >= 0.6 * len(base)
        L.append(f"  {v:6s} kept {len(rows)} of {len(base)} ({100 * len(rows) / max(len(base), 1):.0f}%) | removed trades: TRAIN n={len(rtr)} avg {_avg(rtr):+.3f}, TEST n={len(rte)} avg {_avg(rte):+.3f} | "
                 f"avgR higher on both: {'yes' if c1 else 'no'} | removed negative on both: {'yes' if c2 else 'no'} | keeps 60%: {'yes' if c3 else 'no'} -> {'BETTER' if (c1 and c2 and c3) else 'NOT BETTER'}")
    L.append("")
    L.append("PRESSURE DIAGNOSTIC (descriptive only, SHORT trades only, all taken by BOTH; quintiles of the signal-bar values)")
    for key, label in (("tbr_i", "taker-buy share of the signal bar"), ("dlt3", "3-bar net aggressive flow (buy-sell)/volume")):
        rows = [x for x in base if x["side"] == "SHORT" and _fin(x[key])]
        if len(rows) < 50:
            L.append(f"  {label}: too few rows with data ({len(rows)})")
            continue
        vals = np.array([x[key] for x in rows])
        qs = np.quantile(vals, [0.2, 0.4, 0.6, 0.8])
        L.append(f"  {label} (shorts without data: {sum(1 for x in base if x['side'] == 'SHORT') - len(rows)})")
        edges = [-np.inf] + list(qs) + [np.inf]
        for q in range(5):
            g = [x for x in rows if edges[q] < x[key] <= edges[q + 1]]
            tr, te = split_stats(g)
            L.append(f"    Q{q + 1} ({edges[q]:+.3f}..{edges[q + 1]:+.3f}] n={len(g)} avgR={_avg([x['r_net'] for x in g]):+.3f} TRAIN {_avg(tr):+.3f} TEST {_avg(te):+.3f}")
    L.append("")
    L.append("NOTE: coins are today's liquid top 70 (dead coins are missing -> results lean optimistic); nothing here is a promise, the forward paper test decides.")
    return L


_prev_build_report = build_report


def build_report(cands, reg):
    L, taken = _prev_build_report(cands, reg)
    return L + entry_report(taken, cands), taken


# ---------------------------------------------------------------- main run'''
rep("\n# ---------------------------------------------------------------- main run", EXTRA)

# 5. file names + csv columns + header
src = src.replace("lvar_opt_TRAIL_result.txt", "lvar_entry_result.txt").replace("lvar_opt_TRAIL_trades.csv", "lvar_entry_trades.csv")
rep('"funding_sum", "touches"]', '"funding_sum", "touches", "mfe", "tbr_i", "dlt3"]')
rep("BRT-S OPTIMISATION SCREEN variant TRAIL (", "BRT-S ENTRY-QUALITY SCREEN stage A (long and short, 3 ATR trailing exit; variants BOTH/EXT2/P1/P3/COMBO; the text after this line about exit variants does not apply) (")

# 6. self-tests (the exit self-test of the chain stays and runs first)
rep('"close": c, "qv": qv})', '"close": c, "qv": qv, "tbq": qv * np.random.default_rng(seed + 100).uniform(0.3, 0.7, n)})')
rep("def run_selftest():", "def run_selftest_exit():")
src = src.replace("print(f\"ALL OPT-SCREEN SELF-TESTS PASSED ({PASSED} checks)\")", "print(f\"exit self-tests passed ({PASSED} checks)\")")
ST = r'''
def run_selftest():
    run_selftest_exit()
    # parser keeps the taker-buy column
    row = ["1650000000000", "1", "2", "0.5", "1.5", "10", "x", "123.0", "5", "6", "45.5", "0"]
    got = X.parse_klines4([row])
    check(len(got) == 1 and got[0][5] == 123.0 and got[0][6] == 45.5, "kline parser reads quote volume and taker-buy quote volume")
    short_row = row[:10]
    got2 = X.parse_klines4([short_row])
    check(len(got2) == 1 and np.isnan(got2[0][6]), "missing taker column becomes NaN, bar is kept")
    fr = X.build_frame4([(1, 1, 2, 0.5, 1.5, 10, 4.0), (1, 1, 2, 0.5, 1.5, 10, 4.0), (2, 1, 2, 0.5, 1.5, 10, 6.0)])
    check(list(fr["tbq"]) == [4.0, 6.0], "frame keeps tbq and removes duplicate bars")
    # pressure fields equal an independent recomputation and use only bars up to the signal bar
    tot = 0
    for seed in (21, 22, 23):
        df = walk(seed, n=9000)
        cs = cands_of(df)
        t = df["time"].to_numpy(np.int64)
        tidx = {int(v): j for j, v in enumerate(t)}
        qv, tb = df["qv"].to_numpy(float), df["tbq"].to_numpy(float)
        cut = 6000
        df2 = df.copy()
        df2.loc[cut + 1:, "tbq"] = df2.loc[cut + 1:, "tbq"] * 0.3
        df2.loc[cut + 1:, ["open", "high", "low", "close"]] = df2.loc[cut + 1:, ["open", "high", "low", "close"]].to_numpy() * 0.8
        cs2 = {x["sig_t"]: x for x in cands_of(df2)}
        for x in cs:
            i = tidx[x["sig_t"]]
            check(abs(x["tbr_i"] - tb[i] / qv[i]) < 1e-12, "tbr_i = taker buy / quote volume of the signal bar")
            want = (2 * tb[i - 2:i + 1].sum() - qv[i - 2:i + 1].sum()) / qv[i - 2:i + 1].sum()
            check(abs(x["dlt3"] - want) < 1e-12, "dlt3 = net aggressive flow over the signal bar and the 2 before it")
            check(0.0 <= x["tbr_i"] <= 1.0 and -1.0 <= x["dlt3"] <= 1.0, "pressure values are in range")
            if i < cut - 5 and x["sig_t"] in cs2:
                check(cs2[x["sig_t"]]["tbr_i"] == x["tbr_i"] and cs2[x["sig_t"]]["dlt3"] == x["dlt3"], "pressure of a bar does not depend on later bars")
            tot += 1
    check(tot >= 40, f"enough synthetic signals for the pressure tests ({tot})")
    # variant logic on crafted candidates
    base = {"side": "SHORT", "ext_atr": 1.0, "tbr_i": 0.4, "dlt3": -0.1}
    lg = dict(base, side="LONG")
    lgp = dict(lg, tbr_i=0.6, dlt3=0.1)
    check(keep("BOTH", base, {}) and keep("BOTH", lg, {}), "BOTH variant keeps shorts and longs")
    check(keep("P1", lgp, {}) and not keep("P1", lg, {}) and keep("P3", lgp, {}) and not keep("P3", lg, {}), "pressure filters are mirrored for longs")
    check(keep("COMBO", lgp, {}) and not keep("COMBO", lg, {}), "COMBO works for longs with buying pressure")
    check(keep("EXT2", dict(base, ext_atr=2.0), {}) and not keep("EXT2", dict(base, ext_atr=2.01), {}), "EXT2 boundary is 2.0 ATR")
    check(keep("P1", dict(base, tbr_i=0.499), {}) and not keep("P1", dict(base, tbr_i=0.5), {}), "P1 needs taker-buy share below 0.50")
    check(keep("P3", dict(base, dlt3=-0.001), {}) and not keep("P3", dict(base, dlt3=0.0), {}), "P3 needs negative 3-bar flow")
    check(not keep("P1", dict(base, tbr_i=float("nan")), {}) and not keep("P3", dict(base, dlt3=float("nan")), {}), "missing taker data never passes a pressure filter")
    check(keep("COMBO", base, {}) and not keep("COMBO", dict(base, ext_atr=2.5), {}) and not keep("COMBO", dict(base, tbr_i=0.6), {}) and not keep("COMBO", dict(base, dlt3=0.1), {}), "COMBO needs all three")
    allc = []
    for seed in (4, 5, 6):
        allc += [dict(x, pair=f"P{seed}") for x in cands_of(walk(seed))]
    nb = {v: len([x for x in allc if keep(v, x, {})]) for v in VARIANTS}
    check(nb["COMBO"] <= min(nb["EXT2"], nb["P1"], nb["P3"]) and max(nb[v] for v in VARIANTS) == nb["BOTH"], "COMBO <= each filter <= BOTH (candidate counts)")
    rep_, taken = build_report(allc, {})
    text = "\n".join(rep_)
    check("ENTRY-QUALITY REPORT" in text and "VERDICT vs BOTH" in text and "PRESSURE DIAGNOSTIC" in text, "entry report renders")
    check(all(f"  {v:6s} n=" in text for v in VARIANTS), "every variant appears in the report")
    check("BY SIDE" in text and any(x["side"] == "LONG" for x in taken["BOTH"]), "report has a by-side block and long candidates exist")
    # verdict logic on crafted trades
    def mk(t, r, sl=True):
        return {"entry_t": t, "r_net": r, "reason": "SL" if sl else "TIME", "days": 1.0, "risk_pct": 0.03, "tbr_i": 0.4, "dlt3": -0.1, "ext_atr": 1.0, "side": "SHORT"}
    t_old, t_new = TRAIN_END - 86400, TRAIN_END + 86400
    good_base = [mk(t_old, -1.0), mk(t_old, 2.0), mk(t_old, 2.0), mk(t_old, 2.0), mk(t_new, -1.0), mk(t_new, 2.0), mk(t_new, 2.0), mk(t_new, 2.0), mk(t_old, 1.0), mk(t_new, 1.0)]
    tk = {v: list(good_base) for v in VARIANTS}
    drop = [good_base[0], good_base[4]]
    tk["EXT2"] = [x for x in good_base if x not in drop]
    lines = "\n".join(entry_report(tk, good_base))
    check("EXT2   kept 8 of 10 (80%)" in lines and "-> BETTER" in lines, "verdict: removing losers on both periods is BETTER")
    check("P1     kept 10 of 10 (100%) | removed trades: TRAIN n=0" in lines and "NOT BETTER" in lines, "verdict: a variant that removes nothing is NOT BETTER")
    gone = {id(good_base[1]), id(good_base[5])}
    tk["P3"] = [x for x in good_base if id(x) not in gone]
    p3line = [q for q in entry_report(tk, good_base) if q.startswith("  P3     kept")][0]
    check("kept 8 of 10 (80%)" in p3line and "removed negative on both: no" in p3line and p3line.endswith("NOT BETTER"), "verdict: removing winners is NOT BETTER")
    print(f"ALL ENTRY-SCREEN SELF-TESTS PASSED ({PASSED} checks)")


if __name__ == "__main__":'''
rep('\n\nif __name__ == "__main__":', "\n" + ST)

sys.argv = ["lvar_entry_screen.py"] + (["--selftest"] if selftest else [])
exec(compile(src, "lvar_entry_generated", "exec"), {"__name__": "__main__"})
