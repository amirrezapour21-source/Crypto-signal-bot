"""
BRT-S VOLUME-PROFILE SCREEN. Question (fixed BEFORE the run): does a break-and-retest work better when the retested level sits on a high-volume node of the volume profile (supply/demand logic)?
Same signals, same 3 ATR trailing exit, same costs, same 70 coins, same train/test split as lvar_entry_screen.py. Only WHICH signals are taken changes.
Volume profile at the signal bar i: the last 180 CLOSED 4h bars up to and including bar i (all known at the close of bar i, entry = next bar open, so no look-ahead).
Each bar's quote volume is spread evenly over the price bins its high-low range covers (120 equal bins between the window low and high).
Fields per signal: density = (volume inside the zone level +- 0.25 ATR / total) / (zone width / window range), 1.0 = average; POC distance in ATR; level inside the 70% value area.
Variants (natural thresholds, nothing tuned):
  BOTH    reference = every signal
  HVN1    density at the level >= 1.0 (level sits on above-average volume)
  HVN15   density at the level >= 1.5
  POC1    level within 1 ATR of the point of control (POC)
  VA      level inside the 70% value area
Selection rule (fixed in advance): a variant is BETTER than BOTH only if, on BOTH TRAIN (entries 2022-11..2024-12) and TEST (2025-01..2026-10), its average net R is higher,
the removed trades have a negative average net R, and it keeps at least 60% of BOTH's trades. Four variants are tested, so one good number is weak evidence; the forward paper test stays the final judge.
Usage: python lvar_vp_screen.py [--selftest]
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
        raise SystemExit(f"VP PATCH FAILED (count={src.count(a)}): {a[:70]}")
    src = src.replace(a, b)


VPFUNC = r'''
VP_BARS = 180
VP_BINS = 120
VP_ZONE = 0.25
VP_VA = 0.70


def _vp_nan():
    return {"vp_dens": float("nan"), "vp_poc_d": float("nan"), "vp_inva": float("nan")}


def vp_fields(h, l, qv, i, lvl, a):
    """volume profile of the VP_BARS closed bars ending at bar i (inclusive): density at the level, distance to the POC in ATR, level inside the value area"""
    lo_i = i - VP_BARS + 1
    if lo_i < 0 or not (a > 0):
        return _vp_nan()
    hh, ll, vv = h[lo_i:i + 1], l[lo_i:i + 1], qv[lo_i:i + 1]
    if not (np.isfinite(hh).all() and np.isfinite(ll).all() and np.isfinite(vv).all()):
        return _vp_nan()
    pmin, pmax = float(ll.min()), float(hh.max())
    tot = float(vv.sum())
    if not (pmax > pmin) or tot <= 0:
        return _vp_nan()
    w = (pmax - pmin) / VP_BINS
    edges = pmin + w * np.arange(VP_BINS + 1)
    lo_e, hi_e = edges[:-1][None, :], edges[1:][None, :]
    rng = np.maximum(hh - ll, w * 1e-6)
    top = ll + rng
    ov = np.clip(np.minimum(top[:, None], hi_e) - np.maximum(ll[:, None], lo_e), 0.0, None)
    prof = (ov / rng[:, None] * vv[:, None]).sum(0)
    ptot = float(prof.sum())
    if ptot <= 0:
        return _vp_nan()
    zlo, zhi = lvl - VP_ZONE * a, lvl + VP_ZONE * a
    zf = np.clip(np.minimum(zhi, hi_e[0]) - np.maximum(zlo, lo_e[0]), 0.0, None) / w
    zw = float(zf.sum() * w)
    if zw <= 0:
        return _vp_nan()
    dens = (float((prof * zf).sum()) / ptot) / (zw / (pmax - pmin))
    poc = int(np.argmax(prof))
    poc_px = float(edges[poc] + 0.5 * w)
    lo_b = hi_b = poc
    acc = float(prof[poc])
    while acc < VP_VA * ptot and (lo_b > 0 or hi_b < VP_BINS - 1):
        up = float(prof[hi_b + 1]) if hi_b < VP_BINS - 1 else -1.0
        dn = float(prof[lo_b - 1]) if lo_b > 0 else -1.0
        if up >= dn:
            hi_b += 1
            acc += up
        else:
            lo_b -= 1
            acc += dn
    val, vah = float(edges[lo_b]), float(edges[hi_b + 1])
    return {"vp_dens": float(dens), "vp_poc_d": abs(lvl - poc_px) / a, "vp_inva": 1.0 if val <= lvl <= vah else 0.0}


def make_candidates('''
rep("def make_candidates(", VPFUNC)

# candidate fields (level lvl is known when the dict is built)
rep('"ext_atr": float(side * (c[i] - c[i - EXT_BARS]) / a),',
    '"ext_atr": float(side * (c[i] - c[i - EXT_BARS]) / a), **vp_fields(h, l, qv_a, i, lvl, a), "lvl": float(lvl),')

# variants
rep('VARIANTS = ("BOTH", "EXT2", "P1", "P3", "COMBO")', 'VARIANTS = ("BOTH", "HVN1", "HVN15", "POC1", "VA")')
rep('    "COMBO": lambda x: x["ext_atr"] <= EXT2 and _p1(x) and _p3(x),\n}',
    '    "COMBO": lambda x: x["ext_atr"] <= EXT2 and _p1(x) and _p3(x),\n'
    '    "HVN1": lambda x: _fin(x["vp_dens"]) and x["vp_dens"] >= 1.0,\n'
    '    "HVN15": lambda x: _fin(x["vp_dens"]) and x["vp_dens"] >= 1.5,\n'
    '    "POC1": lambda x: _fin(x["vp_poc_d"]) and x["vp_poc_d"] <= 1.0,\n'
    '    "VA": lambda x: _fin(x["vp_inva"]) and x["vp_inva"] >= 1.0,\n}')

# names, header, csv columns
src = src.replace("lvar_entry_result.txt", "lvar_vp_result.txt").replace("lvar_entry_trades.csv", "lvar_vp_trades.csv")
rep('"funding_sum", "touches", "mfe", "tbr_i", "dlt3"]', '"funding_sum", "touches", "mfe", "tbr_i", "dlt3", "vp_dens", "vp_poc_d", "vp_inva", "lvl"]')
rep("BRT-S ENTRY-QUALITY SCREEN stage A (long and short,", "BRT-S VOLUME-PROFILE SCREEN (level on a high-volume node; variants BOTH/HVN1/HVN15/POC1/VA; long and short,")

# extra descriptive report: density quintiles per side
EXTRA2 = r'''
def vp_diagnostic(taken):
    L = ["", "VOLUME-PROFILE DIAGNOSTIC (descriptive only, all trades taken by BOTH; quintiles of the density at the level)"]
    base = taken["BOTH"]
    for sd in ("SHORT", "LONG"):
        rows = [x for x in base if x["side"] == sd and _fin(x.get("vp_dens", float("nan")))]
        if len(rows) < 50:
            L.append(f"  {sd}: too few rows with data ({len(rows)})")
            continue
        vals = np.array([x["vp_dens"] for x in rows])
        qs = np.quantile(vals, [0.2, 0.4, 0.6, 0.8])
        edges = [-np.inf] + list(qs) + [np.inf]
        L.append(f"  {sd} density quintiles (rows without data: {sum(1 for x in base if x['side'] == sd) - len(rows)})")
        for q in range(5):
            g = [x for x in rows if edges[q] < x["vp_dens"] <= edges[q + 1]]
            tr, te = split_stats(g)
            L.append(f"    Q{q + 1} ({edges[q]:.2f}..{edges[q + 1]:.2f}] n={len(g)} avgR={_avg([x['r_net'] for x in g]):+.3f} TRAIN {_avg(tr):+.3f} TEST {_avg(te):+.3f}")
    return L


_prev_build_report2 = build_report


def build_report(cands, reg):
    L, taken = _prev_build_report2(cands, reg)
    return L + vp_diagnostic(taken), taken


# ---------------------------------------------------------------- main run'''
rep("\n# ---------------------------------------------------------------- main run", EXTRA2)

# self-tests: the entry self-test checks the old variant names, so it is replaced by tests of this screen (exit self-test of the chain still runs)
rep("def run_selftest():", "def run_selftest_entry_unused():")
HELP = r'''
def run_selftest():
    run_selftest_exit()
    rng = np.random.default_rng(7)
    # density: a bar cluster sitting on the level gives density > 1, an empty zone gives < 1
    n = 200
    base_px = 100.0
    h = np.full(n, 101.0)
    l = np.full(n, 99.0)
    qv = np.full(n, 1000.0)
    d_avg = vp_fields(h, l, qv, n - 1, 100.0, 1.0)
    check(abs(d_avg["vp_dens"] - 1.0) < 1e-9, f"flat profile gives density 1.0 ({d_avg['vp_dens']:.4f})")
    h2, l2, qv2 = h.copy(), l.copy(), qv.copy()
    h2[100:140], l2[100:140], qv2[100:140] = 100.3, 99.7, 5000.0
    h2[30], l2[30] = 110.0, 90.0
    dh = vp_fields(h2, l2, qv2, n - 1, 100.0, 1.0)
    dl = vp_fields(h2, l2, qv2, n - 1, 108.0, 1.0)
    check(dh["vp_dens"] > 1.5 and dl["vp_dens"] < 0.5, f"heavy cluster at the level gives high density ({dh['vp_dens']:.2f}), empty zone gives low ({dl['vp_dens']:.2f})")
    check(dh["vp_poc_d"] < 0.3 and dl["vp_poc_d"] > 5.0, f"POC sits on the cluster (distance {dh['vp_poc_d']:.2f} ATR vs {dl['vp_poc_d']:.2f})")
    check(dh["vp_inva"] == 1.0 and dl["vp_inva"] == 0.0, "level at the cluster is inside the value area, level far away is outside")
    # total volume is conserved and the profile does not depend on later bars
    for seed in (31, 32, 33):
        r = np.random.default_rng(seed)
        hh = 100 + np.cumsum(r.normal(0, 0.5, 400)) + r.uniform(0.1, 1.0, 400)
        ll = hh - r.uniform(0.1, 1.5, 400)
        vv = r.uniform(100, 1000, 400)
        base = vp_fields(hh, ll, vv, 250, float((hh[250] + ll[250]) / 2), 1.0)
        hh2, ll2, vv2 = hh.copy(), ll.copy(), vv.copy()
        hh2[251:], ll2[251:], vv2[251:] = hh[251:] * 3, ll[251:] * 3, vv[251:] * 7
        later = vp_fields(hh2, ll2, vv2, 250, float((hh[250] + ll[250]) / 2), 1.0)
        check(all(base[k] == later[k] for k in base), f"profile at bar i ignores later bars (seed {seed})")
        # changing a bar INSIDE the window must change the profile (so the test above is not blind)
        hh3, ll3, vv3 = hh.copy(), ll.copy(), vv.copy()
        vv3[240] *= 50
        inside = vp_fields(hh3, ll3, vv3, 250, float((hh[250] + ll[250]) / 2), 1.0)
        check(inside["vp_dens"] != base["vp_dens"] or inside["vp_poc_d"] != base["vp_poc_d"], "a bar inside the window changes the profile")
    # window too short or bad values give NaN
    check(not np.isfinite(vp_fields(h, l, qv, 50, 100.0, 1.0)["vp_dens"]), "fewer than 180 bars gives NaN")
    qbad = qv.copy()
    qbad[150] = float("nan")
    check(not np.isfinite(vp_fields(h, l, qbad, n - 1, 100.0, 1.0)["vp_dens"]), "NaN volume gives NaN")
    # zero-range bars keep their volume
    h3, l3 = h.copy(), l.copy()
    h3[100:140], l3[100:140] = 100.0, 100.0
    dz = vp_fields(h3, l3, qv, n - 1, 100.0, 1.0)
    check(np.isfinite(dz["vp_dens"]) and dz["vp_dens"] > 1.0, "zero-range bars are placed in one bin")
    # candidates carry the fields and the variant sets are nested as expected
    allc = []
    for seed in (4, 5, 6):
        allc += [dict(x, pair=f"P{seed}") for x in cands_of(walk(seed))]
    check(len(allc) > 30 and all("vp_dens" in x and "lvl" in x for x in allc), f"candidates carry the volume-profile fields ({len(allc)})")
    good = [x for x in allc if np.isfinite(x["vp_dens"])]
    check(len(good) > 0.8 * len(allc), "most synthetic candidates have a profile")
    nb = {v: len([x for x in allc if keep(v, x, {})]) for v in VARIANTS}
    check(nb["BOTH"] == len(allc) and nb["HVN15"] <= nb["HVN1"] <= nb["BOTH"], f"HVN15 <= HVN1 <= BOTH ({nb})")
    check(keep("HVN1", {"side": "SHORT", "vp_dens": 1.0}, {}) and not keep("HVN1", {"side": "SHORT", "vp_dens": 0.999}, {}), "HVN1 boundary is 1.0")
    check(keep("HVN15", {"side": "SHORT", "vp_dens": 1.5}, {}) and not keep("HVN15", {"side": "SHORT", "vp_dens": 1.49}, {}), "HVN15 boundary is 1.5")
    check(keep("POC1", {"side": "SHORT", "vp_poc_d": 1.0}, {}) and not keep("POC1", {"side": "SHORT", "vp_poc_d": 1.01}, {}), "POC1 boundary is 1 ATR")
    check(keep("VA", {"side": "SHORT", "vp_inva": 1.0}, {}) and not keep("VA", {"side": "SHORT", "vp_inva": 0.0}, {}), "VA needs the level inside the value area")
    nanc = {"side": "SHORT", "vp_dens": float("nan"), "vp_poc_d": float("nan"), "vp_inva": float("nan")}
    check(keep("BOTH", nanc, {}) and not any(keep(v, nanc, {}) for v in VARIANTS[1:]), "signals without a profile never pass a volume-profile filter")
    rep_, taken = build_report(allc, {})
    text = "\n".join(rep_)
    check("ENTRY-QUALITY REPORT" in text and "VERDICT vs BOTH" in text and "VOLUME-PROFILE DIAGNOSTIC" in text, "report renders with the volume-profile diagnostic")
    check(all(f"  {v:6s} n=" in text for v in VARIANTS), "every variant appears in the report")
    print(f"ALL VP-SCREEN SELF-TESTS PASSED ({PASSED} checks)")


if __name__ == "__main__":'''
rep('\n\nif __name__ == "__main__":', HELP)

sys.argv = ["lvar_vp_screen.py"] + (["--selftest"] if selftest else [])
exec(compile(src, "lvar_vp_generated", "exec"), {"__name__": "__main__"})
