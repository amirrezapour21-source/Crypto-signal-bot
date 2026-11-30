"""
BRT-S EARLY-ENTRY SCREEN (stage B). Question fixed BEFORE the run: does entering EARLIER, inside the 4h retest bar, give a better result than the live rule (enter at the open of the next 4h bar)?
Both entries are simulated on the SAME 1h bars with the SAME exit (3 ATR trailing stop, 60 four-hour bars = 240 hours), same costs (0.20% round trip + real funding), same 70 coins, 4 years, one position per coin, max 8 open.
BASE1H : live rule. The 4h bar closes as a rejection bar at a broken level; entry = open of the next 4h bar; stop = beyond max(bar high, level) + 0.25 ATR (short).
EARLY  : the same level / retest / rejection test is applied to the PARTIAL 4h bar after each of its first three 1h bars (hours 1, 2, 3).
         The first 1h bar whose close satisfies it (partial candle in trade direction, close beyond the level, partial high reached the zone) triggers the entry at the NEXT 1h open.
         Stop = beyond max(partial high so far, level) + 0.25 ATR (short), so it uses only information up to the trigger. If nothing triggers in the first 3 hours, the live 4h rule applies as usual (same trade as BASE1H).
No look-ahead: the early test uses ATR / volume of the last CLOSED 4h bar and pivots confirmed by closed bars only; the self-test proves that changing 1h data after the entry cannot change an entry.
Risk filter (1%-12% of price) is the same for both. Entry prices differ, so the same signal can have different risk and cost in R.
Selection rule (fixed in advance, applied automatically): EARLY is called BETTER than BASE1H only if ALL hold on BOTH TRAIN (signals before 2025-01-01) and TEST (from 2025-01-01):
  (1) EARLY average net R (after the cap) is higher than BASE1H, (2) on the paired signals (both fire) the early trade has a higher average net R than the base trade,
  (3) the extra trades that only the early rule finds have a positive average net R (and at least 30 trades per period).
This is ONE comparison (plus its parts), so the multiple-testing risk is small, but the forward paper test stays the final judge.
Usage: python lvar_early_screen.py [--selftest]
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
        raise SystemExit(f"EARLY PATCH FAILED (count={src.count(a)}): {a[:70]}")
    src = src.replace(a, b)


BLOCK = r'''
# ---------------------------------------------------------------- stage B: earlier entry inside the 4h bar (1h data)
HOUR = 3600
HOLD_1H = 240
TRAIN_END = int(datetime(2025, 1, 1, tzinfo=timezone.utc).timestamp())


def find_level(side, cc, hh, ll, a, lvls, c, i):
    """the level / retest test of make_candidates, applied to a given (close, high, low) of bar i, so it also runs on a partial bar"""
    best = None
    tol = TOL * a
    prev = c[i - FRESH:i]
    for lvl, npv in lvls:
        if side == 1:
            if not (cc > lvl and lvl - ZONE_BELOW * a <= ll <= lvl + tol):
                continue
            dist = abs(ll - lvl)
            bad = np.nonzero(prev <= lvl)[0]
            if len(bad) == 0:
                continue
            kk = i - FRESH + int(bad[-1])
            ok = kk <= i - 2 and c[kk + 1:i].max() >= lvl + BREAK_CLEAN * a
        else:
            if not (cc < lvl and lvl - tol <= hh <= lvl + ZONE_BELOW * a):
                continue
            dist = abs(hh - lvl)
            bad = np.nonzero(prev >= lvl)[0]
            if len(bad) == 0:
                continue
            kk = i - FRESH + int(bad[-1])
            ok = kk <= i - 2 and c[kk + 1:i].min() <= lvl - BREAK_CLEAN * a
        if ok and (best is None or dist < best[0]):
            best = (dist, lvl, npv)
    return best


def levels_early(i, piv_idx, piv_px, ae):
    """levels for the partial bar i: only pivots confirmed by CLOSED bars up to i-1 (levels_at(i) would also use bar i's full high/low)"""
    return levels_at(i - 1, piv_idx, piv_px, ae)


def funding_sum1(ft, fr, t_entry, t_exit_bar):
    """funding settled after the entry open up to the end of the exit 1h bar"""
    lo = int(np.searchsorted(ft, t_entry, side="right"))
    hi = int(np.searchsorted(ft, t_exit_bar + HOUR, side="right"))
    return float(fr[lo:hi].sum())


def make_trade(sym, kind, j, side, i, k1, entry, stop, npv, t4, a1):
    o1, h1, l1, c1, t1, atr1, ft, fr = a1
    risk = side * (entry - stop)
    risk_pct = risk / entry if entry > 0 else 0.0
    if risk <= 0 or not (RISK_LO <= risk_pct <= RISK_HI):
        return None
    target = entry + side * RR * risk
    if target <= 0:
        return None
    res = exit_sim(o1, h1, l1, c1, k1, side, entry, stop, target, HOLD_1H, atr1)
    if res is None:
        return None
    fsum = funding_sum1(ft, fr, t1[k1], t1[res[1]])
    return {"pair": sym, "side": "LONG" if side == 1 else "SHORT", "kind": kind, "j": int(j), "key": (sym, int(t4[i]), side),
            "sig_t": int(t4[i]), "entry_t": int(t1[k1]), "exit_t": int(t1[res[1]]), "reason": res[2],
            "days": float((res[1] - k1 + 1) * HOUR / DAY), "risk_pct": float(risk_pct), "entry_px": float(entry), "stop_px": float(stop),
            "r_gross": float(res[0]), "r_net": float(res[0] - (COST_RT + side * fsum) / risk_pct), "mfe": float(res[3]),
            "funding_sum": fsum, "strength": float(npv)}


def stageb_candidates(sym, df4, df1, ft, fr):
    n = len(df4)
    if n < LOOKBACK + 10 or len(df1) < 100:
        return []
    o, h, l, c = (df4[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    t = df4["time"].to_numpy(np.int64)
    ind = X.indicators4(df4)
    atr, vol = ind["atr"], ind["vol"]
    piv_idx, piv_px = find_pivots(h, l)
    t1 = df1["time"].to_numpy(np.int64)
    o1, h1, l1, c1 = (df1[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    pos1 = {int(v): q for q, v in enumerate(t1)}
    idx4 = np.searchsorted(t, t1, side="right") - 1
    ok4 = (idx4 >= 1) & (t[np.clip(idx4, 0, n - 1)] + TF > t1)
    atr1 = np.where(ok4, atr[np.clip(idx4 - 1, 0, n - 1)], np.nan)   # ATR of the last CLOSED 4h bar before each 1h bar
    a1 = (o1, h1, l1, c1, t1, atr1, ft, fr)
    out = []
    for i in range(LOOKBACK, n - 2):
        if t[i] - t[i - FRESH - 1] != (FRESH + 1) * TF or t[i + 1] - t[i] != TF:
            continue
        p0, pn = pos1.get(int(t[i])), pos1.get(int(t[i + 1]))
        if p0 is None or pn is None or pn != p0 + 4:
            continue
        a = atr[i]
        if np.isfinite(a) and a > 0 and np.isfinite(vol[i]) and vol[i] >= MIN_VOL30 and c[i] != o[i]:
            side = 1 if c[i] > o[i] else -1
            best = find_level(side, c[i], h[i], l[i], a, levels_at(i, piv_idx, piv_px, a), c, i)
            if best is not None:
                _, lvl, npv = best
                stop = (min(l[i], lvl) - STOP_BUF * a) if side == 1 else (max(h[i], lvl) + STOP_BUF * a)
                tr = make_trade(sym, "BASE", 3, side, i, pn, o1[pn], stop, npv, t, a1)
                if tr:
                    out.append(tr)
        ae = atr[i - 1]
        if np.isfinite(ae) and ae > 0 and np.isfinite(vol[i - 1]) and vol[i - 1] >= MIN_VOL30:
            lve = None
            for j in (0, 1, 2):
                cj = c1[p0 + j]
                if cj == o[i]:
                    continue
                side = 1 if cj > o[i] else -1
                hj, lj = h1[p0:p0 + j + 1].max(), l1[p0:p0 + j + 1].min()
                if lve is None:
                    lve = levels_early(i, piv_idx, piv_px, ae)
                best = find_level(side, cj, hj, lj, ae, lve, c, i)
                if best is None:
                    continue
                _, lvl, npv = best
                stop = (min(lj, lvl) - STOP_BUF * ae) if side == 1 else (max(hj, lvl) + STOP_BUF * ae)
                tr = make_trade(sym, "EARLY", j, side, i, p0 + j + 1, o1[p0 + j + 1], stop, npv, t, a1)
                if tr:
                    out.append(tr)
                break
    return out


def _avg(v):
    return float(np.mean(v)) if len(v) else float("nan")


def _pf(v):
    g = sum(r for r in v if r > 0)
    ls = -sum(r for r in v if r < 0)
    return g / ls if ls > 0 else float("nan")


def _split(rows, key):
    return [x for x in rows if x[key] < TRAIN_END], [x for x in rows if x[key] >= TRAIN_END]


def _rs(rows):
    return [x["r_net"] for x in rows]


def stageb_report(cands):
    base = {x["key"]: x for x in cands if x["kind"] == "BASE"}
    early = {x["key"]: x for x in cands if x["kind"] == "EARLY"}
    base_list = list(base.values())
    early_list = [early.get(k, base[k]) for k in base] + [early[k] for k in early if k not in base]
    tk = {"BASE1H": B.portfolio(base_list), "EARLY": B.portfolio(early_list)}
    L = ["STAGE B - EARLY ENTRY inside the 4h bar vs next-4h-open entry (both simulated on 1h bars, 3 ATR trailing exit, 240 hours max, costs 0.20% + real funding)",
         "", "SUMMARY after one position per coin and max 8 open (TRAIN = entries before 2025-01-01, TEST = from 2025-01-01)"]
    for v in ("BASE1H", "EARLY"):
        rows = tk[v]
        tr, te = _split(rows, "entry_t")
        quick = sum(1 for x in rows if x["reason"] == "SL" and x["days"] * 24 <= 12.0001)
        sd = [x for x in rows if x["side"] == "SHORT"]
        lg = [x for x in rows if x["side"] == "LONG"]
        L.append(f"  {v:7s} n={len(rows):5d} avgR={_avg(_rs(rows)):+.3f} PF={_pf(_rs(rows)):.2f} win={100 * np.mean([x['r_net'] > 0 for x in rows]) if rows else float('nan'):.0f}% | "
                 f"TRAIN n={len(tr)} {_avg(_rs(tr)):+.3f} | TEST n={len(te)} {_avg(_rs(te)):+.3f} | stopped within 12 hours: {100 * quick / max(len(rows), 1):.0f}% | "
                 f"avg stop distance {100 * _avg([x['risk_pct'] for x in rows]):.2f}% | SHORT n={len(sd)} {_avg(_rs(sd)):+.3f} | LONG n={len(lg)} {_avg(_rs(lg)):+.3f}")
    pk = [k for k in base if k in early]
    L += ["", f"PAIRED (before the cap): {len(pk)} of {len(base)} baseline signals ({100 * len(pk) / max(len(base), 1):.0f}%) also triggered an early entry in the first 3 hours"]
    pb = [base[k] for k in pk]
    pe = [early[k] for k in pk]
    for name, sel in (("TRAIN", lambda x: x["sig_t"] < TRAIN_END), ("TEST", lambda x: x["sig_t"] >= TRAIN_END)):
        bb = [base[k] for k in pk if sel(base[k])]
        ee = [early[k] for k in pk if sel(base[k])]
        gain = [-(1 if early[k]["side"] == "LONG" else -1) * (early[k]["entry_px"] - base[k]["entry_px"]) / base[k]["entry_px"] * 100 for k in pk if sel(base[k])]
        qb = sum(1 for x in bb if x["reason"] == "SL" and x["days"] * 24 <= 12.0001)
        qe = sum(1 for x in ee if x["reason"] == "SL" and x["days"] * 24 <= 12.0001)
        L.append(f"  {name:5s} n={len(bb):5d} base avgR={_avg(_rs(bb)):+.3f} | early avgR={_avg(_rs(ee)):+.3f} | early entry price vs base {_avg(gain):+.3f}% (+ = better price) | "
                 f"stop distance base {100 * _avg([x['risk_pct'] for x in bb]):.2f}% early {100 * _avg([x['risk_pct'] for x in ee]):.2f}% | stopped within 12h: base {100 * qb / max(len(bb), 1):.0f}% early {100 * qe / max(len(ee), 1):.0f}%")
    eo = [early[k] for k in early if k not in base]
    bo = [base[k] for k in base if k not in early]
    L += ["", "EXTRA TRADES only the early rule finds (the baseline rule does not fire on that bar)"]
    eo_tr, eo_te = _split(eo, "sig_t")
    L.append(f"  TRAIN n={len(eo_tr)} avgR={_avg(_rs(eo_tr)):+.3f} | TEST n={len(eo_te)} avgR={_avg(_rs(eo_te)):+.3f}")
    L += ["", "BASELINE-ONLY trades (no early trigger; identical in both variants)"]
    bo_tr, bo_te = _split(bo, "sig_t")
    L.append(f"  TRAIN n={len(bo_tr)} avgR={_avg(_rs(bo_tr)):+.3f} | TEST n={len(bo_te)} avgR={_avg(_rs(bo_te)):+.3f}")
    by_j = {j: [early[k] for k in early if early[k]["j"] == j] for j in (0, 1, 2)}
    L += ["", "EARLY trades by trigger hour (all early trades, before the cap)"]
    for j in (0, 1, 2):
        L.append(f"  trigger after hour {j + 1}: n={len(by_j[j])} avgR={_avg(_rs(by_j[j])):+.3f}")
    tb_tr, tb_te = _split(tk["BASE1H"], "entry_t")
    te_tr, te_te = _split(tk["EARLY"], "entry_t")
    pb_tr = [x for x in pb if x["sig_t"] < TRAIN_END]
    pb_te = [x for x in pb if x["sig_t"] >= TRAIN_END]
    pe_tr = [early[x["key"]] for x in pb_tr]
    pe_te = [early[x["key"]] for x in pb_te]
    c1 = _avg(_rs(te_tr)) > _avg(_rs(tb_tr)) and _avg(_rs(te_te)) > _avg(_rs(tb_te))
    c2 = len(pb_tr) > 0 and len(pb_te) > 0 and _avg(_rs(pe_tr)) > _avg(_rs(pb_tr)) and _avg(_rs(pe_te)) > _avg(_rs(pb_te))
    c3 = len(eo_tr) >= 30 and len(eo_te) >= 30 and _avg(_rs(eo_tr)) > 0 and _avg(_rs(eo_te)) > 0
    L += ["", "VERDICT (rule fixed in advance: EARLY better after the cap on both periods AND better on paired signals on both periods AND the early-only trades positive on both periods with n >= 30)",
          f"  EARLY higher avgR after the cap on both periods: {'yes' if c1 else 'no'} | better on paired signals on both periods: {'yes' if c2 else 'no'} | early-only positive on both periods: {'yes' if c3 else 'no'} -> {'EARLY BETTER' if (c1 and c2 and c3) else 'EARLY NOT BETTER'}",
          "", "NOTE: coins are today's liquid top 70 (dead coins are missing -> results lean optimistic); nothing here is a promise, the forward paper test decides."]
    return L, tk


def job_b(args):
    kind, sym, url = args
    c = F.fetch(url)
    if c is None:
        return kind, sym, None
    try:
        rows = F.read_zip_rows(c)
        return kind, sym, (X.parse_klines4(rows) if kind in ("k4", "k1") else F.parse_funding(rows))
    except Exception:
        return kind, sym, None


def main_early():
    global HOLD_TRAIL
    HOLD_TRAIL = HOLD_1H
    t_run = time.time()
    months = F.month_list()
    dl_months = ["2022-10"] + months
    now = datetime.now(timezone.utc)
    end_t = int(datetime(now.year, now.month, 1, tzinfo=timezone.utc).timestamp())
    start_t = int(datetime(F.START_Y, F.START_M, 1, tzinfo=timezone.utc).timestamp())
    listed = F.list_symbols()
    source = "download-site listing" if listed else "built-in fallback list (listing not reachable)"
    symbols = [s for s in (listed or F.FALLBACK) if F.usable_symbol(s) and not X.non_crypto(s)]
    selected, _ = F.rank_symbols(symbols)
    print(f"selected {len(selected)} symbols", flush=True)
    L = ["BRT-S EARLY-ENTRY SCREEN (stage B), 4h signals + 1h simulation, Binance USDT-M perpetuals, real funding",
         f"run at: {now.strftime('%Y-%m-%d %H:%M UTC')} | period: {datetime.fromtimestamp(start_t, timezone.utc):%Y-%m-%d} -> {datetime.fromtimestamp(end_t, timezone.utc):%Y-%m-%d}",
         f"symbols: {len(selected)} selected out of {len(symbols)} from the {source} (TradFi names removed)",
         "selected: " + ", ".join(selected),
         "Rule and selection test are written at the top of lvar_early_screen.py and were fixed before the run.",
         "Known problems: top-70 liquid contracts (today's), 1h bars hide intrabar order (stop assumed first), news not in data."]
    if len(selected) < 20:
        L.append("ABORTED: too few symbols could be listed.")
        text = "\n".join(L) + "\n"
        print(text)
        with open("lvar_early_result.txt", "w", encoding="utf-8") as fh:
            fh.write(text)
        return
    tasks = []
    for s in selected:
        for m in dl_months:
            tasks.append(("k4", s, f"{F.BASE}/monthly/klines/{s}/4h/{s}-4h-{m}.zip"))
            tasks.append(("k1", s, f"{F.BASE}/monthly/klines/{s}/1h/{s}-1h-{m}.zip"))
            tasks.append(("fu", s, f"{F.BASE}/monthly/fundingRate/{s}/{s}-fundingRate-{m}.zip"))
    k4, k1, fu = ({s: [] for s in selected} for _ in range(3))
    store = {"k4": k4, "k1": k1, "fu": fu}
    cov = {"k4": [0, 0], "k1": [0, 0], "fu": [0, 0]}
    done = 0
    with ThreadPoolExecutor(F.WORKERS) as ex:
        for kind, s, data in ex.map(job_b, tasks):
            cov[kind][1] += 1
            if data:
                cov[kind][0] += 1
                store[kind][s].extend(data)
            done += 1
            if done % 2000 == 0:
                print(f"  downloaded {done}/{len(tasks)} files ({time.time() - t_run:.0f}s)", flush=True)
    L.append(f"files found/requested: 4h klines {cov['k4'][0]}/{cov['k4'][1]} | 1h klines {cov['k1'][0]}/{cov['k1'][1]} | funding {cov['fu'][0]}/{cov['fu'][1]}")
    cands, used = [], 0
    for s in selected:
        if not (k4[s] and k1[s] and fu[s]):
            continue
        d4 = X.build_frame4(k4[s])
        d4 = d4[d4["time"] < end_t].reset_index(drop=True)
        d1 = X.build_frame4(k1[s])
        d1 = d1[d1["time"] < end_t].reset_index(drop=True)
        if len(d4) < 600 or len(d1) < 2400:
            continue
        fs = sorted(fu[s])
        ft, fr = np.array([x[0] for x in fs], float), np.array([x[1] for x in fs], float)
        used += 1
        cands += [x for x in stageb_candidates(s, d4, d1, ft, fr) if x["sig_t"] >= start_t]
        if used % 10 == 0:
            print(f"  signals computed for {used} symbols ({time.time() - t_run:.0f}s)", flush=True)
    L.append(f"symbols with usable 4h and 1h data: {used} | baseline signals: {sum(1 for x in cands if x['kind'] == 'BASE')} | early triggers: {sum(1 for x in cands if x['kind'] == 'EARLY')}")
    L.append("")
    if not cands:
        L.append("ABORTED: no candidates.")
        rep_, tk = [], {"BASE1H": [], "EARLY": []}
    else:
        rep_, tk = stageb_report(cands)
    L += rep_
    L.append(f"total run time: {time.time() - t_run:.0f}s")
    text = "\n".join(L) + "\n"
    print(text)
    with open("lvar_early_result.txt", "w", encoding="utf-8") as fh:
        fh.write(text)
    with open("lvar_early_trades.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        cols = ["pair", "side", "kind", "j", "sig_t", "entry_t", "exit_t", "reason", "days", "risk_pct", "entry_px", "stop_px", "r_gross", "r_net", "mfe", "funding_sum"]
        w.writerow(cols + ["taken_BASE1H", "taken_EARLY"])
        ids = {v: {id(x) for x in tk[v]} for v in tk}
        for x in sorted(cands, key=lambda q: q["entry_t"]):
            w.writerow([x[k] for k in cols] + [int(id(x) in ids["BASE1H"]), int(id(x) in ids["EARLY"])])


# ---------------------------------------------------------------- stage B self-tests
def walk1(seed, n4=6000, vol=0.003):
    r = np.random.default_rng(seed)
    n = n4 * 4
    c = 100 * np.exp(np.cumsum(r.normal(0, vol, n)))
    o = np.concatenate([[100.0], c[:-1]])
    hh = np.maximum(o, c) * (1 + np.abs(r.normal(0, 0.0015, n)))
    ll = np.minimum(o, c) * (1 - np.abs(r.normal(0, 0.0015, n)))
    return pd.DataFrame({"time": T0 + np.arange(n) * HOUR, "open": o, "high": hh, "low": ll, "close": c, "qv": 1.25e7})


def agg4(df1):
    m = len(df1) // 4
    a = lambda k: df1[k].to_numpy(float)[:m * 4].reshape(m, 4)
    return pd.DataFrame({"time": df1["time"].to_numpy(np.int64)[:m * 4:4], "open": a("open")[:, 0], "high": a("high").max(1), "low": a("low").min(1),
                         "close": a("close")[:, 3], "qv": a("qv").sum(1)})


def fund_for(df1):
    ft = np.arange(float(df1["time"].iloc[0]), float(df1["time"].iloc[-1]) + 8 * HOUR, 8 * HOUR)
    return ft, np.full(len(ft), 0.0001)


def run_selftest():
    global HOLD_TRAIL
    run_selftest_chain()
    keep_hold = HOLD_TRAIL
    ntot_base = ntot_early = 0
    for seed in (31, 32, 33):
        d1 = walk1(seed)
        d4 = agg4(d1)
        ft, fr = fund_for(d1)
        HOLD_TRAIL = 60
        ref = make_candidates("R", d4, ft, fr)
        HOLD_TRAIL = HOLD_1H
        cs = stageb_candidates("R", d4, d1, ft, fr)
        HOLD_TRAIL = keep_hold
        last = int(d4["time"].iloc[-1]) - 300 * TF
        bs = [x for x in cs if x["kind"] == "BASE" and x["sig_t"] < last]
        rf = [x for x in ref if x["sig_t"] < last]
        kb = {(x["sig_t"], x["side"], round(x["risk_pct"], 9)) for x in bs}
        kr = {(x["sig_t"], x["side"], round(x["risk_pct"], 9)) for x in rf}
        check(kb == kr and len(bs) == len(rf), f"BASE signals of stage B equal the 4h make_candidates signals (seed {seed}: {len(bs)})")
        ntot_base += len(bs)
        es = [x for x in cs if x["kind"] == "EARLY"]
        ntot_early += len(es)
        for x in es:
            check(x["entry_t"] - x["sig_t"] in (HOUR, 2 * HOUR, 3 * HOUR) and x["j"] == (x["entry_t"] - x["sig_t"]) // HOUR - 1, "early entry is 1-3 hours after the 4h bar opens, before the next 4h open")
            check(x["entry_t"] < x["sig_t"] + TF, "early entry is inside the signal bar")
            check(0.01 <= x["risk_pct"] <= 0.12, "risk inside the filter")
            check((x["stop_px"] > x["entry_px"]) == (x["side"] == "SHORT"), "stop is on the correct side of the entry")
            check(x["exit_t"] >= x["entry_t"] and x["days"] > 0, "exit after entry")
        for x in bs:
            check(x["entry_t"] == x["sig_t"] + TF and x["j"] == 3, "base entry = next 4h open")
        # no look-ahead: for chosen trades, wreck all 1h data AFTER the entry bar (wide ranges, 3x volume); the same trade must come out identically
        if seed in (31, 32):
            pick = [x for x in es][::max(1, len(es) // 8)][:8] + [x for x in cs if x["kind"] == "BASE"][::max(1, len(bs) // 4)][:4]
            check(len(pick) >= 6, "enough trades picked for the look-ahead test")
            for x in pick:
                Tm = x["entry_t"]
                d1m = d1.copy()
                msk = d1m["time"] > Tm
                d1m.loc[msk, "high"] = d1m.loc[msk, "high"] * 1.3
                d1m.loc[msk, "low"] = d1m.loc[msk, "low"] * 0.7
                d1m.loc[msk, "qv"] = d1m.loc[msk, "qv"] * 3
                HOLD_TRAIL = HOLD_1H
                cm = stageb_candidates("R", agg4(d1m), d1m, ft, fr)
                HOLD_TRAIL = keep_hold
                want = (x["kind"], x["key"], x["j"], round(x["entry_px"], 9), round(x["stop_px"], 9))
                got = {(y["kind"], y["key"], y["j"], round(y["entry_px"], 9), round(y["stop_px"], 9)) for y in cm}
                check(want in got, f"{x['kind']} trade (trigger hour {x['j'] + 1}) is unchanged when all 1h data after its entry bar is wrecked (seed {seed})")
    # levels of the early rule cannot see bar i; the plain levels_at(i) can (sanity: the test is able to see the difference)
    d1 = walk1(41)
    d4 = agg4(d1)
    hh_, ll_ = d4["high"].to_numpy(float), d4["low"].to_numpy(float)
    pi_, pp_ = find_pivots(hh_, ll_)
    aa_ = float(np.mean(hh_ - ll_))
    diff_plain = diff_early = tested = 0
    for p in list(pi_)[:400:2]:
        i = int(p) + PIV
        if i < LOOKBACK or i >= len(d4) - 3:
            continue
        h2, l2 = hh_.copy(), ll_.copy()
        h2[i:] *= 1.3
        l2[i:] *= 0.7
        pi2, pp2 = find_pivots(h2, l2)
        diff_early += int(levels_early(i, pi_, pp_, aa_) != levels_early(i, pi2, pp2, aa_))
        diff_plain += int(levels_at(i, pi_, pp_, aa_) != levels_at(i, pi2, pp2, aa_))
        tested += 1
    check(tested >= 40, f"enough bars for the level look-ahead test ({tested})")
    check(diff_early == 0, "early-rule levels do not change when bar i and later are wrecked")
    check(diff_plain >= 1, f"sanity: plain levels_at(i) does see bar i ({diff_plain} of {tested} changed)")
    calls = []
    orig_le = levels_early
    globals()["levels_early"] = lambda *a_: (calls.append(1), orig_le(*a_))[1]
    try:
        HOLD_TRAIL = HOLD_1H
        cs_chk = stageb_candidates("R", agg4(walk1(31)), walk1(31), *fund_for(walk1(31)))
        HOLD_TRAIL = keep_hold
    finally:
        globals()["levels_early"] = orig_le
    check(len(calls) >= sum(1 for x in cs_chk if x["kind"] == "EARLY") > 0, "the early rule gets its levels through levels_early")
    check(ntot_base >= 40 and ntot_early >= 40, f"enough synthetic base ({ntot_base}) and early ({ntot_early}) signals")
    # funding window
    ft2 = np.array([1000.0, 5000.0, 9000.0])
    fr2 = np.array([1.0, 2.0, 4.0])
    check(funding_sum1(ft2, fr2, 1000.0, 1000.0) == 0.0, "funding settled exactly at the entry open is not paid, none later inside the bar")
    check(funding_sum1(ft2, fr2, 1000.0, 5000.0) == 2.0, "funding inside the exit bar is counted")
    check(funding_sum1(ft2, fr2, 0.0, 9000.0) == 7.0, "all three settlements are counted when they fall inside")
    # verdict logic on crafted trades
    def mkt(kind, key, sig_t, r, entry_t, side="SHORT", px=100.0, j=3, risk=0.03, sl=True):
        return {"pair": key[0], "side": side, "kind": kind, "j": j, "key": key, "sig_t": sig_t, "entry_t": entry_t, "exit_t": entry_t + HOUR, "reason": "SL" if sl else "TIME",
                "days": 0.5, "risk_pct": risk, "entry_px": px, "stop_px": px * 1.03, "r_gross": r, "r_net": r, "mfe": 0.0, "funding_sum": 0.0, "strength": 3.0}
    told, tnew = TRAIN_END - 10 * DAY, TRAIN_END + 10 * DAY
    good, bad = [], []
    for q in range(40):
        for per, tt in (("o", told), ("n", tnew)):
            key = (f"C{q}{per}", tt + q * 7200, -1)
            good.append(mkt("BASE", key, key[1], -1.0, key[1] + TF))
            good.append(mkt("EARLY", key, key[1], 0.5, key[1] + HOUR, px=101.0, j=0))
            bad.append(mkt("BASE", key, key[1], 0.5, key[1] + TF))
            bad.append(mkt("EARLY", key, key[1], -1.0, key[1] + HOUR, px=99.0, j=0))
            ko = (f"X{q}{per}", tt + q * 7200 + 3600, -1)
            good.append(mkt("EARLY", ko, ko[1], 1.0, ko[1] + HOUR, j=1))
            bad.append(mkt("EARLY", ko, ko[1], -0.5, ko[1] + HOUR, j=1))
    lg_, _ = stageb_report(good)
    lb_, _ = stageb_report(bad)
    check("EARLY BETTER" in "\n".join(lg_) and "EARLY NOT BETTER" not in "\n".join(lg_), "verdict: clearly better early entries are EARLY BETTER")
    check("EARLY NOT BETTER" in "\n".join(lb_), "verdict: clearly worse early entries are EARLY NOT BETTER")
    check("early entry price vs base +1.000%" in "\n".join(lg_) and "early entry price vs base -1.000%" in "\n".join(lb_), "price gain sign: higher short entry is better, lower is worse")
    txt_ = "\n".join(lg_)
    check("PAIRED" in txt_ and "EXTRA TRADES" in txt_ and "BASELINE-ONLY" in txt_ and "by trigger hour" in txt_, "report renders all blocks")
    print(f"ALL EARLY-SCREEN SELF-TESTS PASSED ({PASSED} checks)")


if __name__ == "__main__":'''
rep("def run_selftest():", "def run_selftest_chain():")
rep("        main()\n", "        main_early()\n")
rep('\n\nif __name__ == "__main__":', "\n" + BLOCK)
src = src.replace("print(f\"ALL OPT-SCREEN SELF-TESTS PASSED ({PASSED} checks)\")", "print(f\"exit self-tests passed ({PASSED} checks)\")")

sys.argv = ["lvar_early_screen.py"] + (["--selftest"] if selftest else [])
exec(compile(src, "lvar_early_generated", "exec"), {"__name__": "__main__"})
