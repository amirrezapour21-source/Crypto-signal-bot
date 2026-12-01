"""
BRT-S ENTRY-QUALITY SCREEN, SPOT-PRESSURE version (stage A-SPOT). Why: the live bot reads KuCoin candles, which have NO buyer/seller (taker) volume, and Binance futures / Bybit are blocked from GitHub servers
(probe 2026-12-01: fapi.binance.com HTTP 451, Bybit 403). The only reachable source with taker volume is Binance SPOT (data-api.binance.vision). So the pressure filters must be validated on SPOT taker volume.
Everything is the same as lvar_entry_screen.py (same signals, same 3 ATR trailing exit, same costs, same 70 futures coins, same train/test split, same pre-registered variants BOTH/EXT2/P1/P3/COMBO),
except: P1 / P3 / COMBO use the taker-buy share of the SPOT 4h bar of the same symbol (futures volume still drives the liquidity filter). Symbols without a spot 4h series (for example 1000-prefixed contracts) get no pressure data,
so they never pass P1 / P3 / COMBO, exactly as they would not in the live bot.
Selection rule (unchanged, fixed in advance): a variant is BETTER than BOTH only if, on BOTH TRAIN (entries 2022-11..2024-12) and TEST (2025-01..2026-10), its average net R is higher, the removed trades have a negative average net R, and it keeps at least 60% of BOTH's trades.
Usage: python lvar_entry_spot_screen.py [--selftest]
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
        raise SystemExit(f"SPOT PATCH FAILED (count={src.count(a)}): {a[:70]}")
    src = src.replace(a, b)


# 1. pressure comes from the spot columns when present
rep('qv_a, tb_a = df["qv"].to_numpy(float), df["tbq"].to_numpy(float)',
    'qv_a = df["qv_sp" if "qv_sp" in df.columns else "qv"].to_numpy(float)\n    tb_a = df["tbq_sp" if "tbq_sp" in df.columns else "tbq"].to_numpy(float)')

# 2. downloads: spot 4h monthly klines
rep('            tasks.append(("fu", s, f"{F.BASE}/monthly/fundingRate/{s}/{s}-fundingRate-{m}.zip"))',
    '            tasks.append(("fu", s, f"{F.BASE}/monthly/fundingRate/{s}/{s}-fundingRate-{m}.zip"))\n'
    '            tasks.append(("sp", s, f"https://data.binance.vision/data/spot/monthly/klines/{s}/4h/{s}-4h-{m}.zip"))')
rep('(parse_klines4(rows) if kind == "k4" else F.parse_funding(rows))', '(parse_klines4(rows) if kind in ("k4", "sp") else F.parse_funding(rows))')
rep('    kl, fu = {s: [] for s in selected}, {s: [] for s in selected}\n    cov = {"k4": [0, 0], "fu": [0, 0]}',
    '    kl, fu, sp = {s: [] for s in selected}, {s: [] for s in selected}, {s: [] for s in selected}\n    cov = {"k4": [0, 0], "fu": [0, 0], "sp": [0, 0]}')
rep('(kl if kind == "k4" else fu)[s].extend(data)', '({"k4": kl, "fu": fu, "sp": sp})[kind][s].extend(data)')
rep('''| funding {cov['fu'][0]}/{cov['fu'][1]}")''', '''| funding {cov['fu'][0]}/{cov['fu'][1]} | SPOT 4h klines {cov['sp'][0]}/{cov['sp'][1]}")''')
rep('        df = df[df["time"] < end_t].reset_index(drop=True)\n        if len(df) >= 600:\n            frames[s] = df',
    '        df = df[df["time"] < end_t].reset_index(drop=True)\n        df = merge_spot(df, sp[s])\n        if len(df) >= 600:\n            frames[s] = df')
rep('''L.append(f"symbols with usable data: {used} |''', '''L.append(f"symbols with spot pressure data: {sum(1 for q in frames.values() if q['qv_sp'].notna().sum() > 600)} of {len(frames)}")
    L.append(f"symbols with usable data: {used} |''')

# 3. names and header
src = src.replace("lvar_entry_result.txt", "lvar_entry_spot_result.txt").replace("lvar_entry_trades.csv", "lvar_entry_spot_trades.csv")
rep("BRT-S ENTRY-QUALITY SCREEN stage A (long and short,", "BRT-S ENTRY-QUALITY SCREEN stage A-SPOT (pressure = Binance SPOT taker volume, since only spot is reachable live; futures volume still drives the liquidity filter; long and short,")

# 4. helper + self-tests
HELP = r'''

def merge_spot(df, spot_kl):
    """add the spot quote volume and taker-buy quote volume of the same 4h bar (NaN where the spot bar is missing)"""
    if not spot_kl:
        out = df.copy()
        out["qv_sp"] = np.nan
        out["tbq_sp"] = np.nan
        return out
    spf = X.build_frame4(spot_kl)[["time", "qv", "tbq"]].rename(columns={"qv": "qv_sp", "tbq": "tbq_sp"})
    return df.merge(spf, on="time", how="left")


def run_selftest():
    run_selftest_entry()
    # merge: aligned by time, missing spot bars become NaN, no spot at all gives NaN columns
    d4 = pd.DataFrame({"time": [1000, 15400, 29800], "open": [1.0, 1, 1], "high": [2.0, 2, 2], "low": [0.5, 0.5, 0.5], "close": [1.5, 1.5, 1.5], "qv": [10.0, 10, 10], "tbq": [1.0, 1, 1]})
    spk = [(1000, 1, 2, 0.5, 1.5, 7.0, 3.0), (29800, 1, 2, 0.5, 1.5, 8.0, 2.0)]
    mg = merge_spot(d4, spk)
    check(list(mg["time"]) == [1000, 15400, 29800] and mg["qv_sp"].iloc[0] == 7.0 and np.isnan(mg["qv_sp"].iloc[1]) and mg["tbq_sp"].iloc[2] == 2.0, "spot bars are merged by time, missing bars are NaN")
    check(mg["qv"].tolist() == [10.0, 10.0, 10.0] and mg["tbq"].tolist() == [1.0, 1.0, 1.0], "futures volume columns stay untouched")
    nm = merge_spot(d4, [])
    check(nm["qv_sp"].isna().all() and nm["tbq_sp"].isna().all() and len(nm) == 3, "no spot series gives NaN pressure columns")
    # candidates take pressure from the spot columns, not the futures ones
    for seed in (51, 52):
        df = walk(seed, n=9000)
        df["qv_sp"] = df["qv"] * 0.3
        df["tbq_sp"] = df["qv_sp"] * 0.2
        cs = cands_of(df)
        check(len(cs) > 5 and all(abs(x["tbr_i"] - 0.2) < 1e-12 and abs(x["dlt3"] - (-0.6)) < 1e-12 for x in cs), f"pressure uses the spot columns (seed {seed}, {len(cs)} signals)")
        df2 = df.copy()
        df2["qv_sp"] = np.nan
        cs2 = cands_of(df2)
        check(len(cs2) == len(cs) and all(not np.isfinite(x["tbr_i"]) and not np.isfinite(x["dlt3"]) for x in cs2), "missing spot data gives NaN pressure but the same signals")
        check(not any(keep("P1", x, {}) or keep("P3", x, {}) or keep("COMBO", x, {}) for x in cs2), "signals without spot data never pass P1, P3 or COMBO")
        check(all(keep("BOTH", x, {}) for x in cs2), "BOTH keeps signals even without spot data")
    # downloader accepts the spot kind
    keep_fetch, keep_read = F.fetch, F.read_zip_rows
    F.fetch = lambda url: b"x"
    F.read_zip_rows = lambda c: [["1650000000000", "1", "2", "0.5", "1.5", "10", "x", "123.0", "5", "6", "45.5", "0"]]
    try:
        kind, sym, data = X.job4(("sp", "BTCUSDT", "u"))
    finally:
        F.fetch, F.read_zip_rows = keep_fetch, keep_read
    check(kind == "sp" and len(data) == 1 and data[0][5] == 123.0 and data[0][6] == 45.5, "spot rows are parsed like futures rows (quote volume, taker-buy quote volume)")
    print(f"ALL SPOT-SCREEN SELF-TESTS PASSED ({PASSED} checks)")


if __name__ == "__main__":'''
rep("def run_selftest():", "def run_selftest_entry():")
rep('\n\nif __name__ == "__main__":', HELP)

sys.argv = ["lvar_entry_spot_screen.py"] + (["--selftest"] if selftest else [])
exec(compile(src, "lvar_entry_spot_generated", "exec"), {"__name__": "__main__"})
