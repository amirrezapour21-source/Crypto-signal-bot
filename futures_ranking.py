"""Read-only tool: ranks KuCoin USDT perpetual futures by 24h traded value.
Writes futures_ranking.txt (human report) and data/futures_contracts.json (raw numbers).
It never trades and never touches any bot or state file.
Run: python futures_ranking.py        (selftest: python futures_ranking.py --selftest)"""
import json
import os
import sys
import time
from datetime import datetime, timezone

URL = "https://api-futures.kucoin.com/api/v1/contracts/active"
OUT_TXT = "futures_ranking.txt"
OUT_JSON = "data/futures_contracts.json"

# the 40 coins the bots use now (same list as V2 and the old shorts)
CURRENT_40 = [s + "USDTM" for s in (
    "XBT ETH XRP BNB SOL DOGE ADA TRX AVAX LINK TON SHIB DOT BCH LTC UNI NEAR APT ARB OP SUI HBAR AAVE INJ "
    "FIL TAO HYPE XLM PEPE ATOM ETC ICP RENDER WLD ENA ONDO SEI TIA JUP FET").split()]


def fnum(x):
    try:
        v = float(x)
        return v if v == v else 0.0
    except (TypeError, ValueError):
        return 0.0


def build_rows(items):
    rows = []
    for c in items:
        if str(c.get("quoteCurrency")) != "USDT":
            continue
        if c.get("isInverse") in (True, "true", "True"):
            continue
        if str(c.get("status")) != "Open":
            continue
        mult = abs(fnum(c.get("multiplier")))
        last = fnum(c.get("lastTradePrice"))
        mark = fnum(c.get("markPrice")) or last
        price = last or mark
        vol = abs(fnum(c.get("volumeOf24h")))
        rows.append({
            "symbol": str(c.get("symbol")),
            "base": str(c.get("baseCurrency")),
            "multiplier": mult,
            "price": price,
            "turnover24h": abs(fnum(c.get("turnoverOf24h"))),
            "volume_contracts_24h": vol,
            "notional_check": vol * mult * price,
            "open_interest_usdt": abs(fnum(c.get("openInterest"))) * mult * mark,
        })
    rows.sort(key=lambda r: -r["turnover24h"])
    return rows


def fm(x):
    return f"{x / 1e6:,.1f}"


def build_report(rows, now_utc):
    total = sum(r["turnover24h"] for r in rows) or 1.0
    lines = [
        f"KuCoin USDT perpetual futures ranking by 24h traded value (USDT)",
        f"time (UTC): {now_utc}",
        f"contracts: {len(rows)}   total 24h turnover: {fm(total)} M USDT",
        "columns: rank | symbol | 24h turnover M | share % | cumulative % | open interest M | check",
        "check = OK when turnover matches volume x multiplier x price (within 2x), otherwise CHECK",
        "* = in the current 40-coin list",
        "",
    ]
    cum = 0.0
    rank_of = {}
    for i, r in enumerate(rows, 1):
        rank_of[r["symbol"]] = i
        cum += r["turnover24h"]
        if i > 100:
            continue
        ok = "OK"
        if r["turnover24h"] > 0 and r["notional_check"] > 0:
            ratio = r["notional_check"] / r["turnover24h"]
            if ratio < 0.5 or ratio > 2.0:
                ok = "CHECK"
        star = "*" if r["symbol"] in CURRENT_40 else " "
        lines.append(
            f"{i:>3} {star} {r['symbol']:<14} {fm(r['turnover24h']):>10} {100 * r['turnover24h'] / total:>6.2f} "
            f"{100 * cum / total:>6.1f} {fm(r['open_interest_usdt']):>10}  {ok}"
        )
    top40 = [r["symbol"] for r in rows[:40]]
    lines += ["", "--- compare with the current 40-coin list ---"]
    out_of_top = [(s, rank_of.get(s)) for s in CURRENT_40 if rank_of.get(s) is None or rank_of[s] > 40]
    lines.append("In the current list but NOT in the real top 40 (symbol, real rank):")
    lines.append(", ".join(f"{s}:{rk if rk else 'not listed'}" for s, rk in out_of_top) or "none")
    missing = [s for s in top40 if s not in CURRENT_40]
    lines.append("In the real top 40 but NOT in the current list:")
    lines.append(", ".join(f"{s}:{rank_of[s]}" for s in missing) or "none")
    return "\n".join(lines) + "\n"


def fetch_items():
    import requests
    last_err = None
    for attempt in range(4):
        try:
            r = requests.get(URL, timeout=30)
            r.raise_for_status()
            j = r.json()
            if str(j.get("code")) != "200000" or not isinstance(j.get("data"), list):
                raise RuntimeError(f"BAD_RESPONSE code={j.get('code')}")
            return j["data"]
        except Exception as e:  # noqa: BLE001
            last_err = e
            time.sleep(3 + attempt * 3)
    raise RuntimeError(f"FETCH_FAILED: {last_err}")


def selftest():
    items = [
        {"symbol": "XBTUSDTM", "baseCurrency": "XBT", "quoteCurrency": "USDT", "isInverse": False, "status": "Open",
         "multiplier": 0.001, "lastTradePrice": "90000", "markPrice": 90010, "volumeOf24h": 5000000,
         "turnoverOf24h": "450000000", "openInterest": "3000000"},
        {"symbol": "ETHUSDTM", "baseCurrency": "ETH", "quoteCurrency": "USDT", "isInverse": False, "status": "Open",
         "multiplier": 0.01, "lastTradePrice": 3000, "markPrice": 3001, "volumeOf24h": 9000000,
         "turnoverOf24h": 270000000, "openInterest": 8000000},
        {"symbol": "XBTUSDM", "baseCurrency": "XBT", "quoteCurrency": "USD", "isInverse": True, "status": "Open",
         "multiplier": -1, "lastTradePrice": 90000, "volumeOf24h": 1, "turnoverOf24h": 1e12, "openInterest": 1},
        {"symbol": "XBTUSDCM", "baseCurrency": "XBT", "quoteCurrency": "USDC", "isInverse": False, "status": "Open",
         "multiplier": 0.001, "lastTradePrice": 90000, "volumeOf24h": 1, "turnoverOf24h": 1e12, "openInterest": 1},
        {"symbol": "OLDUSDTM", "baseCurrency": "OLD", "quoteCurrency": "USDT", "isInverse": False, "status": "Paused",
         "multiplier": 1, "lastTradePrice": 1, "volumeOf24h": 1, "turnoverOf24h": 1e12, "openInterest": 1},
        {"symbol": "SMALLUSDTM", "baseCurrency": "SMALL", "quoteCurrency": "USDT", "isInverse": False, "status": "Open",
         "multiplier": 1, "lastTradePrice": 0.5, "volumeOf24h": 100, "turnoverOf24h": 50, "openInterest": 10},
        {"symbol": "BADUSDTM", "baseCurrency": "BAD", "quoteCurrency": "USDT", "isInverse": False, "status": "Open",
         "multiplier": "x", "lastTradePrice": None, "volumeOf24h": "", "turnoverOf24h": None, "openInterest": None},
    ]
    rows = build_rows(items)
    syms = [r["symbol"] for r in rows]
    assert syms == ["XBTUSDTM", "ETHUSDTM", "SMALLUSDTM", "BADUSDTM"], syms
    assert abs(rows[0]["notional_check"] - 5000000 * 0.001 * 90000) < 1e-6
    assert abs(rows[1]["open_interest_usdt"] - 8000000 * 0.01 * 3001) < 1e-6
    rep = build_report(rows, "2000-01-01 00:00")
    assert "XBTUSDTM" in rep and "not listed" in rep and "OK" in rep
    assert "XBTUSDM" not in rep and "OLDUSDTM" not in rep and "XBTUSDCM" not in rep
    print("SELFTEST OK")


def main():
    items = fetch_items()
    rows = build_rows(items)
    if len(rows) < 100:
        raise RuntimeError(f"TOO_FEW_CONTRACTS: {len(rows)}")
    if rows[0]["symbol"] not in ("XBTUSDTM", "ETHUSDTM"):
        raise RuntimeError(f"UNEXPECTED_TOP: {rows[0]['symbol']}")
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")
    rep = build_report(rows, now_utc)
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump({"time_utc": now_utc, "rows": rows}, f, indent=1)
    with open(OUT_TXT, "w", encoding="utf-8") as f:
        f.write(rep)
    print(rep[:3000])


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    else:
        main()
