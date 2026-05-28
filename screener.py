"""
Stock screener: bullish breakout setups with high relative volume.
Market data  → Alpaca (alpaca-py)
Fundamentals → SEC EDGAR XBRL API (no extra key required)
Criteria, thresholds, and run parameters are all in config.json.
API keys are loaded from environment variables (see .env.example).
"""

import json
import logging
import re
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, date
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests

# ── Alpaca imports ────────────────────────────────────────────────────────────
from alpaca.data import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.data.enums import Adjustment, DataFeed

try:
    from alpaca.data import OptionHistoricalDataClient
    from alpaca.data.requests import OptionChainRequest
    _HAS_OPT = True
except ImportError:
    _HAS_OPT = False

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("screener")

# ── SEC rate limiting ──────────────────────────────────────────────────────────
SEC_HEADERS = {"User-Agent": "StockScreenerBot research@stockbot.local"}
SEC_DELAY   = 0.12   # ≤10 req/sec

_cik_map:  Dict[str, str] = {}
_cik_lock: threading.Lock = threading.Lock()

# ── Alpaca client factories (keys come from config.json) ──────────────────────

def _alpaca_keys(config: dict) -> tuple:
    alp = config.get("alpaca", {})
    key = alp.get("api_key", "")
    sec = alp.get("secret_key", "")
    if not key or not sec or key == "YOUR_API_KEY_HERE":
        raise RuntimeError(
            "Alpaca API keys not configured.\n"
            "Edit config.json → alpaca.api_key and alpaca.secret_key.\n"
            "Free account + paper-trading keys work: https://alpaca.markets"
        )
    return key, sec

def _stock_client(config: dict) -> StockHistoricalDataClient:
    key, sec = _alpaca_keys(config)
    return StockHistoricalDataClient(key, sec)

def _opt_client(config: dict) -> Optional[object]:
    if not _HAS_OPT:
        return None
    key, sec = _alpaca_keys(config)
    return OptionHistoricalDataClient(key, sec)

def _feed(config: dict) -> DataFeed:
    feed_str = config.get("alpaca", {}).get("feed", "iex").lower()
    return DataFeed.SIP if feed_str == "sip" else DataFeed.IEX

# ── Config ─────────────────────────────────────────────────────────────────────

def load_config(path: str = "config.json") -> dict:
    with open(path) as f:
        return json.load(f)

# ── Universe ───────────────────────────────────────────────────────────────────

_SP500_FALLBACK = [
    "AAPL","MSFT","GOOGL","AMZN","NVDA","META","TSLA","BRK-B","UNH","JNJ",
    "V","XOM","MA","JPM","PG","HD","CVX","LLY","ABBV","MRK","PEP","AVGO",
    "KO","COST","WMT","BAC","TMO","CSCO","MCD","ABT","ACN","CRM","DHR","NEE",
    "DIS","VZ","ADBE","PM","TXN","WFC","BMY","CMCSA","RTX","UPS","T","HON",
    "NFLX","ORCL","QCOM","LIN","AMD","INTC","IBM","CAT","SBUX","GE","NOW",
    "ELV","INTU","PLD","MDLZ","BKNG","ADP","GS","DE","ISRG","AMT","SPGI",
    "MO","SYK","MMC","TJX","BLK","C","CI","REGN","ZTS","CB","MMM","FIS",
    "DUK","AXP","SO","BA","USB","GILD","MU","MS","PNC","ICE","CL","EMR",
    "EOG","HCA","EW","NSC","KLAC","F","GM","LRCX","AMAT","APD","ETN","PYPL",
    "PANW","CRWD","SNOW","DDOG","ZS","NET","FTNT","MDB","WDAY","TEAM",
    "UBER","ABNB","DASH","ROKU","SPOT","PINS","SNAP","TTD","RBLX",
    "COIN","HOOD","SQ","SHOP","MELI","SE","DKNG","MGM","PENN","LVS",
    "WYNN","CZR","PLTR","AI","PATH","U","GTLB","HUBS","BRZE",
]

_INVALID_CHARS    = set("^/+$*~%.@#!")
_INVALID_SUFFIXES = ("W","WS","WT","R","U","RT","WI","PA","PB","PC","PD","PE","PF","PG","PH")

def _is_common_stock(sym: str) -> bool:
    if not sym or len(sym) > 5:
        return False
    if any(c in sym for c in _INVALID_CHARS):
        return False
    upper = sym.upper()
    for suf in _INVALID_SUFFIXES:
        if upper.endswith(suf) and len(upper) > len(suf):
            return False
    return True


def get_sp500_tickers() -> List[str]:
    try:
        tables = pd.read_html(
            "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
            attrs={"id": "constituents"},
        )
        tickers = tables[0]["Symbol"].str.replace(".", "-", regex=False).tolist()
        return [t.strip() for t in tickers if t.strip()]
    except Exception as e:
        logger.warning(f"S&P 500 fetch failed ({e}), using fallback list")
        return _SP500_FALLBACK


def get_all_us_tickers() -> List[str]:
    """All common-stock tickers on NASDAQ, NYSE, and AMEX via NASDAQ's public files."""
    tickers: List[str] = []
    # (url, sym_col, etf_col, test_col, alt_sym_col)
    sources = [
        ("https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt", 0, 6, 3, None),
        ("https://www.nasdaqtrader.com/dynamic/SymDir/otherlisted.txt",  0, 4, 6, 7),
    ]
    for url, si, ei, ti, ai in sources:
        try:
            resp = requests.get(url, timeout=20)
            resp.raise_for_status()
            for line in resp.text.strip().splitlines()[1:]:
                parts = line.split("|")
                min_c = max(si, ei, ti, ai or 0) + 1
                if len(parts) < min_c:
                    continue
                if parts[ei].strip().upper() == "Y" or parts[ti].strip().upper() == "Y":
                    continue
                candidates = [parts[si].strip()]
                if ai is not None:
                    alt = parts[ai].strip()
                    if alt and alt not in candidates:
                        candidates.append(alt)
                for sym in candidates:
                    if sym and sym.replace("-", "").isalnum() and _is_common_stock(sym):
                        tickers.append(sym)
                        break
        except Exception as e:
            logger.warning(f"Ticker list fetch failed ({url}): {e}")
    unique = list(dict.fromkeys(tickers))
    logger.info(f"All-US universe: {len(unique)} tickers")
    return unique


def build_universe(config: dict) -> List[str]:
    universe = config["screening"].get("universe", "sp500")
    if universe == "all":
        base = get_all_us_tickers() or get_sp500_tickers()
    elif universe == "sp500":
        base = get_sp500_tickers()
    else:
        base = _SP500_FALLBACK
    custom = config["screening"].get("custom_universe", [])
    return list(dict.fromkeys(custom + base))   # custom tickers first

# ── SEC EDGAR helpers ──────────────────────────────────────────────────────────

def _load_cik_map() -> Dict[str, str]:
    global _cik_map
    with _cik_lock:
        if _cik_map:
            return _cik_map
        try:
            resp = requests.get(
                "https://www.sec.gov/files/company_tickers.json",
                headers=SEC_HEADERS, timeout=15,
            )
            _cik_map = {v["ticker"].upper(): str(v["cik_str"]) for v in resp.json().values()}
            logger.info(f"SEC CIK map loaded: {len(_cik_map)} entries")
        except Exception as e:
            logger.warning(f"SEC CIK map load failed: {e}")
        return _cik_map


_SIC_SECTORS = [
    (range(100,  1000),  "Agriculture"),
    (range(1000, 1500),  "Mining"),
    (range(1500, 2000),  "Construction"),
    (range(2000, 4000),  "Manufacturing"),
    (range(4000, 4900),  "Transportation & Utilities"),
    (range(4900, 5000),  "Utilities"),
    (range(5000, 5200),  "Wholesale Trade"),
    (range(5200, 6000),  "Retail Trade"),
    (range(6000, 6800),  "Finance & Real Estate"),
    (range(7000, 8000),  "Services"),
    (range(8000, 9000),  "Health & Professional Services"),
    (range(9000, 9999),  "Public Administration"),
]

def _sic_to_sector(sic_str: str) -> str:
    try:
        sic = int(sic_str)
        for rng, name in _SIC_SECTORS:
            if sic in rng:
                return name
    except Exception:
        pass
    return "N/A"


def _latest_xbrl_val(section: dict, concepts: List[str]) -> Optional[float]:
    """Return the most recently filed annual value for any of the XBRL concept names."""
    for name in concepts:
        concept = section.get(name, {})
        for unit_key in ("USD", "shares"):
            entries = concept.get("units", {}).get(unit_key, [])
            if not entries:
                continue
            annual = [
                e for e in entries
                if e.get("form") in ("10-K", "10-K/A", "20-F", "40-F")
                and e.get("val") is not None
            ]
            if not annual:
                annual = [e for e in entries if e.get("val") is not None]
            if annual:
                best = max(annual, key=lambda e: e.get("filed", ""))
                return float(best["val"])
    return None


def get_sec_fundamentals(ticker: str) -> Dict:
    """Company info + balance sheet from SEC EDGAR (no API key required)."""
    result: Dict = {
        "company":       ticker,
        "industry":      "N/A",
        "sector":        "N/A",
        "total_assets":  None,
        "total_debt":    None,
        "shares_out":    None,   # used to estimate market cap
        "float_shares":  None,
    }
    try:
        cik_map = _load_cik_map()
        cik = cik_map.get(ticker.upper())
        if not cik:
            return result
        cik_padded = cik.zfill(10)

        # Company info from submissions
        time.sleep(SEC_DELAY)
        sub = requests.get(
            f"https://data.sec.gov/submissions/CIK{cik_padded}.json",
            headers=SEC_HEADERS, timeout=10,
        )
        if sub.ok:
            s = sub.json()
            result["company"]  = s.get("name", ticker)
            result["industry"] = s.get("sicDescription") or "N/A"
            result["sector"]   = _sic_to_sector(s.get("sic", ""))

        # Financial facts from XBRL
        time.sleep(SEC_DELAY)
        facts_resp = requests.get(
            f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik_padded}.json",
            headers=SEC_HEADERS, timeout=15,
        )
        if not facts_resp.ok:
            return result

        gaap = facts_resp.json().get("facts", {}).get("us-gaap", {})
        dei  = facts_resp.json().get("facts", {}).get("dei",     {})

        result["total_assets"] = _latest_xbrl_val(gaap, ["Assets"])
        result["total_debt"]   = _latest_xbrl_val(gaap, [
            "LongTermDebt", "LongTermDebtNoncurrent",
            "DebtAndCapitalLeaseObligations", "LongTermDebtAndCapitalLeaseObligation",
        ])
        result["shares_out"] = (
            _latest_xbrl_val(gaap, ["CommonStockSharesOutstanding"])
            or _latest_xbrl_val(dei,  ["EntityCommonStockSharesOutstanding"])
        )

    except Exception as e:
        logger.debug(f"SEC fundamentals error {ticker}: {e}")
    return result

# ── Insider buying check ───────────────────────────────────────────────────────

def check_insider_buying(ticker: str, days: int = 2) -> Optional[Dict]:
    try:
        cik_map = _load_cik_map()
        cik = cik_map.get(ticker.upper())
        if not cik:
            return None

        cik_padded = cik.zfill(10)
        time.sleep(SEC_DELAY)
        resp = requests.get(
            f"https://data.sec.gov/submissions/CIK{cik_padded}.json",
            headers=SEC_HEADERS, timeout=10,
        )
        if not resp.ok:
            return None

        recent    = resp.json().get("filings", {}).get("recent", {})
        forms     = recent.get("form", [])
        dates     = recent.get("filingDate", [])
        accessions= recent.get("accessionNumber", [])
        prim_docs = recent.get("primaryDocument", [""] * len(forms))
        cutoff    = datetime.now() - timedelta(days=days)
        purchases = []

        for form, dt_str, acc, pdoc in zip(forms, dates, accessions, prim_docs):
            if form not in ("4", "4/A"):
                continue
            try:
                if datetime.strptime(dt_str, "%Y-%m-%d") < cutoff:
                    continue
            except Exception:
                continue
            acc_clean  = acc.replace("-", "")
            confirmed  = False
            for fname in filter(None, [pdoc, "form4.xml", "form4.htm"]):
                xml_url = (
                    f"https://www.sec.gov/Archives/edgar/data/{cik}/"
                    f"{acc_clean}/{fname}"
                )
                try:
                    time.sleep(SEC_DELAY)
                    xr = requests.get(xml_url, headers=SEC_HEADERS, timeout=8)
                    if xr.ok and "<transactionCode>" in xr.text:
                        confirmed = bool(re.search(
                            r"<transactionCode>\s*P\s*</transactionCode>", xr.text
                        ))
                        break
                except Exception:
                    pass
            purchases.append({"date": dt_str, "accession": acc, "confirmed_purchase": confirmed})

        if not purchases:
            return None
        confirmed_list = [p for p in purchases if p["confirmed_purchase"]]
        return {
            "count":                len(purchases),
            "confirmed_count":      len(confirmed_list),
            "dates":                [p["date"] for p in purchases],
            "is_confirmed_purchase": len(confirmed_list) > 0,
        }
    except Exception as e:
        logger.debug(f"Insider check error {ticker}: {e}")
        return None

# ── Technical helpers ─────────────────────────────────────────────────────────

def _alpaca_to_df(bars_df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """Convert Alpaca BarSet DataFrame to a standardised OHLCV frame."""
    df = bars_df.copy()
    # Drop symbol level if MultiIndex
    if isinstance(df.index, pd.MultiIndex):
        if "symbol" in df.index.names:
            df = df.xs(symbol, level="symbol")
        else:
            df = df.xs(symbol, level=0)
    # Normalise column names
    df = df.rename(columns={
        "open": "Open", "high": "High", "low": "Low",
        "close": "Close", "volume": "Volume",
    })
    # Ensure tz-naive index
    if hasattr(df.index, "tz") and df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    return df[["Open", "High", "Low", "Close", "Volume"]].dropna()


def calculate_rvol_day(hist: pd.DataFrame, avg_days: int = 20) -> float:
    if len(hist) < avg_days + 1:
        return 1.0
    avg = float(hist["Volume"].iloc[-(avg_days + 1):-1].mean())
    today = float(hist["Volume"].iloc[-1])
    return round(today / avg, 3) if avg > 0 else 1.0


def calculate_rvol_week(hist: pd.DataFrame) -> float:
    if len(hist) < 25:
        return 1.0
    h = hist.copy()
    h.index = pd.to_datetime(h.index)
    if h.index.tz is not None:
        h.index = h.index.tz_localize(None)
    today = h.index[-1]
    ws = today - pd.Timedelta(days=today.weekday())
    curr = float(h[h.index >= ws]["Volume"].sum())
    prior = []
    for i in range(1, 5):
        s = ws - pd.Timedelta(weeks=i)
        e = s + pd.Timedelta(weeks=1)
        v = float(h[(h.index >= s) & (h.index < e)]["Volume"].sum())
        if v > 0:
            prior.append(v)
    avg = float(np.mean(prior)) if prior else 0.0
    return round(curr / avg, 3) if avg > 0 else 1.0


def calculate_support_resistance(
    hist: pd.DataFrame,
    window: int = 5,
    tolerance: float = 0.005,
) -> Tuple[List[float], List[float]]:
    highs   = hist["High"].values
    lows    = hist["Low"].values
    current = float(hist["Close"].iloc[-1])
    raw_res, raw_sup = [], []

    for i in range(window, len(hist) - window):
        if highs[i] == highs[i - window: i + window + 1].max():
            raw_res.append(float(highs[i]))
        if lows[i] == lows[i - window: i + window + 1].min():
            raw_sup.append(float(lows[i]))

    def consolidate(levels: List[float]) -> List[float]:
        if not levels:
            return []
        out = [sorted(levels)[0]]
        for lvl in sorted(levels)[1:]:
            if (lvl - out[-1]) / out[-1] > tolerance:
                out.append(lvl)
        return out

    res = sorted([r for r in consolidate(raw_res) if r > current * 1.001])[:4]
    sup = sorted([s for s in consolidate(raw_sup) if s < current * 0.999], reverse=True)[:4]
    return sup, res

# ── Options (Alpaca) ──────────────────────────────────────────────────────────

_OCC_RE = re.compile(r"([A-Z]+)(\d{6})([CP])(\d+)$")

def _parse_occ(symbol: str) -> Tuple[Optional[str], Optional[str]]:
    """Return (expiration_iso, type) from an OCC option symbol."""
    m = _OCC_RE.match(symbol.upper())
    if not m:
        return None, None
    yymmdd = m.group(2)
    exp_iso = f"20{yymmdd[:2]}-{yymmdd[2:4]}-{yymmdd[4:6]}"
    return exp_iso, m.group(3)   # ('2025-06-20', 'C') or 'P'


def get_put_call_ratio(ticker: str, config: dict) -> Tuple[float, List[str]]:
    """Put/Call ratio from Alpaca options chain (next 3 expirations)."""
    if not _HAS_OPT:
        logger.debug(f"OptionHistoricalDataClient not available; skipping {ticker}")
        return 0.2, []   # neutral default so filter passes

    try:
        client = _opt_client(config)
        exp_end = date.today() + timedelta(days=90)
        req = OptionChainRequest(
            underlying_symbol=ticker,
            expiration_date_gte=str(date.today()),
            expiration_date_lte=str(exp_end),
        )
        chain = client.get_option_chain(req)
        if not chain:
            return 0.2, []

        put_oi: Dict[str, int] = {}
        call_oi: Dict[str, int] = {}

        for sym, snap in chain.items():
            exp, ctype = _parse_occ(sym)
            if exp is None:
                continue
            oi = int(getattr(snap, "open_interest", None) or 0)
            if ctype == "P":
                put_oi[exp]  = put_oi.get(exp, 0)  + oi
            else:
                call_oi[exp] = call_oi.get(exp, 0) + oi

        expirations = sorted(set(put_oi) | set(call_oi))[:3]
        total_p = sum(put_oi.get(e, 0)  for e in expirations)
        total_c = sum(call_oi.get(e, 0) for e in expirations)
        ratio   = round(total_p / total_c, 4) if total_c > 0 else 1.0
        return ratio, expirations

    except Exception as e:
        logger.debug(f"Options error {ticker}: {e}")
        return 0.2, []   # default so P/C filter doesn't block

# ── Bulk pre-filter (Alpaca multi-symbol bars) ────────────────────────────────

def bulk_pre_filter(tickers: List[str], config: dict) -> List[str]:
    cr    = config["criteria"]
    tech  = config["technical"]
    avg_d = tech.get("rvol_avg_days", 20)
    days  = tech.get("history_days", 60)
    feed  = _feed(config)

    start = datetime.now() - timedelta(days=days + 30)
    client = _stock_client(config)

    all_bars: Dict[str, pd.DataFrame] = {}
    batch_size = 500
    logger.info(f"Alpaca bulk bars for {len(tickers)} tickers...")

    for i in range(0, len(tickers), batch_size):
        batch = tickers[i: i + batch_size]
        try:
            req = StockBarsRequest(
                symbol_or_symbols=batch,
                timeframe=TimeFrame.Day,
                start=start,
                end=datetime.now(),
                adjustment=Adjustment.ALL,
                feed=feed,
                limit=None,
            )
            bars_df = client.get_stock_bars(req).df
            if bars_df.empty:
                continue
            idx = bars_df.index
            if isinstance(idx, pd.MultiIndex):
                sym_level = idx.names.index("symbol") if "symbol" in idx.names else 0
                for sym in idx.get_level_values(sym_level).unique():
                    all_bars[sym] = _alpaca_to_df(bars_df, sym)
            else:
                # Single-ticker edge case (batch size=1)
                all_bars[batch[0]] = bars_df.rename(columns={
                    "open":"Open","high":"High","low":"Low",
                    "close":"Close","volume":"Volume",
                })
        except Exception as e:
            logger.warning(f"Alpaca bulk bars batch {i}: {e}")

    logger.info(f"Bars received for {len(all_bars)} symbols. Applying pre-filter...")

    min_rvol  = cr["min_rvol_day"]
    max_pct   = cr["max_pct_to_resistance"]
    mom_days  = cr.get("bullish_momentum_days", 5)
    min_price = cr.get("min_price", 5.0)
    candidates = []

    for sym, df in all_bars.items():
        if len(df) < avg_d + 1:
            continue
        try:
            price = float(df["Close"].iloc[-1])
            if price < min_price:
                continue
            avg_vol   = float(df["Volume"].iloc[-(avg_d + 1):-1].mean())
            today_vol = float(df["Volume"].iloc[-1])
            if avg_vol <= 0 or today_vol / avg_vol < min_rvol:
                continue
            if len(df) > mom_days and price <= float(df["Close"].iloc[-mom_days]):
                continue
            recent_high = float(df["High"].iloc[-20:].max())
            if recent_high <= price:
                continue
            if (recent_high - price) / price > max_pct:
                continue
            candidates.append(sym)
        except Exception:
            continue

    logger.info(f"Pre-filter: {len(tickers)} → {len(candidates)} candidates")
    return candidates

# ── Single-ticker detailed screen ─────────────────────────────────────────────

def screen_ticker(
    ticker: str,
    config: dict,
    insider_info: Optional[Dict] = None,
) -> Optional[Dict]:
    """
    Returns a result dict if the ticker passes, or None.

    Inclusion logic (OR):
      - Passes all technical criteria, OR
      - Has confirmed insider buying in the last N days
    Both paths still enforce min_price and min_market_cap.
    """
    cr       = config["criteria"]
    tech     = config["technical"]
    exit_cfg = config["exit_phases"]
    feed     = _feed(config)
    days     = tech.get("history_days", 60)
    start    = datetime.now() - timedelta(days=days + 30)

    has_insider = bool(insider_info and insider_info.get("count", 0) > 0)

    try:
        # ── Alpaca: historical bars ──────────────────────────────────────────
        client = _stock_client(config)
        req = StockBarsRequest(
            symbol_or_symbols=ticker,
            timeframe=TimeFrame.Day,
            start=start,
            end=datetime.now(),
            adjustment=Adjustment.ALL,
            feed=feed,
            limit=None,
        )
        bars_df = client.get_stock_bars(req).df
        if bars_df is None or bars_df.empty:
            return None

        hist = _alpaca_to_df(bars_df, ticker)
        if len(hist) < 21:
            return None

        price = float(hist["Close"].iloc[-1])

        # ── Hard gates (apply to ALL paths) ─────────────────────────────────
        if price < cr.get("min_price", 1.0):
            return None

        # ── Technical metrics (always computed for display) ──────────────────
        rvol_d = calculate_rvol_day(hist, tech.get("rvol_avg_days", 20))
        rvol_w = calculate_rvol_week(hist)

        mom = cr.get("bullish_momentum_days", 5)
        is_bullish_momentum = len(hist) <= mom or price > float(hist["Close"].iloc[-mom])

        sup, res = calculate_support_resistance(
            hist,
            window=tech.get("support_resistance_window", 5),
            tolerance=tech.get("resistance_consolidation_pct", 0.005),
        )

        nearest_res = res[0] if res else price * 1.03
        pct_to_res  = (nearest_res - price) / price if nearest_res > price else 0.0

        pc_ratio, expirations = get_put_call_ratio(ticker, config)

        # ── Fundamentals: SEC EDGAR ──────────────────────────────────────────
        fund        = get_sec_fundamentals(ticker)
        shares      = fund.get("shares_out")
        mcap        = int(price * shares) if shares else None

        # Hard gate: market cap (both paths)
        if mcap and mcap < cr["min_market_cap"]:
            return None

        total_assets = fund.get("total_assets")
        total_debt   = fund.get("total_debt")
        adr = round(total_assets / total_debt, 2) if total_assets and total_debt and total_debt > 0 else None

        is_clean = adr is not None and adr >= cr["min_adr_clean"]
        is_value = rvol_d >= cr["min_rvol_value_play"]

        # ── Technical gate (skipped for insider stocks) ──────────────────────
        if not has_insider:
            if rvol_d < cr["min_rvol_day"]:
                return None
            if not is_bullish_momentum:
                return None
            if not res:
                return None
            if pct_to_res <= 0 or pct_to_res > cr["max_pct_to_resistance"]:
                return None
            if pc_ratio > cr["max_put_call_ratio"]:
                return None
            if adr is not None and not is_clean and not is_value:
                return None

        # ── Conviction score ─────────────────────────────────────────────────
        max_pc = cr["max_put_call_ratio"]
        score  = min(rvol_d * 18, 35)
        score += max(0, (max_pc - pc_ratio) / max_pc) * 25
        if adr:
            score += min(adr * 1.5, 20)
        if res and pct_to_res > 0:
            score += (1 - min(pct_to_res, cr["max_pct_to_resistance"]) / cr["max_pct_to_resistance"]) * 15
        if has_insider:
            score += 15   # insider activity bonus

        # ── 3-phase exit ─────────────────────────────────────────────────────
        targets = list(res[:3]) if res else []
        while len(targets) < 3:
            targets.append(round((targets[-1] if targets else price) * 1.08, 2))

        exits = [
            {
                "phase":    i + 1,
                "target":   round(t, 2),
                "sell_pct": pct,
                "label":    lbl,
            }
            for i, (t, pct, lbl) in enumerate(zip(
                targets,
                [exit_cfg["phase1_sell_pct"], exit_cfg["phase2_sell_pct"], exit_cfg["phase3_sell_pct"]],
                [exit_cfg.get("phase1_label", "Sell at 1st resistance"),
                 exit_cfg.get("phase2_label", "Sell at 2nd resistance"),
                 exit_cfg.get("phase3_label", f"Trail with {exit_cfg.get('trailing_stop_pct', 0.05)*100:.0f}% stop")],
            ))
        ]

        return {
            "ticker":             ticker,
            "company":            fund["company"],
            "price":              round(price, 2),
            "market_cap":         mcap,
            "market_cap_b":       round(mcap / 1e9, 2) if mcap else None,
            "sector":             fund["sector"],
            "industry":           fund["industry"],
            "rvol_day":           rvol_d,
            "rvol_week":          rvol_w,
            "total_assets":       total_assets,
            "total_debt":         total_debt,
            "adr":                adr,
            "float_shares":       fund.get("float_shares"),
            "put_call_ratio":     pc_ratio,
            "expirations":        expirations,
            "support_levels":     [round(s, 2) for s in sup],
            "resistance_levels":  [round(r, 2) for r in res],
            "nearest_resistance": round(nearest_res, 2),
            "pct_to_resistance":  round(pct_to_res * 100, 2),
            "is_clean_balance":   is_clean,
            "is_value_play":      is_value and not is_clean,
            "insider_only":       has_insider and not (
                rvol_d >= cr["min_rvol_day"]
                and is_bullish_momentum
                and bool(res)
                and 0 < pct_to_res <= cr["max_pct_to_resistance"]
                and pc_ratio <= cr["max_put_call_ratio"]
            ),
            "conviction_score":   round(score, 1),
            "exit_phases":        exits,
            "insider":            insider_info,
            "last_updated":       datetime.now().isoformat(),
        }

    except Exception as e:
        logger.debug(f"screen_ticker({ticker}): {e}")
        return None

# ── Main screening run ────────────────────────────────────────────────────────

def _check_insiders_for_candidates(
    candidates: List[str], config: dict
) -> Dict[str, Optional[Dict]]:
    """
    Check insider buying for all candidates sequentially (respects SEC rate limit).
    Returns ticker → insider_info mapping.
    Insider stocks that are NOT in the technical pre-filter candidates are also
    added here so they get a chance through the OR gate.
    """
    ins_cfg  = config.get("insider", {})
    ins_days = ins_cfg.get("lookback_days", 2)
    result: Dict[str, Optional[Dict]] = {}
    logger.info(f"Checking insider activity for {len(candidates)} candidates...")
    for ticker in candidates:
        try:
            result[ticker] = check_insider_buying(ticker, days=ins_days)
        except Exception as e:
            logger.debug(f"Insider check error {ticker}: {e}")
            result[ticker] = None
    insiders_found = sum(1 for v in result.values() if v)
    logger.info(f"Insider activity found: {insiders_found} stocks")
    return result


def run_screen(config: dict) -> List[Dict]:
    sc          = config["screening"]
    ins_cfg     = config.get("insider", {})
    max_workers = config.get("server", {}).get("max_workers", 15)
    max_stocks  = sc.get("max_stocks", 20)

    tickers    = build_universe(config)
    candidates = bulk_pre_filter(tickers, config)

    if not candidates:
        logger.warning("Pre-filter: no candidates; screening first 100 of universe")
        candidates = tickers[:100]

    # ── Insider check runs BEFORE detailed screen (OR condition) ─────────────
    # insider_map: ticker → insider_info (or None)
    insider_map: Dict[str, Optional[Dict]] = {}
    if ins_cfg.get("check_enabled", True):
        insider_map = _check_insiders_for_candidates(candidates, config)

    logger.info(f"Detailed screen: {len(candidates)} candidates with {max_workers} workers...")
    results: List[Dict] = []

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = {
            ex.submit(screen_ticker, t, config, insider_map.get(t)): t
            for t in candidates
        }
        for fut in as_completed(futures):
            try:
                res = fut.result(timeout=60)
                if res:
                    results.append(res)
            except Exception as e:
                logger.debug(f"Future error: {e}")

    results.sort(key=lambda x: x["conviction_score"], reverse=True)
    logger.info(f"Screening complete: {len(results[:max_stocks])} picks")
    return results[:max_stocks]


if __name__ == "__main__":
    cfg   = load_config()
    picks = run_screen(cfg)
    for p in picks:
        ins   = "★INSIDER" if p.get("insider") else ""
        badge = "CLEAN"    if p["is_clean_balance"] else ("VALUE" if p["is_value_play"] else "")
        print(
            f"{p['ticker']:6} ${p['price']:8.2f}  "
            f"RVol(D):{p['rvol_day']:.2f}x  "
            f"P/C:{p['put_call_ratio']:.3f}  "
            f"ADR:{p['adr']}  "
            f"→Res:{p['pct_to_resistance']:.1f}%  "
            f"Score:{p['conviction_score']:.0f}  "
            f"{badge} {ins}"
        )
