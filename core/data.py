# [AI-GENERATED]
"""Everything that comes from Yahoo Finance, with caching so pages stay fast."""
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

import pandas as pd
import streamlit as st
import yfinance as yf

from core import scoring

MARKET, CASH = "SPY", "^IRX"        # an S&P 500 fund (so dividends are included), and the T-bill yield in % per year
MAX_PEERS = 8

# Large US companies from every sector. The models learn from these, and momentum is ranked against them.
UNIVERSE = {
    "Technology": ["AAPL", "MSFT", "NVDA", "ORCL", "CSCO", "INTC", "AMD", "ADBE", "TXN", "QCOM"],
    "Communication Services": ["GOOGL", "NFLX", "DIS", "T", "VZ", "CMCSA"],
    "Consumer Cyclical": ["AMZN", "HD", "MCD", "NKE", "LOW", "SBUX", "F", "BBY"],
    "Consumer Defensive": ["WMT", "PG", "KO", "PEP", "COST", "CL", "TGT"],
    "Financial Services": ["JPM", "BAC", "WFC", "GS", "C", "AXP", "BRK-B"],
    "Healthcare": ["JNJ", "UNH", "LLY", "PFE", "MRK", "ABT", "AMGN"],
    "Energy": ["XOM", "CVX", "COP", "SLB", "OXY"],
    "Industrials": ["CAT", "BA", "HON", "UPS", "GE", "LMT", "DE"],
    "Utilities": ["NEE", "DUK", "SO", "AEP"],
    "Real Estate": ["PLD", "AMT", "SPG", "O"],
    "Basic Materials": ["LIN", "SHW", "FCX", "NEM"],
}


class DataError(Exception):
    """A problem the person using the app can understand and act on."""


def _download(symbols, start):
    try:
        raw = yf.download(symbols, start=start, auto_adjust=True, progress=False)
    except Exception as error:
        raise DataError("Yahoo Finance did not respond. Wait a minute, then try again.") from error
    if raw is None or raw.empty:
        raise DataError("Yahoo Finance returned no prices. Check the ticker, or try again in a minute.")
    close = raw["Close"]
    close = close.to_frame(symbols[0]) if isinstance(close, pd.Series) else close
    close.index = pd.to_datetime(close.index).tz_localize(None).normalize()
    return close.sort_index()


@st.cache_data(ttl=3600, show_spinner=False)
def get_prices(tickers, years=10):
    """Daily prices, adjusted for splits and dividends, plus the S&P 500."""
    symbols = list(dict.fromkeys([*tickers, MARKET]))
    close = _download(symbols, str(date.today() - timedelta(days=int(365.25 * years))))
    if MARKET not in close or close[MARKET].dropna().empty:
        raise DataError("S&P 500 prices are missing from Yahoo Finance right now. Try again in a minute.")
    close = close[close[MARKET].notna()]          # keep only US trading days
    return close.ffill(limit=5)


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def get_cash_rate():
    """Today's T-bill yield as a decimal. Falls back to 4% if Yahoo has no figure."""
    try:
        value = float(_download([CASH], str(date.today() - timedelta(days=20)))[CASH].dropna().iloc[-1]) / 100
        return value if 0 <= value < 0.25 else 0.04
    except Exception:
        return 0.04


@st.cache_resource(ttl=24 * 3600, show_spinner=False)
def get_models():
    """Train on about 20 years of large US companies. Runs once a day and is shared by every visitor."""
    tickers = tuple(t for group in UNIVERSE.values() for t in group)
    prices = get_prices(tickers, years=20)
    stocks = prices[[t for t in tickers if t in prices and prices[t].notna().sum() > 3 * scoring.YEAR]]
    if stocks.shape[1] < 20:
        raise DataError("Too few companies downloaded to train the models.")
    models = scoring.train_models(stocks, prices[MARKET])
    features = scoring.price_features(stocks.iloc[-600:], prices[MARKET].iloc[-600:])
    models["latest"] = {name: table.iloc[-1].dropna() for name, table in features.items()}
    models["stocks"], models["start"] = stocks.shape[1], str(stocks.index[0].date())
    return models


# --- Company records are slow to fetch one by one, so keep them for 12 hours and fetch several at once ---
@st.cache_resource(show_spinner=False)
def _record_store():
    return {}


def _fetch_record(ticker):
    for attempt in range(2):
        try:
            info = yf.Ticker(ticker).info
            if info and (info.get("shortName") or info.get("longName")):
                return ticker, info
        except Exception:
            time.sleep(0.5 * (attempt + 1))
    return ticker, None


def get_records(tickers):
    """{ticker: company record}. Tickers Yahoo cannot supply are left out."""
    store, now = _record_store(), time.time()
    missing = [t for t in dict.fromkeys(tickers) if t not in store or now - store[t][0] > 12 * 3600]
    if missing:
        with ThreadPoolExecutor(max_workers=6) as pool:
            for ticker, info in pool.map(_fetch_record, missing):
                if info:
                    store[ticker] = (now, info)
    return {t: store[t][1] for t in tickers if t in store}


@st.cache_data(ttl=24 * 3600, show_spinner=False)
def get_competitors(ticker, industry_key, sector):
    """The largest companies in the same industry, or in the same sector if that list is too short."""
    peers = []
    if industry_key:
        try:
            peers = [t for t in yf.Industry(industry_key).top_companies.index if t != ticker][:MAX_PEERS]
        except Exception:
            peers = []
    if len(peers) >= scoring.MIN_PEERS:
        return peers, "industry"
    return [t for t in UNIVERSE.get(sector, []) if t != ticker][:MAX_PEERS], "sector"


@st.cache_data(ttl=900, show_spinner=False)
def get_headlines(ticker):
    """Recent headlines. Yahoo has used two layouts, so both are handled."""
    try:
        items = yf.Ticker(ticker).news or []
    except Exception:
        return []
    found = []
    for item in items:
        body = item.get("content") or item
        if not body.get("title"):
            continue
        provider = body.get("provider")
        link = body.get("canonicalUrl") or body.get("clickThroughUrl")
        found.append({"title": body["title"],
                      "publisher": provider.get("displayName", "") if isinstance(provider, dict) else body.get("publisher", ""),
                      "date": str(body.get("pubDate", ""))[:10],
                      "url": link.get("url", "") if isinstance(link, dict) else body.get("link", "")})
    return found


def analyze(ticker, prices, models, cash_rate, record=None):
    """Run the whole model for one stock. Used by the Analyze, Compare and Plan pages."""
    if ticker not in prices or prices[ticker].dropna().empty:
        raise DataError(f"No prices found for {ticker}. Check the symbol on Yahoo Finance.")
    history = prices[ticker].dropna()
    if len(history) < scoring.YEAR + 30:
        raise DataError(f"{ticker} has less than about 13 months of price history, which is too short to rate.")

    # Price features for this stock, then its rank against the comparison group
    recent = history.iloc[-600:].to_frame(ticker)
    table = scoring.price_features(recent, prices[MARKET].reindex(recent.index))
    now = {name: float(values[ticker].iloc[-1]) for name, values in table.items()}
    latest = models["latest"]

    def rank(name):
        return scoring.percentile_score(now[name], latest[name].drop(ticker, errors="ignore").tolist())

    # Company numbers, scored against competitors
    record = record or {}
    peers, peer_source = get_competitors(ticker, record.get("industryKey"), record.get("sector")) if record else ([], "sector")
    peer_records = get_records(peers)
    pillars, details = scoring.fundamental_pillars(
        scoring.clean_fundamentals(record), [scoring.clean_fundamentals(r) for r in peer_records.values()])
    pillars["Momentum"], pillars["CAPM alpha"] = rank("momentum"), rank("alpha")

    # The machine-learning vote, expressed the same way: how does its probability rank in the group?
    ranks = {"rank_" + name: rank(name) for name in scoring.RANK_FEATURES}
    ml_score = None
    if all(v is not None for v in ranks.values()):
        columns = list(ranks)
        group = pd.DataFrame({"rank_" + n: latest[n].rank(pct=True) for n in scoring.RANK_FEATURES}).dropna()
        mine = models["beat_model"].predict_proba(pd.DataFrame([ranks])[columns] / 100)[0, 1]
        ml_score = scoring.percentile_score(mine, models["beat_model"].predict_proba(group[columns])[:, 1].tolist())

    typical = {name: float(latest[name].median()) for name in ("volatility", "recent_volatility", "beta", "drawdown")}
    risk = pd.DataFrame([scoring.relative_risk(now, typical)])[scoring.RISK_FEATURES]
    drop_chance = float(models["drop_model"].predict_proba(risk)[0, 1])
    beat_cash = float(scoring.chance_of_beating_cash(now["beta"], now["volatility"], cash_rate))
    return {
        "ticker": ticker, "record": record, "history": history, "features": now,
        "relative": scoring.relative_rating(pillars, ml_score, models["ml_weight"]),
        "standalone": scoring.standalone_rating(beat_cash, drop_chance),
        "beat_cash": beat_cash, "drop_chance": drop_chance, "details": details,
        "peers": list(peer_records), "peer_source": peer_source,
        "expected_return": scoring.expected_return(now["beta"], cash_rate),
        "price": float(history.iloc[-1]), "change": float(history.iloc[-1] / history.iloc[-2] - 1),
        "name": record.get("longName") or record.get("shortName") or ticker,
    }
