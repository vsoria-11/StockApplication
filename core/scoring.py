# [AI-GENERATED]
"""The model: turns prices and company numbers into two ratings.

Rating 1, "Versus the S&P 500": is this stock likely to beat an index fund over 12 months?
    A 0-100 score built from five pillars, plus a machine-learning vote that only counts
    if it has proved itself on data it had never seen.
Rating 2, "On its own": is the likely reward worth the risk of a big fall?
    Uses the chance of beating cash and a machine-learning estimate of a 20%+ drop.

There is no Streamlit in this file, so the tests and the research script can use the same code."""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------------------
# Settings. These are judgment calls, kept in one place so they are easy to change.
# ---------------------------------------------------------------------------------------
WEIGHTS = {"Valuation": 25, "Profitability": 25, "Momentum": 25, "Growth": 15, "CAPM alpha": 10}
MAX_ML_WEIGHT = 15            # most points the machine-learning vote can ever control
ML_MIN_AUC = 0.53             # below this it is no better than a coin flip, so it gets zero weight
ML_FULL_AUC = 0.60            # at or above this it gets its full weight
BUY_SCORE, SELL_SCORE = 60, 40
MIN_COVERAGE = 60             # need pillars worth at least 60 of the 100 points to give a rating

MARKET_PREMIUM = 0.05         # long-run yearly return of stocks above cash (assumption)
BIG_DROP = -0.20              # what we call a "big drop"
YEAR = 252                    # trading days in a year
MIN_PEERS = 3

RANK_FEATURES = ["momentum", "alpha", "trend", "volatility", "beta"]     # for beating the market
# For the big-drop model. "rel" = compared with the typical stock that month. Raw levels made the model try to
# time market crashes, which it cannot do. Relative levels ask a fairer question: which stocks are riskier?
RISK_FEATURES = ["rel_volatility", "rel_recent_volatility", "rel_beta", "rel_drawdown"]


# ---------------------------------------------------------------------------------------
# 1. Features that come from prices
# ---------------------------------------------------------------------------------------
def price_features(prices, market):
    """Daily features for every stock. Returns {feature name: table of dates x tickers}."""
    r = prices.pct_change(fill_method=None)
    m = market.pct_change(fill_method=None)
    market_var = m.rolling(YEAR).var()
    volatility = r.rolling(YEAR).std()
    beta = r.rolling(YEAR).cov(m).div(market_var, axis=0)
    # CAPM alpha over the last year: average return minus beta x the market's average return
    alpha = r.rolling(YEAR).mean() - beta.mul(m.rolling(YEAR).mean(), axis=0)
    # Divide by the company-specific risk, so a lucky volatile stock does not look brilliant
    own_risk = np.sqrt((volatility ** 2 - (beta ** 2).mul(market_var, axis=0)).clip(lower=1e-10))
    return {
        # Last 12 months but skipping the latest one, which tends to reverse
        "momentum": prices.shift(21) / prices.shift(YEAR) - 1,
        "alpha": alpha / own_risk,
        "trend": prices / prices.rolling(200).mean() - 1,
        "volatility": volatility * np.sqrt(YEAR),
        "recent_volatility": r.rolling(63).std() * np.sqrt(YEAR),
        "beta": beta,
        "drawdown": prices / prices.rolling(YEAR).max() - 1,
    }


def relative_risk(values, typical):
    """Compare a stock's risk numbers with the typical stock. Works on one stock or a whole table."""
    return {"rel_volatility": np.log(values["volatility"] / typical["volatility"]),
            "rel_recent_volatility": np.log(values["recent_volatility"] / typical["recent_volatility"]),
            "rel_beta": values["beta"] - typical["beta"],
            "rel_drawdown": values["drawdown"] - typical["drawdown"]}


def month_end_panel(prices, market, months=12):
    """One row per stock per month: today's features, and what happened over the next year."""
    features = price_features(prices, market)
    monthly = {name: table.resample("ME").last() for name, table in features.items()}
    month_prices = prices.resample("ME").last()
    month_market = market.resample("ME").last()

    future = month_prices.shift(-months) / month_prices - 1
    future_market = month_market.shift(-months) / month_market - 1
    days = 21 * months
    lowest_ahead = prices[::-1].rolling(days, min_periods=days).min()[::-1].shift(-1)

    panel = pd.concat({name: table.stack() for name, table in monthly.items()}, axis=1)
    for name in RANK_FEATURES:                    # rank against the other stocks that same month
        panel["rank_" + name] = monthly[name].rank(axis=1, pct=True).stack()
    typical = {name: panel[name].groupby(level=0).transform("median") for name in ("volatility", "recent_volatility", "beta", "drawdown")}
    for name, column in relative_risk(panel, typical).items():
        panel[name] = column
    panel["future"] = future.stack()
    panel["future_vs_market"] = future.sub(future_market, axis=0).stack()
    panel["worst_ahead"] = (lowest_ahead / prices - 1).resample("ME").last().stack()
    return panel.dropna()


# ---------------------------------------------------------------------------------------
# 2. Machine learning, always judged on years it had not seen
# ---------------------------------------------------------------------------------------
def new_model():
    """Logistic regression: simple, hard to overfit, and its weights can be explained."""
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.1))


def walk_forward(panel, columns, target, months=12, min_rows=300):
    """Predict each year using only information available before that year started."""
    dates = panel.index.get_level_values(0)
    predictions = []
    for year in sorted(set(dates.year)):
        # Stop training 12 months early: later rows contain outcomes we would not know yet
        cutoff = pd.Timestamp(year, 1, 1) - pd.DateOffset(months=months)
        train, test = dates <= cutoff, dates.year == year
        if train.sum() < min_rows or target[train].nunique() < 2 or not test.any():
            continue
        model = new_model().fit(panel.loc[train, columns], target[train])
        predictions.append(pd.Series(model.predict_proba(panel.loc[test, columns])[:, 1], index=panel.index[test]))
    return pd.concat(predictions) if predictions else pd.Series(dtype=float)


def ranking_score(target, predictions):
    """AUC inside each month, averaged. 0.50 = coin flip, 1.00 = perfect.
    It asks: among the stocks available that month, did the ones ranked higher turn out to be the real 'yes' cases?"""
    total, count = 0.0, 0
    for _, month in predictions.groupby(level=0):
        actual = target[month.index]
        if 0 < actual.sum() < len(actual):
            total += roc_auc_score(actual, month) * len(actual)
            count += len(actual)
    return float(total / count) if count else 0.5


def ml_weight(score):
    """The vote earns its weight: none at 0.53 or below, the full amount at 0.60."""
    share = (score - ML_MIN_AUC) / (ML_FULL_AUC - ML_MIN_AUC)
    return round(MAX_ML_WEIGHT * float(np.clip(share, 0, 1)), 1)


def train_models(prices, market):
    """Train both models and measure each one on unseen years."""
    panel = month_end_panel(prices, market)
    beat = (panel["future_vs_market"] > 0).astype(int)
    drop = (panel["worst_ahead"] <= BIG_DROP).astype(int)
    rank_columns = ["rank_" + name for name in RANK_FEATURES]

    beat_test = walk_forward(panel, rank_columns, beat)
    drop_test = walk_forward(panel, RISK_FEATURES, drop)
    beat_auc, drop_auc = ranking_score(beat, beat_test), ranking_score(drop, drop_test)

    # Calibration: when the model said "30% chance of a big drop", how often did one happen?
    calibration = []
    if len(drop_test) >= 50:
        group = pd.qcut(drop_test, 5, labels=False, duplicates="drop")
        for g in sorted(group.unique()):
            rows = group == g
            calibration.append({"predicted": float(drop_test[rows].mean()),
                                "actual": float(drop[drop_test.index][rows].mean()), "cases": int(rows.sum())})
    return {
        "beat_model": new_model().fit(panel[rank_columns], beat),
        "drop_model": new_model().fit(panel[RISK_FEATURES], drop),
        "beat_auc": beat_auc, "drop_auc": drop_auc, "ml_weight": ml_weight(beat_auc),
        "drop_rate": float(drop.mean()), "calibration": calibration, "rows": len(panel),
        "first_test": str(drop_test.index.get_level_values(0).min().date()) if len(drop_test) else None,
        "last_test": str(drop_test.index.get_level_values(0).max().date()) if len(drop_test) else None,
    }


# ---------------------------------------------------------------------------------------
# 3. Pillar scores: 50 = average, 100 = best in the group
# ---------------------------------------------------------------------------------------
def percentile_score(value, others):
    """Share of the group this value beats, on a 0-100 scale. None if there is too little data."""
    others = [x for x in others if x is not None and np.isfinite(x)]
    if value is None or not np.isfinite(value) or len(others) < MIN_PEERS:
        return None
    below = sum(x < value for x in others) + 0.5 * sum(x == value for x in others)
    return 100 * (below + 0.5) / (len(others) + 1)       # the 0.5 and 1 stop tiny groups giving exactly 0 or 100


# Higher is always better in these measures. Valuation uses yields (earnings / price) instead of P/E
# because a yield still makes sense when a company loses money, and a P/E does not.
MEASURES = {
    "Valuation": [("earnings_yield", "Forward earnings yield"), ("ebitda_yield", "EBITDA / enterprise value"),
                  ("cash_yield", "Free cash flow yield")],
    "Profitability": [("return_on_equity", "Return on equity"), ("operating_margin", "Operating margin"),
                      ("low_debt", "Low debt to equity")],
    "Growth": [("revenue_growth", "Revenue growth"), ("earnings_growth", "Earnings growth")],
}


def clean_fundamentals(info):
    """Pick the numbers we use out of Yahoo's company record. Missing values become None."""
    def number(key):
        value = info.get(key)
        return float(value) if isinstance(value, (int, float)) and np.isfinite(value) else None

    def ratio(top, bottom):
        return top / bottom if top is not None and bottom else None

    debt = number("debtToEquity")
    return {
        "earnings_yield": ratio(1.0, number("forwardPE")),
        "ebitda_yield": ratio(1.0, number("enterpriseToEbitda")),
        "cash_yield": ratio(number("freeCashflow"), number("marketCap")),
        "return_on_equity": number("returnOnEquity"),
        "operating_margin": number("operatingMargins"),
        "low_debt": -debt if debt is not None else None,
        "revenue_growth": number("revenueGrowth"),
        "earnings_growth": number("earningsGrowth"),
    }


def fundamental_pillars(company, peers):
    """Score the company against its competitors. A pillar needs at least half of its measures."""
    pillars, details = {}, []
    for pillar, measures in MEASURES.items():
        scores = []
        for key, label in measures:
            peer_values = [p.get(key) for p in peers]
            score = percentile_score(company.get(key), peer_values)
            known = [x for x in peer_values if x is not None]
            details.append({"pillar": pillar, "key": key, "label": label, "value": company.get(key),
                            "peer_median": float(np.median(known)) if known else None, "score": score})
            if score is not None:
                scores.append(score)
        pillars[pillar] = float(np.mean(scores)) if len(scores) >= len(measures) / 2 else None
    return pillars, details


def relative_rating(pillars, ml_score=None, ml_points=0.0):
    """Rating 1. Weighted average of the pillars, laid out like a statement that adds up to the total."""
    weights = {name: WEIGHTS[name] for name in WEIGHTS if pillars.get(name) is not None}
    coverage = sum(weights.values())
    use_ml = ml_score is not None and ml_points > 0
    if coverage < MIN_COVERAGE:
        return {"score": None, "rating": "NOT RATED", "lines": [], "coverage": coverage}

    room = 100 - (ml_points if use_ml else 0)             # the pillars share whatever the vote does not use
    lines = []
    for name in WEIGHTS:
        if name in weights:
            weight = room * weights[name] / coverage      # missing pillars hand their weight to the others
            lines.append({"name": name, "weight": weight, "score": pillars[name],
                          "points": weight * pillars[name] / 100})
        else:
            lines.append({"name": name, "weight": 0.0, "score": None, "points": 0.0})
    lines.append({"name": "Machine-learning vote", "weight": ml_points if use_ml else 0.0,
                  "score": ml_score, "points": ml_points * ml_score / 100 if use_ml else 0.0})
    score = sum(line["points"] for line in lines)
    shown = round(score)                                  # rate the number people see, so 60 always means Buy
    rating = "BUY" if shown >= BUY_SCORE else "SELL" if shown <= SELL_SCORE else "HOLD"
    return {"score": score, "rating": rating, "lines": lines, "coverage": coverage}


# ---------------------------------------------------------------------------------------
# 4. Reward and risk of owning the stock at all
# ---------------------------------------------------------------------------------------
def expected_return(beta, cash_rate):
    """CAPM: cash rate + beta x market premium. Betas drift toward 1, so we pull ours in (Blume, 1971)."""
    return cash_rate + (0.67 * beta + 0.33) * MARKET_PREMIUM


def chance_of_beating_cash(beta, volatility, cash_rate):
    """Chance the 12-month return is above the T-bill rate, if returns follow a bell curve in logs."""
    drift = np.log(1 + expected_return(beta, cash_rate)) - volatility ** 2 / 2
    return norm.cdf((drift - np.log(1 + cash_rate)) / volatility)


GOOD_ODDS, POOR_ODDS = 0.52, 0.46
LOW_DROP, HIGH_DROP = 0.25, 0.45


def standalone_rating(beat_cash, drop_chance):
    """Rating 2. BUY needs decent odds AND a modest chance of a big fall. Either one being bad means SELL."""
    if drop_chance >= HIGH_DROP or beat_cash < POOR_ODDS:
        return "SELL"
    if beat_cash >= GOOD_ODDS and drop_chance <= LOW_DROP:
        return "BUY"
    return "HOLD"


SUMMARY = {
    ("BUY", "BUY"): "Scores well against its competitors and the market, with a reasonable level of risk.",
    ("BUY", "HOLD"): "Scores well enough to beat an index fund, but expect a bumpier ride.",
    ("BUY", "SELL"): "Scores well, but the chance of a big fall is high. A small position at most.",
    ("HOLD", "BUY"): "Reasonable to own, but there is no clear edge over an index fund.",
    ("HOLD", "HOLD"): "Nothing stands out. An index fund does a similar job with less risk.",
    ("HOLD", "SELL"): "No clear edge, and a high chance of a big fall.",
    ("SELL", "BUY"): "Steady enough, but an index fund looks like the better choice.",
    ("SELL", "HOLD"): "Scores below its competitors and the market. An index fund looks better.",
    ("SELL", "SELL"): "Weak scores and a high chance of a big fall.",
}


# ---------------------------------------------------------------------------------------
# 5. Classic CAPM regression, for the Risk tab
# ---------------------------------------------------------------------------------------
def capm_regression(stock, market, cash_rate):
    """Monthly excess returns: stock = alpha + beta x market + error. Needs two years of data."""
    data = pd.DataFrame({"stock": stock, "market": market}).dropna().resample("ME").last()
    data = data.pct_change().dropna() - cash_rate / 12
    if len(data) < 24:
        return None
    # HAC (Newey-West) standard errors stay honest when volatility changes over time
    fit = sm.OLS(data["stock"], sm.add_constant(data["market"])).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
    interval = fit.conf_int()
    return {"data": data, "alpha": float(fit.params["const"]), "beta": float(fit.params["market"]),
            "alpha_year": float(fit.params["const"] * 12), "alpha_p": float(fit.pvalues["const"]),
            "beta_low": float(interval.loc["market", 0]), "beta_high": float(interval.loc["market", 1]),
            "r2": float(fit.rsquared), "months": int(fit.nobs)}
