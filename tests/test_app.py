# [AI-GENERATED]
"""Checks on made-up data where the right answer is known. No internet needed. Run with:  pytest"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core import forecast, news, plan, scoring as s                                  # noqa: E402


def fake_market(days=3000, stocks=12, seed=0):
    """Stocks with known betas and increasing own risk."""
    rng = np.random.default_rng(seed)
    index = pd.bdate_range("2010-01-01", periods=days)
    m = rng.normal(0.0004, 0.01, days)
    r = {f"S{i}": (0.5 + 0.1 * i) * m + rng.normal(0, 0.004 + 0.002 * i, days) for i in range(stocks)}
    return pd.DataFrame(r, index=index).add(1).cumprod() * 100, pd.Series(m, index=index).add(1).cumprod() * 100


def test_regression_finds_the_true_beta():
    prices, market = fake_market()
    # S0 has the least random noise, so its true beta (0.5) should be easy to recover
    assert s.capm_regression(prices["S0"], market, 0.0)["beta"] == pytest.approx(0.5, abs=0.1)
    assert s.price_features(prices, market)["beta"]["S5"].iloc[-1] == pytest.approx(1.0, abs=0.2)


def test_features_never_look_ahead():
    """Changing the future must not change today's features."""
    prices, market = fake_market()
    changed = prices.copy()
    changed.iloc[2000:] *= 3
    a, b = s.price_features(prices, market), s.price_features(changed, market)
    for name in a:
        pd.testing.assert_frame_equal(a[name].iloc[:2000], b[name].iloc[:2000])


def test_walk_forward_never_trains_on_unknown_outcomes(monkeypatch):
    prices, market = fake_market()
    panel = s.month_end_panel(prices, market)
    target = (panel["worst_ahead"] <= s.BIG_DROP).astype(int)
    seen = []

    class Spy:
        def fit(self, X, y):
            seen.append(X.index.get_level_values(0).max())
            return self

        def predict_proba(self, X):
            year_start = pd.Timestamp(X.index.get_level_values(0).min().year, 1, 1)
            assert seen[-1] <= year_start - pd.DateOffset(months=12)
            return np.full((len(X), 2), 0.5)

    monkeypatch.setattr(s, "new_model", Spy)
    target.iloc[::5] = 1
    assert len(s.walk_forward(panel, s.RISK_FEATURES, target, min_rows=100)) > 0


def test_ml_has_to_earn_its_weight():
    assert s.ml_weight(0.50) == 0 and s.ml_weight(0.53) == 0
    assert s.ml_weight(0.60) == s.MAX_ML_WEIGHT == s.ml_weight(0.9)
    assert 0 < s.ml_weight(0.56) < s.MAX_ML_WEIGHT


def test_statement_adds_up():
    pillars = {"Valuation": 80, "Profitability": 60, "Momentum": 70, "Growth": 50, "CAPM alpha": 40}
    for score, points in ((None, 0), (90, 15)):
        r = s.relative_rating(pillars, score, points)
        assert sum(x["points"] for x in r["lines"]) == pytest.approx(r["score"])
        assert sum(x["weight"] for x in r["lines"]) == pytest.approx(100)
    assert s.relative_rating(pillars)["score"] == pytest.approx(64) and s.relative_rating(pillars)["rating"] == "BUY"


def test_missing_pillars():
    some = s.relative_rating({"Valuation": 20, "Profitability": 20, "Momentum": 20, "Growth": None, "CAPM alpha": None})
    assert some["score"] == pytest.approx(20) and some["rating"] == "SELL"
    assert s.relative_rating({"Momentum": 90, "CAPM alpha": 90})["rating"] == "NOT RATED"


def test_losing_money_scores_badly_on_value():
    company = s.clean_fundamentals({"forwardPE": -10})
    peers = [s.clean_fundamentals({"forwardPE": p}) for p in (10, 20, 30)]
    _, details = s.fundamental_pillars(company, peers)
    assert next(d for d in details if d["key"] == "earnings_yield")["score"] < 20


def test_standalone_rating():
    assert s.standalone_rating(0.58, 0.10) == "BUY"
    assert s.standalone_rating(0.58, 0.60) == "SELL"
    assert s.standalone_rating(0.40, 0.10) == "SELL"
    assert s.standalone_rating(0.50, 0.30) == "HOLD"
    assert set(s.SUMMARY) == {(a, b) for a in ("BUY", "HOLD", "SELL") for b in ("BUY", "HOLD", "SELL")}


def test_simulation_average_matches_the_chosen_return():
    prices, _ = fake_market()
    paths, method = forecast.simulate(prices["S5"], 0.10, 252, paths=20000)
    assert paths.shape == (253, 20000)
    assert paths[-1].mean() / paths[0, 0] == pytest.approx(1.10, abs=0.02)


def test_plan_rules():
    good = [{"ticker": "A", "relative": "BUY", "standalone": "BUY", "volatility": 0.2},
            {"ticker": "B", "relative": "BUY", "standalone": "HOLD", "volatility": 0.4},
            {"ticker": "C", "relative": "BUY", "standalone": "SELL", "volatility": 0.4}]
    p = plan.build_plan(10000, "More than 10 years", 0.5, True, False, good)
    assert p["cash"] + p["index"] + sum(p["picks"].values()) == pytest.approx(10000)
    assert "C" not in p["picks"] and max(p["picks"].values()) <= 500
    for fall in (0.05, 0.2, 0.4):                     # a 2008-size fall must stay within what they said they can accept
        p = plan.build_plan(10000, "More than 10 years", fall, True, False, good)
        assert p["severe_loss"] <= 10000 * fall + 1
    assert plan.build_plan(10000, "Less than 3 years", 0.5, True, False, good)["cash"] == 10000
    assert plan.build_plan(10000, "5 to 10 years", 0.5, False, False, good)["blocked"]
    assert plan.build_plan(10000, "5 to 10 years", 0.5, True, True, good)["blocked"]


def test_finbert_scoring_with_a_stand_in_model():
    class Part:
        ids, attention_mask, type_ids = [1, 2], [1, 1], [0, 0]

    class Tokenizer:
        def encode_batch(self, titles):
            return [Part()] * len(titles)

    class Session:
        def get_inputs(self):
            return [type("I", (), {"name": n}) for n in ("input_ids", "attention_mask")]

        def run(self, _, inputs):
            assert set(inputs) == {"input_ids", "attention_mask"}
            return [np.array([[5.0, 0.0, 0.0], [0.0, 5.0, 0.0]])]

    up, down = news.finbert_scores(["a", "b"], Tokenizer(), Session(), ["positive", "negative", "neutral"])
    assert up > 0.9 and down < -0.9
    assert news.tone(up) == "Positive" and news.tone(down) == "Negative" and news.tone(0) == "Neutral"
