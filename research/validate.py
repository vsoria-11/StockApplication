# [AI-GENERATED]
"""Tests the model on real prices: 20 large US companies, 1990-2022 (skfolio's public dataset).
Run:  pip install skfolio  then  python research/validate.py
Writes research/results.json, which the Track record page reads."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from skfolio.datasets import load_sp500_dataset, load_sp500_index

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core import scoring as s                                                     # noqa: E402

CASH = 0.025                                     # rough average T-bill rate over the period
prices, market = load_sp500_dataset(), load_sp500_index()["SP500"]
panel = s.month_end_panel(prices, market)
models = s.train_models(prices, market)


def group_stats(label, values):
    return {"group": label, "cases": int(len(values)), "average": float(values.mean()),
            "median": float(values.median()), "win_rate": float((values > 0).mean())}


# A. The old rule: BUY/SELL from the significance of CAPM alpha over 60 months
stock_m, market_m = prices.resample("ME").last().pct_change(), market.resample("ME").last().pct_change()
old = []
for t in stock_m:
    d = pd.DataFrame({"s": stock_m[t], "m": market_m}).dropna()
    for e in range(60, len(d) - 11, 12):
        w = d.iloc[e - 60:e] - CASH / 12
        f = sm.OLS(w["s"], sm.add_constant(w["m"])).fit()
        a, p, b = f.params["const"], f.pvalues["const"], f.params["m"]
        sig = "SELL" if (p < .1 and a < 0) or (b > 1.5 and w["s"].mean() <= 0) else \
              "BUY" if p < .1 and a > 0 and f.rsquared >= .3 else "HOLD"
        n = d.iloc[e:e + 12]
        old.append((sig, (1 + n["s"]).prod() - (1 + n["m"]).prod()))
old = pd.DataFrame(old, columns=["signal", "excess"])

# B. The two price pillars of the new score (company numbers have no free history to test)
combo = (25 * panel["rank_momentum"] + 10 * panel["rank_alpha"]) / 35
third = combo.groupby(level=0).rank(pct=True)
top, bottom = panel["future_vs_market"][third > 2 / 3], panel["future_vs_market"][third <= 1 / 3]
by_month = top.groupby(level=0).mean() - bottom.groupby(level=0).mean()
spread_t = by_month.mean() / by_month.std() * np.sqrt(len(by_month) / 12)          # 12-month windows overlap

# C. The "on its own" rating, using drop chances predicted only from earlier years
drop = (panel["worst_ahead"] <= s.BIG_DROP).astype(int)
p_drop = s.walk_forward(panel, s.RISK_FEATURES, drop)
rows = panel.loc[p_drop.index]
odds = s.chance_of_beating_cash(rows["beta"], rows["volatility"], CASH)
rating = pd.Series([s.standalone_rating(o, d) for o, d in zip(odds, p_drop)], index=rows.index)
standalone = []
for r in ("BUY", "HOLD", "SELL"):
    x = rows[rating == r]
    if len(x):
        standalone.append({"rating": r, "cases": len(x), "beat_cash": float((x["future"] > CASH).mean()),
                           "big_drop": float((x["worst_ahead"] <= s.BIG_DROP).mean()), "average": float(x["future"].mean()),
                           "worst_tenth": float(x["future"].quantile(.1))})

# D. The hardest test for the big-drop model: train on the 20 companies before 2013,
#    then predict 2014-2017 for hundreds of companies it has never seen (Plotly's public S&P 500 dataset)
url = "https://raw.githubusercontent.com/plotly/datasets/master/all_stocks_5yr.csv"
wide = pd.read_csv(url, parse_dates=["date"]).pivot(index="date", columns="Name", values="close")
wide = wide.dropna(axis=1, thresh=int(len(wide) * .98)).ffill()
average = (1 + wide.pct_change().mean(axis=1).fillna(0)).cumprod()                # stands in for the index
new = s.month_end_panel(wide, average)
new = new[~new.index.get_level_values(1).isin(prices.columns)]
past = s.month_end_panel(prices[prices.index < "2013"], market[market.index < "2013"])
model = s.new_model().fit(past[s.RISK_FEATURES], (past["worst_ahead"] <= s.BIG_DROP).astype(int))
guess = pd.Series(model.predict_proba(new[s.RISK_FEATURES])[:, 1], index=new.index)
happened = (new["worst_ahead"] <= s.BIG_DROP).astype(int)
fifth = pd.qcut(guess, 5, labels=False)
unseen = {"companies": int(new.index.get_level_values(1).nunique()), "auc": s.ranking_score(happened, guess),
          "safest_fifth": float(happened[fifth == 0].mean()), "riskiest_fifth": float(happened[fifth == 4].mean())}

results = {"unseen": unseen, "stocks": prices.shape[1], "start": str(prices.index[0].date()), "end": str(prices.index[-1].date()),
           "old_rule": [group_stats(k, old.excess[old.signal == k]) for k in ("BUY", "HOLD", "SELL")],
           "price_pillars": [group_stats("Top third", top), group_stats("Bottom third", bottom)],
           "spread_t": float(spread_t), "standalone": standalone,
           "beat_auc": models["beat_auc"], "drop_auc": models["drop_auc"], "ml_weight": models["ml_weight"],
           "calibration": models["calibration"], "drop_rate": models["drop_rate"], "first_test": models["first_test"]}
Path(__file__).with_name("results.json").write_text(json.dumps(results, indent=1))
print(json.dumps(results, indent=1))

