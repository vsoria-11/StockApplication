# [AI-GENERATED]
"""Track record: how the model did on real prices, including where it did not work."""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from core import data, ui

study = json.loads((Path(__file__).resolve().parents[1] / "research" / "results.json").read_text())
alone = {row["rating"]: row for row in study["standalone"]}
old = {row["group"]: row for row in study["old_rule"]}
pillars = {row["group"]: row for row in study["price_pillars"]}
total_old = sum(row["cases"] for row in old.values())

st.title("Does it work?")
st.markdown(f"Tested on {study['stocks']} large US companies from {study['start'][:4]} to {study['end'][:4]}. "
            "Every prediction used only information available at the time.")

st.subheader("It is good at spotting risk")
st.markdown("How often a stock fell 20% or more within 12 months of each “Is the reward worth the risk?” rating.")
fig = ui.new_figure()
names = ["BUY", "HOLD", "SELL"]
fig.add_bar(y=[n.capitalize() for n in names], x=[alone[n]["big_drop"] * 100 for n in names], orientation="h", width=.55,
            marker=dict(color=ui.INDEX, cornerradius=4), text=[f"{alone[n]['big_drop']:.0%}" for n in names], textposition="outside",
            textfont=dict(color=ui.TEXT, size=15), cliponaxis=False, customdata=[alone[n]["cases"] for n in names],
            hovertemplate="%{x:.0f}% of %{customdata:,} cases<extra></extra>")
ui.chart(fig, height=210, showlegend=False, xaxis_visible=False, xaxis_range=[0, 60], yaxis=dict(showgrid=False, ticksuffix="  ", autorange="reversed", tickfont=dict(color=ui.TEXT, size=15)))
table = pd.DataFrame([{"Rating": n.capitalize(), "Monthly cases": alone[n]["cases"], "Beat cash": alone[n]["beat_cash"] * 100,
                       "Fell 20% or more": alone[n]["big_drop"] * 100, "Average return": alone[n]["average"] * 100,
                       "Worst 1 in 10": alone[n]["worst_tenth"] * 100} for n in names])
percent = {c: st.column_config.NumberColumn(format="%.0f%%") for c in ["Beat cash", "Fell 20% or more", "Average return", "Worst 1 in 10"]}
st.dataframe(table, hide_index=True, width="stretch", column_config=percent)
unseen = study["unseen"]
st.markdown(f"**On companies it had never seen:** trained only on data before 2013, the big-drop model then ranked {unseen['companies']} other companies. "
            f"The fifth it called safest had a 20% drop {unseen['safest_fifth']:.0%} of the time, and the fifth it called riskiest {unseen['riskiest_fifth']:.0%}.")
st.markdown("**It cannot see a crash coming.** It tells you which stocks are riskier than others, not when the whole market will fall. Among the "
            "stocks it called safest in 2008, 76% of the monthly cases had a 20% drop.")
st.markdown(f"**The other catch:** stocks rated Sell also had the highest average return ({alone['SELL']['average']:.0%}). A few big winners were "
            "very risky before they took off. This rating helps you avoid deep falls. It does not find the biggest winners.")

st.subheader("Beating the S&P 500 is much harder")
st.markdown(f"""
- **Momentum and alpha lean the right way, weakly.** The top third beat the index {pillars['Top third']['win_rate']:.0%} of the time and the bottom third {pillars['Bottom third']['win_rate']:.0%}. That gap is small enough to be luck.
- **Machine learning did no better than a coin flip.** It scored {study['beat_auc']:.2f}, where 0.50 is chance, so it got no say in the rating.
- **Valuation, profitability and growth are untested here.** Free data does not include what those numbers were in past years. They are used because decades of published research support them, not because this app proved them.
""")

st.subheader("Why the first version was replaced")
st.markdown(f"The original rule depended on whether past CAPM alpha was statistically significant. On the same data it said Hold "
            f"{old['HOLD']['cases'] / total_old:.0%} of the time, and its Sells beat the index more often than its Buys "
            f"({old['SELL']['win_rate']:.0%} against {old['BUY']['win_rate']:.0%}). With only {old['SELL']['cases']} Sells and {old['BUY']['cases']} Buys "
            "in 27 years, it rarely gave an answer at all.")

st.subheader("Today's models")
try:
    with st.spinner("Checking the models trained on current data"):
        m = data.get_models()
    a, b, c = st.columns(3)
    a.metric("Ranking stocks by drop risk", f"{m['drop_auc']:.2f}", "0.50 is a coin flip", delta_color="off", delta_arrow="off", border=True)
    b.metric("Picking index beaters", f"{m['beat_auc']:.2f}", "0.50 is a coin flip", delta_color="off", delta_arrow="off", border=True)
    c.metric("Machine-learning vote", f"{m['ml_weight']:.0f}% of the score", "15% at most", delta_color="off", delta_arrow="off", border=True)
    if m["calibration"]:
        st.markdown("**When it gives a drop chance, is it right?** Points on the dotted line would be perfect. Points above it mean it was too relaxed, usually because of a market crash.")
        fig = ui.new_figure()
        top = max(max(p["predicted"], p["actual"]) for p in m["calibration"]) * 100 + 8
        fig.add_scatter(x=[0, top], y=[0, top], mode="lines", line=dict(color=ui.MUTED, width=1, dash="dot"), hoverinfo="skip")
        fig.add_scatter(x=[p["predicted"] * 100 for p in m["calibration"]], y=[p["actual"] * 100 for p in m["calibration"]], mode="lines+markers",
                        line=dict(color=ui.INDEX, width=2), marker=dict(size=10, line=dict(width=2, color="#0f1622")),
                        hovertemplate="Predicted %{x:.0f}%<br>Happened %{y:.0f}%<extra></extra>")
        ui.chart(fig, height=320, showlegend=False, xaxis_title="Predicted chance of a 20% drop", yaxis_title="How often it happened",
                 xaxis_ticksuffix="%", yaxis_ticksuffix="%", xaxis_range=[0, top], yaxis_range=[0, top])
    st.caption(f"Trained on {m['stocks']} companies since {m['start'][:4]} and retrained daily. Tested on years the model had not seen.")
except data.DataError as error:
    st.warning(str(error))

with st.expander("Limits of this test"):
    st.markdown("""
- **Survivors only.** The companies tested are ones that lasted. Failed companies are missing, which flatters every result.
- **Few independent years.** Monthly cases overlap, so thousands of rows hold far less information than the count suggests.
- **No costs.** Trading fees and taxes are left out.
- **The thresholds are judgment calls,** set after looking at some of this same data.
- **The long-run study's S&P 500 figure leaves out dividends** while the stocks include them, which makes beating the index look easier than it is. The live app uses an S&P 500 fund with dividends included.
""")
ui.disclaimer()
