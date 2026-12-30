# [AI-GENERATED]
"""Compare: several stocks side by side on the same two questions."""
import pandas as pd
import streamlit as st

from core import data, scoring, ui

st.title("Compare stocks")
st.markdown("Pick up to 8 stocks. The best place on the chart is the top left: a high score with a low chance of a big drop.")
options = sorted(t for group in data.UNIVERSE.values() for t in group)
chosen = st.multiselect("Stocks", options, default=["AAPL", "JPM", "KO", "JNJ", "XOM"], max_selections=8, accept_new_options=True,
                        placeholder="Type a ticker and press Enter")
tickers = tuple(dict.fromkeys(t.strip().upper() for t in chosen if t.strip()))
if not tickers:
    st.info("Add at least one stock.")
    st.stop()

results = []
try:
    with st.spinner("Scoring each stock against its competitors"):
        cash_rate, models, prices = data.get_cash_rate(), data.get_models(), data.get_prices(tickers)
        records = data.get_records(tickers)
        for t in tickers:
            try:
                results.append(data.analyze(t, prices, models, cash_rate, records.get(t)))
            except data.DataError as error:
                st.warning(str(error))
except data.DataError as error:
    st.error(str(error))
    st.stop()
if not results:
    st.stop()

scored = [r for r in results if r["relative"]["score"] is not None]
if scored:
    def label_side(r):
        """Put the label on the left when another dot sits close on the right, so names never overlap."""
        crowded = any(o is not r and 0 <= o["drop_chance"] - r["drop_chance"] < .08 and abs(o["relative"]["score"] - r["relative"]["score"]) < 6
                      for o in scored)
        return "middle left" if crowded else "middle right"

    fig = ui.new_figure()
    fig.add_scatter(x=[r["drop_chance"] * 100 for r in scored], y=[r["relative"]["score"] for r in scored], mode="markers+text",
                    text=[f" {r['ticker']} " for r in scored], textposition=[label_side(r) for r in scored], textfont=dict(color=ui.TEXT, size=14),
                    marker=dict(size=13, color=ui.STOCK, line=dict(width=2, color="#0f1622")), cliponaxis=False,
                    customdata=[r["name"] for r in scored], hovertemplate="%{customdata}<br>Score %{y:.0f}<br>Drop chance %{x:.0f}%<extra></extra>")
    for level, name in ((scoring.BUY_SCORE, "Buy"), (scoring.SELL_SCORE, "Sell")):
        fig.add_hline(y=level, line=dict(color=ui.MUTED, width=1, dash="dot"), annotation_text=name,
                      annotation_position="bottom right" if level == scoring.SELL_SCORE else "top right", annotation_font_color=ui.MUTED)
    top = max(60, max(r["drop_chance"] for r in scored) * 100 + 8)
    ui.chart(fig, height=430, showlegend=False, yaxis_range=[0, 100], xaxis_range=[0, min(100, top)], xaxis_ticksuffix="%",
             xaxis_title="Chance of a 20% drop within 12 months", yaxis_title="Score against the S&P 500")

rows = []
for r in sorted(results, key=lambda r: -(r["relative"]["score"] or 0)):
    parts = {line["name"]: line["score"] for line in r["relative"]["lines"]}
    rows.append({"Ticker": r["ticker"], "Company": r["name"], "Beat the S&P 500": r["relative"]["rating"].capitalize(),
                 "Worth the risk": r["standalone"].capitalize(), "Score": r["relative"]["score"], "Drop chance": r["drop_chance"] * 100,
                 **{name: parts.get(name) for name in scoring.WEIGHTS}})
table = pd.DataFrame(rows)
number = {name: st.column_config.NumberColumn(format="%.0f") for name in ["Score", *scoring.WEIGHTS]}
st.dataframe(table, hide_index=True, width="stretch", height="content", placeholder="n/a", column_config={
    **number, "Drop chance": st.column_config.NumberColumn(format="%.0f%%"), "Ticker": st.column_config.TextColumn(pinned=True)})
st.download_button("Download as CSV", table.to_csv(index=False), "stock_comparison.csv", "text/csv", icon=":material/download:")
ui.disclaimer()
