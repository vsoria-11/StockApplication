# [AI-GENERATED]
"""Analyze: everything about one stock, with the answer first and the evidence below."""
from html import escape

import numpy as np
import streamlit as st

from core import data, forecast, news, scoring, ui

# ---- Pick a stock. The ticker also goes in the web address, so a result can be shared as a link ----
if "ticker" not in st.session_state:
    st.session_state["ticker"] = st.query_params.get("ticker", "AAPL").upper()[:12]


def use_example():
    if st.session_state["example"]:
        st.session_state["ticker"] = st.session_state["example"]
        st.session_state["example"] = None


left, right = st.columns([1, 2], vertical_alignment="bottom")
left.text_input("Stock ticker", key="ticker", placeholder="AAPL")
right.pills("Examples", ["AAPL", "MSFT", "JPM", "KO", "NVDA", "XOM"], key="example",
            on_change=use_example, label_visibility="collapsed")
ticker = st.session_state["ticker"].strip().upper()
if not ticker:
    st.info("Type a ticker to see its ratings, for example AAPL.")
    st.stop()
st.query_params["ticker"] = ticker


@st.cache_data(ttl=3600, max_entries=20, show_spinner=False)
def run_simulation(history, yearly_return, days):
    return forecast.simulate(history, yearly_return, days)


try:
    with st.spinner("Loading prices and training the models. The first visit of the day takes longest."):
        cash_rate, models = data.get_cash_rate(), data.get_models()
        prices = data.get_prices((ticker,))
    with st.spinner("Comparing with competitors"):
        result = data.analyze(ticker, prices, models, cash_rate, data.get_records([ticker]).get(ticker))
except data.DataError as error:
    st.error(str(error))
    st.stop()

relative, record = result["relative"], result["record"]
ui.header(result)
summary = scoring.SUMMARY.get((relative["rating"], result["standalone"]),
                              "Only the risk side could be rated, because company numbers are missing.")
ui.verdict(result, summary, scoring.BUY_SCORE, scoring.SELL_SCORE, models["drop_rate"])
st.space("small")

why, outlook, risk, headlines = st.tabs(["Why this rating", "Outlook", "Risk", "News"])

# ---------------------------------------------------------------- Why this rating
with why:
    a, b = st.columns([1, 1], gap="large")
    with a:
        st.subheader("How the score adds up")
        if relative["score"] is None:
            st.info("This stock is missing too many company numbers for a fair score. Funds, new listings and some "
                    "foreign companies often are.")
        else:
            ui.statement(relative)
            if models["ml_weight"] == 0:
                st.caption(f"The machine-learning vote is not counted. On years it had never seen it scored "
                           f"{models['beat_auc']:.2f}, where 0.50 is a coin flip. It needs more than {scoring.ML_MIN_AUC:.2f}.")
            else:
                st.caption(f"The machine-learning vote scored {models['beat_auc']:.2f} on unseen years (0.50 is a coin flip), "
                           f"so it controls {models['ml_weight']:.0f}% of the score.")
    with b:
        st.subheader("Against its competitors")
        ui.competitor_table(result["details"])
        pe = record.get("forwardPE")
        st.caption((f"Forward P/E is {pe:.1f}. " if isinstance(pe, (int, float)) and pe > 0 else "")
                   + (f"Compared with companies in the same {result['peer_source']}: {', '.join(result['peers'])}."
                      if result["peers"] else "No competitors were available."))

# ---------------------------------------------------------------- Outlook
with outlook:
    st.subheader("Growth of $100")
    span = st.segmented_control("Period", ["1 year", "3 years", "5 years", "10 years"], default="5 years",
                                label_visibility="collapsed") or "5 years"
    both = prices[[ticker, data.MARKET]].dropna().iloc[-252 * int(span.split()[0]):]
    grown = both / both.iloc[0] * 100
    fig = ui.new_figure()
    for column, name, color in ((data.MARKET, "S&P 500", ui.INDEX), (ticker, ticker, ui.STOCK)):
        fig.add_scatter(x=grown.index, y=grown[column], name=name, line=dict(color=color, width=2),
                        hovertemplate="$%{y:,.0f}")
    ui.chart(fig, hovermode="x unified", yaxis_tickprefix="$")

    st.subheader("Where the price could go")
    months = st.select_slider("Months ahead", [3, 6, 12, 24], value=12)
    paths, method = run_simulation(result["history"], result["expected_return"], months * 21)
    low, q1, mid, q3, high = np.percentile(paths, [5, 25, 50, 75, 95], axis=1)
    step = np.arange(paths.shape[0]) / 21
    fig = ui.new_figure()
    for top, bottom, shade, name in ((high, low, .16, "9 in 10 outcomes"), (q3, q1, .32, "Half of outcomes")):
        fig.add_scatter(x=step, y=top, line_width=0, showlegend=False, hoverinfo="skip")
        fig.add_scatter(x=step, y=bottom, line_width=0, fill="tonexty", fillcolor=f"rgba(210,142,5,{shade})", name=name, hoverinfo="skip")
    fig.add_scatter(x=step, y=mid, line=dict(color=ui.STOCK, width=2), name="Middle outcome", hovertemplate="$%{y:,.0f}")
    ui.chart(fig, xaxis_title="Months from today", yaxis_tickprefix="$")
    start, end = result["price"], paths[-1]
    c1, c2, c3 = st.columns(3)
    c1.metric("Middle outcome", f"${np.median(end):,.0f}", f"{np.median(end) / start - 1:+.0%}", delta_color="off", delta_arrow="off", border=True)
    c2.metric("Bad case (worst 1 in 20)", f"${np.percentile(end, 5):,.0f}", f"{np.percentile(end, 5) / start - 1:+.0%}", delta_color="off", delta_arrow="off", border=True)
    c3.metric("Good case (best 1 in 20)", f"${np.percentile(end, 95):,.0f}", f"{np.percentile(end, 95) / start - 1:+.0%}", delta_color="off", delta_arrow="off", border=True)
    target, count = record.get("targetMeanPrice"), record.get("numberOfAnalystOpinions")
    st.caption(f"5,000 simulated paths using {method} and this stock's own past shocks. They assume an average return of "
               f"{result['expected_return']:.1%} a year, which is what CAPM asks for at this level of risk. This is a range, not a prediction."
               + (f" Analysts' average target is \\${target:,.0f} ({target / start - 1:+.0%}, {count} analysts). It is not used in the rating."
                  if target and count else ""))

# ---------------------------------------------------------------- Risk
with risk:
    f = result["features"]
    c = st.columns(4)
    c[0].metric("Chance of a 20% drop", f"{result['drop_chance']:.0%}", f"{models['drop_rate']:.0%} is typical", delta_color="off", delta_arrow="off", border=True)
    c[1].metric("Beta", f"{f['beta']:.2f}", "past year, market is 1.00", delta_color="off", delta_arrow="off", border=True)
    c[2].metric("Yearly volatility", f"{f['volatility']:.0%}", f"{f['recent_volatility']:.0%} in the last 3 months", delta_color="off", delta_arrow="off", border=True)
    c[3].metric("Below its 12-month high", f"{-f['drawdown']:.0%}", f"high was ${result['price'] / (1 + f['drawdown']):,.0f}", delta_color="off", delta_arrow="off", border=True)
    st.space("small")
    a, b = st.columns([3, 2], gap="large")
    capm = scoring.capm_regression(prices[ticker].iloc[-1290:], prices[data.MARKET].iloc[-1290:], cash_rate)
    if capm is None:
        a.info("The CAPM regression needs two years of prices.")
    else:
        with a:
            st.subheader("CAPM: how it moves with the market")
            x, y = capm["data"]["market"] * 100, capm["data"]["stock"] * 100
            line = np.array([x.min(), x.max()])
            fig = ui.new_figure()
            fig.add_scatter(x=x, y=y, mode="markers", name="One month", marker=dict(size=9, color=ui.INDEX, line=dict(width=1.5, color="#0f1622")),
                            text=[d.strftime("%b %Y") for d in x.index], hovertemplate="%{text}<br>S&P 500 %{x:.1f}%<br>Stock %{y:.1f}%<extra></extra>")
            fig.add_scatter(x=line, y=capm["alpha"] * 100 + capm["beta"] * line, mode="lines", name="Best-fit line", line=dict(color=ui.STOCK, width=2), hoverinfo="skip")
            ui.chart(fig, xaxis_title="S&P 500 return above cash", yaxis_title="Stock return above cash", xaxis_ticksuffix="%", yaxis_ticksuffix="%")
        with b:
            st.subheader("What the line says")
            sure = "This could easily be luck." if capm["alpha_p"] >= 0.10 else "This is unlikely to be only luck."
            st.markdown(f"""
**Beta {capm['beta']:.2f} over five years.** When the market moves 1%, this stock has moved about {capm['beta']:.2f}%. The likely range is {capm['beta_low']:.2f} to {capm['beta_high']:.2f}.

**Alpha {capm['alpha_year']:+.1%} a year.** This is the return left over after paying for market risk. The p-value is {capm['alpha_p']:.2f}. {sure}

**R² {capm['r2']:.2f}.** The market explains {capm['r2']:.0%} of the ups and downs. The rest is specific to the company.

Based on {capm['months']} monthly returns.""")

# ---------------------------------------------------------------- News (last, because loading FinBERT is slow)
with headlines:
    stories = data.get_headlines(ticker)
    if not stories:
        st.info("Yahoo Finance has no recent headlines for this stock.")
    else:
        with st.spinner("Reading the headlines with FinBERT"):
            scores, engine = news.score(tuple(s["title"] for s in stories))
        average = float(np.mean(scores))
        st.subheader(f"Recent headlines are mostly {news.tone(average).lower()}" if len(stories) >= news.MIN_HEADLINES
                     else "Too few headlines to judge the mood")
        if engine != "FinBERT":
            st.warning("FinBERT could not load, so a simpler word-list scorer was used. The app will try FinBERT again in 15 minutes.")
        color = {"Positive": ui.UP, "Negative": ui.DOWN, "Neutral": ui.MUTED}
        icon = {"Positive": "▲", "Negative": "▼", "Neutral": "■"}
        rows = ""
        for s, v in zip(stories, scores):
            t, title = news.tone(v), escape(s["title"])
            link = f'<a href="{escape(s["url"], quote=True)}" target="_blank" rel="noopener">{title}</a>' if s["url"].startswith("https://") else title
            rows += (f'<div class="news"><span style="color:{color[t]}">{icon[t]} {t}</span><div>{link}'
                     f'<div class="mut">{escape(s["publisher"])}&ensp;{escape(s["date"])}</div></div></div>')
        st.html(rows)
        st.caption(f"Tone scored by {engine}. News is here for context and never changes a rating, because there is no "
                   "free archive of old headlines to test it on.")

ui.disclaimer()
