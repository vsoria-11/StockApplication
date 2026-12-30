# [AI-GENERATED]
"""Plan: an example of how someone's situation changes what they might do with the ratings."""
import streamlit as st

from core import data, plan, ui

st.title("Plan around your situation")
st.markdown("A good stock can still be wrong for you if you need the money soon or can't sit through a fall. "
            "Answer six questions to see an example split. Nothing you enter is saved.")

with st.form("plan"):
    a, b = st.columns(2, gap="large")
    amount = a.number_input("How much are you thinking of investing?", min_value=100, max_value=10_000_000, value=5000, step=500, format="%d")
    horizon = a.selectbox("When will you need this money?", list(plan.HORIZONS), index=2)
    fall = a.select_slider("What is the biggest temporary fall you could sit through without selling?", [5, 10, 20, 30, 40, 50],
                           value=20, format_func=lambda v: f"{v}%")
    fund = b.radio("Do you have three months of expenses saved?", ["Yes", "No"], horizontal=True)
    debt = b.radio("Do you carry high-interest debt, such as a card balance?", ["No", "Yes"], horizontal=True)
    options = sorted(t for group in data.UNIVERSE.values() for t in group)
    chosen = b.multiselect("Which stocks are you considering?", options, default=["AAPL", "JPM", "KO"], max_selections=6,
                           accept_new_options=True, placeholder="Type a ticker and press Enter")
    ready = st.form_submit_button("Build example plan", type="primary")

if ready:
    tickers = tuple(dict.fromkeys(t.strip().upper() for t in chosen if t.strip()))
    stocks = []
    needs_ratings = tickers and debt == "No" and fund == "Yes" and plan.HORIZONS[horizon] > 0
    if needs_ratings:
        try:
            with st.spinner("Rating your stocks"):
                cash_rate, models, prices = data.get_cash_rate(), data.get_models(), data.get_prices(tickers)
                records = data.get_records(tickers)
                for t in tickers:
                    try:
                        r = data.analyze(t, prices, models, cash_rate, records.get(t))
                        stocks.append({"ticker": t, "relative": r["relative"]["rating"], "standalone": r["standalone"],
                                       "volatility": r["features"]["volatility"]})
                    except data.DataError as error:
                        st.warning(str(error))
        except data.DataError as error:
            st.error(str(error))
            st.stop()
    result = plan.build_plan(amount, horizon, fall / 100, fund == "Yes", debt == "Yes", stocks)

    if result["blocked"]:
        st.subheader("Not yet")
        st.info(result["blocked"])
    else:
        st.subheader(f"Example split of ${amount:,.0f}")
        parts = [("Cash or T-bills", result["cash"], "#7f8da6"), ("S&P 500 index fund", result["index"], ui.INDEX)]
        parts += [(t, v, ui.STOCK) for t, v in result["picks"].items() if v > 0]
        fig = ui.new_figure()
        for name, value, color in parts:
            if value > 0:
                fig.add_bar(y=[""], x=[value], orientation="h", name=name, marker=dict(color=color, line=dict(color="#0f1622", width=2)),
                            hovertemplate=name + ": $%{x:,.0f}<extra></extra>")
        ui.chart(fig, height=90, barmode="stack", showlegend=False, xaxis_visible=False, xaxis_range=[0, amount], yaxis_visible=False, margin=dict(l=0, r=0, t=4, b=4))
        rows = "".join(f'<tr><td><span style="color:{c}">■</span>&ensp;{n}</td><td class="num">{v / amount:.0%}</td><td class="num">${v:,.0f}</td></tr>'
                       for n, v, c in parts if v > 0)
        x, y = st.columns([1, 1], gap="large")
        with x:
            st.html(f'<table class="stmt"><thead><tr><th>Where it goes</th><th>Share</th><th>Amount</th></tr></thead><tbody>{rows}'
                    f'<tr class="total"><td>Total</td><td class="num">100%</td><td class="num"><span>${amount:,.0f}</span></td></tr></tbody></table>')
        with y:
            st.markdown("**How it got there**")
            for reason in result["reasons"]:
                st.markdown("- " + reason)
            if stocks:
                st.markdown("- Your stocks: " + ", ".join(f"{s['ticker']} ({s['relative'].capitalize()}, {s['standalone'].capitalize()})" for s in stocks) + ".")
            if result["stock_share"] > 0:
                st.markdown(f"- If stocks fell 50%, as they roughly did in 2007 to 2009, this split would lose about "
                            f"**\\${result['severe_loss']:,.0f}** ({result['severe_loss'] / amount:.0%}). It could take years to recover.")
        st.caption("This is a worked example from fixed rules, not a recommendation. The rules do not know your taxes, income or other savings.")
ui.disclaimer()
