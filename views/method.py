# [AI-GENERATED]
"""Method: how the ratings are made, their limits, a glossary, sources and credits."""
import streamlit as st

from core import scoring, ui

st.title("How the ratings work")
st.markdown("Each stock gets two ratings, because “will it beat an index fund?” and “is it worth the risk?” are different questions.")
how, terms, credits = st.tabs(["The two ratings", "Glossary", "Sources and credits"])

with how:
    st.subheader("Will it beat the S&P 500?")
    st.markdown(f"Five pillars are scored from 0 to 100, where 50 is average. The weighted total decides the rating: "
                f"Buy at {scoring.BUY_SCORE} or more, Sell at {scoring.SELL_SCORE} or less, Hold in between.")
    W = scoring.WEIGHTS
    st.markdown(f"""
| Pillar | Weight | What it measures | Compared with |
|---|---|---|---|
| Valuation | {W['Valuation']}% | Earnings, EBITDA and free cash flow for each dollar of price | Competitors |
| Profitability | {W['Profitability']}% | Return on equity, operating margin, low debt | Competitors |
| Momentum | {W['Momentum']}% | Return over the past year, skipping the latest month | About 70 large companies |
| Growth | {W['Growth']}% | Revenue and earnings growth | Competitors |
| CAPM alpha | {W['CAPM alpha']}% | Past-year return beyond what market risk explains | About 70 large companies |
""")
    st.markdown(f"""
**The machine-learning vote** can take up to {scoring.MAX_ML_WEIGHT}% of the score, but only if it proves itself. Each day the app tests it on past years it had not seen. If it scores {scoring.ML_MIN_AUC:.2f} or less, where 0.50 is a coin flip, it gets no weight.

**Missing numbers** are skipped and their weight is shared among the other pillars. If more than 40% of the weight is missing, the stock is not rated.
""")
    st.subheader("Is the reward worth the risk?")
    st.markdown(f"""
This rating uses two numbers.

- **Chance of beating cash.** CAPM gives an expected return: today's T-bill rate plus beta times {scoring.MARKET_PREMIUM:.0%}. The stock's volatility turns that into a probability.
- **Chance of a 20% drop.** A logistic regression looks at volatility, recent volatility, beta and distance from the 12-month high, each compared with the typical large company. It knows which stocks are riskier than others. It does not know when the whole market will fall.

It is a Buy when the chance of beating cash is at least {scoring.GOOD_ODDS:.0%} and the drop chance is at most {scoring.LOW_DROP:.0%}. It is a Sell when the drop chance reaches {scoring.HIGH_DROP:.0%} or the chance of beating cash falls below {scoring.POOR_ODDS:.0%}.
""")
    st.subheader("What it cannot do")
    st.markdown("""
- It cannot reliably predict prices. The Track record page shows where it helped and where it did not.
- The weights and cutoffs are judgment calls.
- Company numbers come from Yahoo Finance and are sometimes missing or late.
- Competitor lists can be imperfect. A company with several businesses has no exact match.
- News, analyst targets and the price range are context. They never change a rating.
""")

with terms:
    for word, meaning in {
        "Alpha": "The part of a stock's return that market risk does not explain. It is usually hard to tell apart from luck.",
        "AUC": "A score for predictions. 0.50 is a coin flip and 1.00 is perfect. It is the chance that the model ranks a real “yes” above a real “no”. This app measures it within each month.",
        "Beta": "How strongly a stock moves with the market. A beta of 1.5 means a 1% market move has gone with a 1.5% move in the stock.",
        "CAPM": "The Capital Asset Pricing Model. Expected return equals the cash rate plus beta times the extra return stocks earn over cash.",
        "Earnings yield": "Earnings divided by price, which is the P/E ratio upside down. It still makes sense when a company loses money.",
        "EBITDA / enterprise value": "Operating earnings compared with the value of the whole business, including debt.",
        "Free cash flow yield": "Cash left after running and investing in the business, divided by the company's market value.",
        "GARCH": "A model of volatility that knows calm days tend to follow calm days and wild days follow wild ones.",
        "Momentum": "Stocks that did well over the past year have tended to keep doing well for a while. The latest month is skipped because it often reverses.",
        "P-value": "How often you would see a result this strong if there were really nothing there. Smaller means less likely to be luck.",
        "R²": "The share of a stock's ups and downs explained by the market.",
        "Volatility": "How much returns swing around in a typical year.",
        "Walk-forward test": "Train on the past, predict the next year, move forward, repeat. The model never sees the answers in advance.",
    }.items():
        st.markdown(f"**{word}.** {meaning}")

with credits:
    st.markdown("""
**Data.** Yahoo Finance through the yfinance library. The long-run study uses skfolio's public dataset of 20 US stocks, 1990 to 2022, and Plotly's public S&P 500 dataset, 2013 to 2018.

**Tools.** Python, Streamlit, pandas, NumPy, statsmodels, scikit-learn, arch, Plotly, ONNX Runtime. The typeface is Geist, under the SIL Open Font License.

**News model.** FinBERT by Prosus AI, in a compressed copy published by Xenova on Hugging Face. VADER is the backup.

**Research behind the pillars**
- Sharpe (1964), *Capital asset prices*: CAPM
- Blume (1971), *On the assessment of risk*: betas drift toward 1
- Bollerslev (1986), *Generalized autoregressive conditional heteroskedasticity*: GARCH
- Fama and French (1992), *The cross-section of expected stock returns*: value
- Jegadeesh and Titman (1993), *Returns to buying winners and selling losers*: momentum
- Novy-Marx (2013), *The other side of value: the gross profitability premium*: profitability
- Araci (2019), *FinBERT: Financial sentiment analysis with pre-trained language models*

**How it was made.** The first version was a team project for AC 420 at Boston University. This version was developed further by one team member. The code was written with Claude, an AI assistant by Anthropic.
""")
    if ui.REPO_URL:
        st.link_button("View the code on GitHub", ui.REPO_URL, icon=":material/code:")
ui.disclaimer()
