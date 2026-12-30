# Basis: stock ratings you can check

Type a ticker and get two ratings, with every number behind them on the page.

- **Will it beat the S&P 500?** A 0 to 100 score from valuation, profitability, momentum, growth and CAPM alpha.
- **Is the reward worth the risk?** The chance of beating cash, weighed against the chance of a 20% drop.

<!-- Add your live link and a screenshot here -->

## What the testing showed

Tested on 20 large US companies, 1990 to 2022, using only information available at each point in time.

| Rating on risk | Fell 20% or more within 12 months | Beat cash |
|---|---|---|
| Buy | 12% | 73% |
| Hold | 29% | 65% |
| Sell | 45% | 61% |

- Trained only on data before 2013, the drop model then ranked **456 companies it had never seen**. The safest fifth had a 20% drop 9% of the time, the riskiest fifth 42%.
- It **cannot time a market crash**, and stocks rated Sell also had the highest average return.
- **Beating the index is not proven.** Momentum and alpha leaned the right way, but within the range of luck. Machine learning scored 0.50, a coin flip, so the app gives it no weight until it does better.
- Valuation, profitability and growth could not be tested, because free data has no history for them.

Run it yourself: `pip install -r requirements-dev.txt`, then `python research/validate.py`.

## Pages

| Page | What it is for |
|---|---|
| Analyze | One stock: ratings, how the score adds up, price range, risk, news |
| Compare | Up to 8 stocks on one chart |
| Plan | How your timeline and nerves change what you might do |
| Track record | Where the model works and where it does not |
| Method | How it works, glossary, sources |

## Files

```
Home.py               start here (main file for Streamlit)
core/scoring.py       the model: features, machine learning, scores, ratings
core/data.py          Yahoo Finance downloads and caching
core/forecast.py      GARCH volatility and simulated prices
core/news.py          FinBERT headline tone
core/plan.py          rules for the Plan page
core/ui.py            colours, styling, charts. Change APP_NAME and REPO_URL here
views/                one file per page
research/             the long-run test and its saved results
tests/                checks on made-up data
```

## Run it

```bash
pip install -r requirements.txt
streamlit run Home.py
```

On Streamlit Community Cloud, set the main file to `Home.py`.

## Credits

The first version was a team project for AC 420 at Boston University. This version was developed further by one team member. The code was written with Claude, an AI assistant by Anthropic. Files that Claude wrote are marked `[AI-GENERATED]` at the top.

For learning, not investment advice.
