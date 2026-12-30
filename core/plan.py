# [AI-GENERATED]
"""Turns someone's situation into an example split of their money, using fixed, visible rules."""
SEVERE_FALL = 0.50          # roughly what US stocks lost from late 2007 to early 2009
MAX_IN_PICKS = 0.20         # individual stocks: at most a fifth of the stock money
MAX_PER_STOCK = 0.05        # and at most 5% of all the money in any one company
HORIZONS = {"Less than 3 years": 0.0, "3 to 5 years": 0.40, "5 to 10 years": 0.75, "More than 10 years": 1.0}


def build_plan(amount, horizon, max_fall, has_emergency_fund, has_costly_debt, stocks):
    """`stocks` is a list of {"ticker", "relative", "standalone", "volatility"}.
    Returns the split in dollars plus the reason for every step."""
    reasons = []
    if has_costly_debt:
        return {"blocked": "Pay off the high-interest debt first. Clearing a 20% card balance is a guaranteed "
                           "20% saving, and no stock offers that."}
    if not has_emergency_fund:
        return {"blocked": "Build an emergency fund first, usually three to six months of expenses in savings. "
                           "Without one, a surprise bill can force you to sell at a bad moment."}

    by_time = HORIZONS[horizon]
    by_nerve = min(1.0, max_fall / SEVERE_FALL)
    share = min(by_time, by_nerve)
    if by_time == 0:
        reasons.append("You need this money within 3 years, which is too soon to recover from a bad market, so it all stays in cash.")
    else:
        limit = "how long you can wait" if by_time < by_nerve else "the loss you can accept"
        reasons.append(f"Up to {share:.0%} goes into stocks. That limit comes from {limit}.")

    # Individual stocks must look likely to beat the index AND not be rated too risky
    picks = [s for s in stocks if s["relative"] == "BUY" and s["standalone"] != "SELL"]
    pick_dollars = {}
    if share > 0 and picks:
        budget = amount * share * MAX_IN_PICKS
        steadiness = {s["ticker"]: 1 / s["volatility"] for s in picks}       # calmer stocks get more
        total = sum(steadiness.values())
        pick_dollars = {t: float(int(min(budget * w / total, amount * MAX_PER_STOCK))) for t, w in steadiness.items()}
        reasons.append(f"{len(picks)} of your {len(stocks)} stocks qualified. Together they get at most "
                       f"{MAX_IN_PICKS:.0%} of the stock money, and no single one gets more than {MAX_PER_STOCK:.0%} of the total.")
    elif share > 0 and stocks:
        reasons.append("None of your stocks qualified. To qualify, a stock needs a Buy against the S&P 500 and must not be "
                       "rated Sell on risk. The money goes to the index fund instead.")
    in_picks = sum(pick_dollars.values())
    index = round(amount * share - in_picks, 2)
    return {"blocked": None, "cash": round(amount - index - in_picks, 2), "index": index, "picks": pick_dollars,
            "stock_share": share, "severe_loss": (index + in_picks) * SEVERE_FALL, "reasons": reasons}
