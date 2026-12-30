# [AI-GENERATED]
"""A range of possible prices: GARCH for changing volatility, plus thousands of simulated paths."""
import numpy as np
from arch import arch_model


def simulate(history, yearly_return, days, paths=5000):
    """Simulate future prices. Returns an array of shape (days + 1, paths), starting at today's price.

    Surprises are drawn from the stock's own past surprises instead of a bell curve, so the
    crashes and jumps this stock really had can happen in the simulation too."""
    returns = history.pct_change().dropna().iloc[-1260:] * 100          # last 5 years, in percent
    rng = np.random.default_rng(42)                                      # fixed seed: same input, same picture
    usual = float(returns.var())
    try:
        fit = arch_model(returns, mean="Constant", vol="GARCH", p=1, q=1).fit(disp="off")
        omega, a, b = (float(fit.params[k]) for k in ("omega", "alpha[1]", "beta[1]"))
        if a + b >= 0.999:                                               # would never settle down
            raise ValueError
        shocks = (fit.resid / fit.conditional_volatility).dropna().to_numpy()
        variance = np.full(paths, float(fit.conditional_volatility.iloc[-1]) ** 2)
        method = "GARCH"
    except Exception:
        omega, a, b = usual, 0.0, 0.0                                    # constant volatility instead
        shocks, variance, method = (returns / returns.std()).to_numpy(), np.full(paths, usual), "historical volatility"
    shocks = (shocks - shocks.mean()) / shocks.std()

    drift = np.log(1 + yearly_return) / 252
    log_price = np.zeros((days + 1, paths))
    for day in range(1, days + 1):
        variance = np.minimum(variance, 16 * usual)                      # stop a few paths exploding
        z = rng.choice(shocks, size=paths)
        sigma = np.sqrt(variance) / 100
        log_price[day] = log_price[day - 1] + drift - sigma ** 2 / 2 + sigma * z
        variance = omega + a * variance * z ** 2 + b * variance          # today's shock moves tomorrow's risk
    return float(history.iloc[-1]) * np.exp(log_price), method
