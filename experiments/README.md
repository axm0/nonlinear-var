# Screening under synthetic stress

Run `PYTHONPATH=src python experiments/stress.py`. Six synthetic sets of 500
scenarios test a correlated selloff, an independent volatility jump and a
single-stock shock, using two seeds each. The portfolio and its options subset
share inputs. Each full PDE revaluation supplies a reference for closed-form
ranking followed by exact revaluation of 25 scenarios.

Across these 12 comparisons the fixed screen reproduced VaR and expected
shortfall. In the independent volatility test the last needed scenario
ranked 22nd for the whole portfolio, versus a budget of 25. These are
constructed cases, not a new market backtest. The adaptive count reuses
stored exact outcomes and should not be used to report runtime.
