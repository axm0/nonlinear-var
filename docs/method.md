# Method

## 1. Implied-volatility surface

With log-moneyness $k=\ln(K/F_T)$ and at-the-money total variance $\theta_T$, SSVI sets

$$w(k,\theta)=\frac{\theta}{2}\left(1+\rho\varphi k+\sqrt{(\varphi k+\rho)^2+1-\rho^2}\right),\qquad
\varphi(\theta)=\frac{\eta}{\sqrt{\theta(1+\theta)}}.$$

$\eta(1+|\rho|)\le 2$ rules out butterfly arbitrage, and $\theta_T$ increasing in $T$ rules out
calendar arbitrage. The term structure mean-reverts from $v_0$ to $v_\infty$:

$$\theta_T=v_\infty T+(v_0-v_\infty)\frac{1-e^{-\kappa T}}{\kappa}.$$

$v_\infty$ is the trailing one-year median of 30-day variance.

**Matching the Cboe index.** A VIX-style index squared is the price of a log contract, not
at-the-money variance. The model's log-contract value is

$$V(\theta)=2\int_0^\infty\frac{O(K)}{K^2} dK,$$

where $O$ is the out-of-the-money option. With a fixed skew, $V$ depends only on $\theta$, so one
table converts the index to $\theta$ and prices every variance swap.

## 2. Local volatility and the full pricer

Dupire's formula in total-variance form is

$$\sigma^2_{loc}(k,T)=\frac{\partial_T w}{g(k)},\qquad
g=\left(1-\frac{k w'}{2w}\right)^2-\frac{w'^2}{4}\left(\frac1w+\frac14\right)+\frac{w''}{2}.$$

Away from the money, $\partial_T w$ grows like $1/\sqrt T$ as $T\to0$. Sampling it at step
midpoints makes the solver converge at first order only. Its integral is finite, so each step uses
$(w(k,t_1)-w(k,t_0))/(t_1-t_0)$ instead. On 4,000 European prices that cut the mean error from 1.16
to 0.06 basis points of spot, and the largest from 4.1 to 0.4. `nlvar checks` runs both versions.

The price solves the Black-Scholes PDE in log-spot with this volatility:

- 400 space steps, with the strike and any barrier placed exactly on a node.
- 100 Crank-Nicolson steps, graded quadratically towards expiry, with four implicit half steps
  first to damp the payoff kink.
- Early exercise by Ikonen-Toivanen splitting. Each step is one tridiagonal solve followed by an
  explicit update of the exercise premium.

Against a grid with 4 times the space steps and 16 times the time steps, this grid is off by 0.09
basis points on average on American options and 0.02 on knock-outs (`nlvar checks`, 512 contracts of
each type).

Spot is normalised to 1. The surface moves with moneyness, so a spot shock changes only $K/S$.

## 3. Learning only what has no formula

The PDE reproduces the implied surface, so a European option needs no network. That gives a
control variate that removes the smile, the level of volatility, and the payoff kink:

$$V_{American}=\underbrace{BS(K,T,w(k,\theta_T))}_{\text{closed form}}+\underbrace{N(x)}_{\text{early-exercise premium}}.$$

For a down-and-out put the closed form is Reiner-Rubinstein at the strike's implied volatility,
and the network learns the effect of skew on the barrier. Each network has four layers of 128 SiLU
units and six inputs: $\ln K$, $\sqrt T$, $\ln\sqrt{v_0}$, $\ln\sqrt{v_\infty}$, $r$, and $q$.
Training uses 262,144 Sobol points. Outputs are floored at zero or intrinsic value. The mean network
error on American options, 0.07 to 0.10 basis points, is about the size of the solver's own error.

**A sampling bug worth knowing about.** The first version sent every second Sobol point towards the
barrier. Sobol points are structured, and every second one covers only half of another dimension.
The network had never seen low volatility near the barrier, and the first test set had the same
hole. A test with a different seed found errors of up to 214 basis points of spot. That number is a
note from development, and no command here reproduces it. The points are now chosen at random, and
`test_training_samples_cover_every_corner` guards against a repeat.

## 4. Scenarios

Shock $s$ is the joint one-day log change in spot and volatility of all six names. For date $t$ it
is rescaled by $\sigma_t/\sigma_s$, where both are EWMA forecasts with decay 0.94 that use only
earlier days. The same rescaling is applied to every name's own volatility, so the dependence
between names comes from the days themselves.

VaR is the fifth-worst of 500 scenario losses. Expected shortfall is the mean of the worst twelve.

## 5. Screening

The surrogate values all 500 scenarios. The PDE then values the worst 25, along with today's prices
and deltas, and VaR comes from those exact values. The answer equals full revaluation if the true
worst twelve are among the 25.

The reported margin is $(r_{26}-e_{12})/\max|e-r|$, where $r_{26}$ is the surrogate P&L of the
worst scenario left out, $e_{12}$ is the twelfth-worst exact P&L, and the denominator is the largest
surrogate error on the 25 repriced scenarios. A margin above 1 means an excluded scenario could enter the tail only
with an error larger than any observed.

## 6. Explaining a change in VaR

Between two dates three inputs change: today's market, the window of shocks, and the volatility
used to rescale them. Changing them one at a time gives a different split for each order. Averaging
over all six orders gives the Shapley value, whose parts always add up to the full change.

## 7. Testing the VaR

Kupiec's test compares the exception rate with 1%. Christoffersen's compares the chance of an
exception after a quiet day with the chance after an exception. Both are likelihood-ratio tests with
one degree of freedom.
