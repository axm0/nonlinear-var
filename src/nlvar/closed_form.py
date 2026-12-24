"""Closed forms used as test oracles and as control variates for the surrogate (torch)."""

import torch

from .pde import BARRIER
from .surface import KAPPA


def cdf(x):
    return torch.special.ndtr(x)


def implied_sd(strike, t, v0, vinf, r, q, skew):
    """Total implied standard deviation sqrt(w) at a strike quoted as moneyness."""
    rho, eta = skew
    th = vinf * t - (v0 - vinf) * torch.expm1(-KAPPA * t) / KAPPA
    k = torch.log(strike) - (r - q) * t
    z = eta / torch.sqrt(th * (1 + th)) * k
    return torch.sqrt(0.5 * th * (1 + rho * z + torch.sqrt((z + rho) ** 2 + 1 - rho * rho)))


def european(sign, strike, t, r, q, sd):
    d1 = ((r - q) * t - torch.log(strike)) / sd + 0.5 * sd
    df, dq = torch.exp(-r * t), torch.exp(-q * t)
    return sign * (dq * cdf(sign * d1) - strike * df * cdf(sign * (d1 - sd)))


def knock_out_put(strike, t, r, q, sd):
    """Down-and-out put at one flat volatility (Reiner and Rubinstein, 1991)."""
    h = BARRIER * strike
    drift = (r - q) * t
    mu = drift / sd**2 - 0.5
    df, dq = torch.exp(-r * t), torch.exp(-q * t)
    shift = (1 + mu) * sd

    def leg(d, eta_, scale_s, scale_k):
        return -dq * scale_s * cdf(eta_ * d) + strike * df * scale_k * cdf(eta_ * (d - sd))

    x1 = -torch.log(strike) / sd + shift
    x2 = -torch.log(h) / sd + shift
    y1 = torch.log(h * h / strike) / sd + shift
    y2 = torch.log(h) / sd + shift
    power_k = h ** (2 * mu)
    power_s = power_k * h * h
    value = (
        leg(x1, -1, 1, 1) - leg(x2, -1, 1, 1)
        + leg(y1, 1, power_s, power_k) - leg(y2, 1, power_s, power_k)
    )
    return torch.where(h < 1, value.clamp(min=0), torch.zeros_like(value))
