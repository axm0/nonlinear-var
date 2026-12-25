"""Neural pricer for American options and knock-out puts.

The network never learns a whole price. Because the PDE's local volatility reproduces the SSVI
surface, the European part of an American option is known in closed form, so the network only
learns the early-exercise premium. For knock-outs it learns the gap to the flat-volatility
closed form. Both residuals are small and smooth.

Training can also match derivatives of the PDE price (differential machine learning, Huge and
Savine, 2020). `python -m nlvar study` compares that with spending the same PDE budget on more
price samples.
"""

from pathlib import Path

import numpy as np
import torch
from scipy.stats import qmc
from torch import nn

from . import pde
from .closed_form import european, implied_sd, knock_out_put
from .surface import STOCK

MODELS = Path("models")
KINDS = {pde.PUT: "american_put", pde.CALL: "american_call", pde.KO_PUT: "knock_out_put"}
# Transformed inputs: ln K, sqrt T, ln sqrt v0, ln sqrt vinf, r, q
LOW = np.array([-0.5, np.sqrt(2 / 252), np.log(0.05), np.log(0.12), 0.0, 0.0])
HIGH = np.array([0.5, np.sqrt(1.02), np.log(1.6), np.log(0.7), 0.06, 0.05])
BUMP = np.array([2e-3, 5e-3, 5e-3, 5e-3, 1e-3, 1e-3])


def bounds(kind):
    high = HIGH.copy()
    if kind == pde.KO_PUT:
        high[0] = -np.log(pde.BARRIER) - 1e-4
    return LOW, high


def physical(z):
    lib = torch if isinstance(z, torch.Tensor) else np
    return (lib.exp(z[:, 0]), z[:, 1] ** 2, lib.exp(2 * z[:, 2]), lib.exp(2 * z[:, 3]),
            z[:, 4], z[:, 5])


def control(kind, strike, t, v0, vinf, r, q):
    """The closed-form part of the price."""
    sd = implied_sd(strike, t, v0, vinf, r, q, STOCK)
    if kind == pde.KO_PUT:
        return knock_out_put(strike, t, r, q, sd)
    return european(1 if kind == pde.CALL else -1, strike, t, r, q, sd)


def residual(kind, z):
    exact = pde.price(kind, *physical(z), STOCK)
    return exact - control(kind, *physical(torch.as_tensor(z))).numpy()


def sample(kind, n, seed):
    low, high = bounds(kind)
    points = qmc.Sobol(6, seed=seed).random(n)
    if kind == pde.KO_PUT:
        # Half the points crowd towards the barrier, where curvature is worst. Choose them at
        # random: every second Sobol point covers only half of some other dimension.
        crowd = np.random.default_rng(seed).random(n) < 0.5
        points[crowd, 0] = 1 - (1 - points[crowd, 0]) ** 3
    return low + points * (high - low)


def label(kind, z, slopes=False):
    """PDE residuals and, if asked, their central differences in all six inputs."""
    y = residual(kind, z)
    if not slopes:
        return y, None
    grad = np.empty_like(z)
    for j in range(6):
        step = np.zeros(6)
        step[j] = BUMP[j]
        grad[:, j] = (residual(kind, z + step) - residual(kind, z - step)) / (2 * BUMP[j])
    return y, grad


class Net(nn.Module):
    def __init__(self, kind, width=128, depth=4):
        super().__init__()
        low, high = bounds(kind)
        self.register_buffer("centre", torch.tensor((low + high) / 2, dtype=torch.float32))
        self.register_buffer("span", torch.tensor((high - low) / 2, dtype=torch.float32))
        self.register_buffer("scale", torch.ones(()))
        sizes = [6] + [width] * depth
        layers = []
        for a, b in zip(sizes, sizes[1:], strict=False):
            layers += [nn.Linear(a, b), nn.SiLU()]
        self.body = nn.Sequential(*layers, nn.Linear(width, 1))

    def forward(self, z):
        return self.body((z - self.centre) / self.span).squeeze(-1) * self.scale


def fit(kind, z, y, grad=None, steps=20_000, batch=2048, lr=2e-3, seed=0):
    torch.manual_seed(seed)
    net = Net(kind)
    net.scale.fill_(float(np.std(y)))
    z, y = (torch.as_tensor(a, dtype=torch.float32) for a in (z, y))
    if grad is not None:
        grad = torch.as_tensor(grad, dtype=torch.float32) * net.span / net.scale
        weight = 1.0 / grad.square().mean(0).clamp(min=1e-6)
    optimiser = torch.optim.Adam(net.parameters(), lr=lr)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, lr, total_steps=steps)
    generator = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        pick = torch.randint(len(z), (batch,), generator=generator)
        x = z[pick].requires_grad_(grad is not None)
        out = net(x)
        loss = ((out - y[pick]) / net.scale).square().mean()
        if grad is not None:
            slope, = torch.autograd.grad(out.sum(), x, create_graph=True)
            gap = slope * net.span / net.scale - grad[pick]
            loss = loss + (gap.square() * weight).mean()
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        optimiser.step()
        schedule.step()
    return net.eval()


def save(net, kind):
    MODELS.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), MODELS / f"{KINDS[kind]}.pt")


def load():
    nets = {}
    for kind, name in KINDS.items():
        net = Net(kind)
        net.load_state_dict(torch.load(MODELS / f"{name}.pt", weights_only=True))
        nets[kind] = net.eval()
    return nets


@torch.inference_mode()
def price(nets, kind, strike, t, v0, vinf, r, q, chunk=1 << 18):
    """Surrogate prices per unit of spot. Arguments broadcast."""
    args = np.broadcast_arrays(*(np.asarray(a, float) for a in (strike, t, v0, vinf, r, q)))
    shape = args[0].shape
    flat = torch.as_tensor(np.stack([a.ravel() for a in args]))
    low, high = (torch.as_tensor(b) for b in bounds(kind))
    parts = []
    for part in flat.split(chunk, dim=1):
        k, tt, a, b, rr, qq = part
        z = torch.stack([k.log(), tt.sqrt(), a.log() / 2, b.log() / 2, rr, qq], 1)
        value = control(kind, k, tt, a, b, rr, qq)
        correction = nets[kind](z.clamp(low, high).float()).double()
        if kind == pde.KO_PUT:
            value = torch.where(k * pde.BARRIER < 1, (value + correction).clamp(min=0), 0.0)
        else:
            intrinsic = (1 - k) if kind == pde.CALL else (k - 1)
            value = torch.maximum(value + correction.clamp(min=0), intrinsic.clamp(min=0))
        parts.append(value)
    return torch.cat(parts).numpy().reshape(shape)


def closed_form(kind, *inputs):
    """The surrogate without its network."""
    return price({kind: lambda z: torch.zeros(len(z))}, kind, *inputs)
