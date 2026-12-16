# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.distributed as dist

from dataset import ERA5Rollout
from train import load
from utils.dist import setup_distributed

STEPS = (2, 60)
COLORS = ("blue", plt.cm.viridis(0.85))
PANELS = [
    ("Z500", ["geopotential_500"], 1),
    ("T850", ["temperature_850"], 1),
    ("Q700", ["specific_humidity_700"], 1e6),
    ("T2M", ["2m_temperature"], 1),
    ("KE10", ["10m_u_component_of_wind", "10m_v_component_of_wind"], 0.5),
    ("KE850", ["u_component_of_wind_850", "v_component_of_wind_850"], 0.5),
]


def legendre(lmax: int, theta: torch.Tensor) -> torch.Tensor:
    x, s = theta.cos(), theta.sin()
    p = torch.zeros(lmax + 1, lmax + 1, len(theta), dtype=torch.float64)
    p[0, 0] = (4 * math.pi) ** -0.5
    for m in range(lmax + 1):
        if m:
            p[m, m] = ((2 * m + 1) / (2 * m)) ** 0.5 * s * p[m - 1, m - 1]
        for l in range(m + 1, lmax + 1):
            a = ((4 * l * l - 1) / (l * l - m * m)) ** 0.5
            b = (((l - 1) ** 2 - m * m) / (4 * (l - 1) ** 2 - 1)) ** 0.5
            p[m, l] = a * (x * p[m, l - 1] - b * p[m, l - 2])
    return p


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("experiment")
    p.add_argument("--ics", type=int, default=128)
    p.add_argument("--members", type=int, default=8)
    p.add_argument("--output", default=None)
    return p.parse_args()


@torch.inference_mode()
def main(args: argparse.Namespace) -> None:
    rank, _, world_size, distributed = setup_distributed()
    netp = load(Path("experiments", args.experiment, "final.pt"))
    ds = ERA5Rollout(steps=STEPS)

    theta = torch.deg2rad(90 - torch.from_numpy(ds.lat_lon[0]).double())
    n = len(theta)
    k = torch.arange(1, n // 2 + 1, dtype=torch.float64)
    w = 2 / n * (1 - 2 * (torch.cos(2 * k * theta[:, None]) / (4 * k**2 - 1)).sum(-1))
    pw = (legendre(n - 1, theta) * w * 2 * math.pi / ds.shape[-1]).to(
        "cuda", torch.complex64
    )

    def spectrum(x: torch.Tensor) -> torch.Tensor:
        f = torch.fft.rfft(x, dim=-1)[..., :n]
        p = torch.einsum("bchm,mlh->bclm", f, pw).abs().square()
        p[..., 1:] *= 2
        return p.sum(-1).mean(0) / (4 * math.pi)

    forecast = torch.zeros(len(STEPS), len(ds.names), n, device="cuda")
    truth = torch.zeros(len(ds.names), n, device="cuda")
    ics = np.linspace(0, len(ds) // 2 - 1, args.ics).astype(int) * 2
    for i in ics[rank::world_size]:
        x, ys, f = (t.cuda() for t in ds[i])
        y = x.expand(args.members, -1, -1, -1)
        for s in range(1, max(STEPS) + 1):
            y = netp(y, f[s - 1].expand(args.members, -1, -1, -1))
            if s in STEPS:
                forecast[STEPS.index(s)] += spectrum(y) / len(ics)
                truth += spectrum(ys[STEPS.index(s)][None]) / (len(ics) * len(STEPS))

    if distributed:
        dist.all_reduce(forecast)
        dist.all_reduce(truth)
    if rank:
        return

    forecast, truth = forecast.cpu().numpy(), truth.cpu().numpy()
    np.savez(
        Path("experiments", args.experiment, "spectra.npz"),
        names=np.array(ds.names),
        lead_hours=np.array(ds.lead_hours),
        forecast=forecast,
        truth=truth,
    )

    def panel(x: np.ndarray, names: list[str], factor: float) -> np.ndarray:
        return factor * x[..., [ds.names.index(c) for c in names], :].sum(-2)

    degree = np.arange(1, n)
    fig, axes = plt.subplots(2, 3, figsize=(10, 4.8), sharex=True, layout="constrained")
    for ax, (title, names, factor) in zip(axes.flat, PANELS):
        ax.loglog(
            degree, panel(truth, names, factor)[1:], color="black", lw=1.0, label="ERA5"
        )
        for h, color, spec in zip(ds.lead_hours, COLORS, forecast):
            ax.loglog(
                degree,
                panel(spec, names, factor)[1:],
                color=color,
                lw=1.0,
                label=f"{h} h",
            )
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
    axes[0, 0].legend(loc="lower left", fancybox=False, edgecolor="black")
    axes[1, 1].set_xlabel("spherical harmonic degree")
    for ax in axes[:, 0]:
        ax.set_ylabel("power")
    fig.savefig(
        args.output or f"media/{Path(args.experiment).name}_spectra.png", dpi=300
    )


if __name__ == "__main__":
    main(parse_args())
