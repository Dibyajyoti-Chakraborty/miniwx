# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Rollout animation of forecast vs. truth.

uv run -m plotting.generate --experiment default
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import cartopy.crs as ccrs
import matplotlib.pyplot as plt
import torch
from matplotlib.animation import FuncAnimation, PillowWriter

from dataset import ERA5Rollout
from train import load

# (column label, dataset channel name, colormap, vmin, vmax, error range) in SI units
VARS = [
    ("q700", "specific_humidity_700", "Blues", 0.0, 0.011, 0.004),
    ("t2m", "2m_temperature", "RdBu_r", 210.0, 310.0, 10.0),
    ("z500", "geopotential_500", "viridis", 46000.0, 58500.0, 2000.0),
]
ROWS = ("forecast", "truth", "error")
MAP_W, LEFT, TOP = 4.0, 0.3, 0.6  # inches; maps are 2:1


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--experiment", required=True)
    p.add_argument("--days", type=int, default=15)
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--fps", type=int, default=8)
    p.add_argument("--output", default=None)
    p.add_argument("--title", default=None)
    return p.parse_args()


@torch.inference_mode()
def main(args: argparse.Namespace) -> None:
    steps = args.days * 4
    netp = load(Path("experiments", args.experiment, "final.pt"))
    ds = ERA5Rollout(steps=tuple(range(1, steps + 1)))
    x, ys, f = (t[None].cuda() for t in ds[args.index])
    preds = [x]
    for m in range(steps):
        preds.append(netp(preds[-1], f[:, m]))

    # roll longitude 0..360 -> -180..180 to align with cartopy coastlines
    chans = [ds.names.index(name) for _, name, *_ in VARS]
    shift = ds.shape[-1] // 2
    fcst = torch.cat(preds[1:])[:, chans].roll(shift, -1).float().cpu().numpy()
    truth = ys[0, :, chans].roll(shift, -1).float().cpu().numpy()  # (T,3,H,W)
    error = fcst - truth

    w, h = LEFT + 3 * MAP_W, TOP + 3 * MAP_W / 2
    proj = ccrs.PlateCarree()
    fig, axes = plt.subplots(
        3, 3, figsize=(w, h), subplot_kw={"projection": proj}, squeeze=False
    )
    fig.subplots_adjust(
        left=LEFT / w, right=1, bottom=0, top=1 - TOP / h, wspace=0, hspace=0
    )
    ims = []
    for j, (label, _, cmap, vmin, vmax, e) in enumerate(VARS):
        rows = [
            (fcst, cmap, vmin, vmax),
            (truth, cmap, vmin, vmax),
            (error, "RdBu_r", -e, e),
        ]
        for ax, (data, c, lo, hi) in zip(axes[:, j], rows):
            im = ax.imshow(
                data[0, j],
                origin="lower",
                extent=(-180, 180, -90, 90),
                transform=proj,
                cmap=c,
                vmin=lo,
                vmax=hi,
            )
            ax.coastlines(linewidth=0.4)
            ax.set_global()
            ims.append((im, data, j))
        axes[0, j].set_title(label, pad=3)
    for ax, name in zip(axes[:, 0], ROWS):
        ax.text(
            -0.02,
            0.5,
            name,
            rotation=90,
            va="center",
            ha="right",
            transform=ax.transAxes,
        )
    suptitle = fig.suptitle("", y=1 - 0.05 / h, va="top")

    def update(t: int):
        for im, data, j in ims:
            im.set_data(data[t, j])
        lead = f"+{(t + 1) * 6} h  (day {(t + 1) / 4:.2f})"
        suptitle.set_text(f"{args.title}  |  {lead}" if args.title else lead)

    out = (
        args.output or f"media/{Path(args.experiment).name}_forecast_{args.days}day.gif"
    )
    FuncAnimation(fig, update, frames=steps).save(
        out, writer=PillowWriter(fps=args.fps)
    )
    print(f"saved -> {out}", flush=True)


if __name__ == "__main__":
    main(parse_args())
