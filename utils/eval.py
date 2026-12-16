# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Ensemble rollout evaluation: score vs. IFS-ENS, fair CRPS, RMSE, and spread/skill ratio.

uv run -m utils.eval --experiment default
uv run torchrun --standalone --nproc_per_node=8 -m utils.eval --experiment default
"""

import argparse
import json
import math
from pathlib import Path

import torch
import torch.distributed as dist
from tqdm import tqdm

from dataset import (
    ERA5Rollout,
    calculate_latitude_weights,
    setup_dataloader,
)
from utils.dist import is_main_process, print0, setup_distributed, setup_torch

IFS = Path(__file__).parents[1] / "data" / "ifs_ens_scores.json"
PANELS = [
    ("2m_temperature", "T2M [K]", 1),
    ("10m_u_component_of_wind", "U10 [m s⁻¹]", 1),
    ("mean_sea_level_pressure", "MSLP [Pa]", 1),
    ("temperature_850", "T850 [K]", 1),
    ("v_component_of_wind_850", "V850 [m s⁻¹]", 1),
    ("specific_humidity_700", "Q700 [g kg⁻¹]", 1000),
    ("geopotential_500", "Z500 [m² s⁻²]", 1),
    ("u_component_of_wind_500", "U500 [m s⁻¹]", 1),
    ("temperature_500", "T500 [K]", 1),
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--experiment", required=True)
    p.add_argument("--ensemble", type=int, default=16)  # members, per rank
    p.add_argument("--days", type=int, default=15)  # rollout horizon (6-hourly)
    p.add_argument("--batch-size", type=int, default=16)  # ICs (forward = E * this)
    p.add_argument("--checkpoint", default=None)  # default: experiments/<n>/final.pt
    return p.parse_args()


@torch.compile(dynamic=False)
def fair_crps(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pred, m = pred.float(), pred.shape[0]
    mae = (pred - target).abs().mean(dim=0)
    spread = (pred[:, None] - pred).abs().sum((0, 1)) / (2 * m * (m - 1))
    return mae - spread


@torch.inference_mode()
def rollout_metrics(netp, loader, ds: ERA5Rollout, members: int, desc="val"):
    lead = {m: i for i, m in enumerate(ds.steps)}
    w_lat = calculate_latitude_weights(ds.shape[1]).cuda()
    acc = {
        k: torch.zeros(len(lead), ds.shape[0], device="cuda", dtype=torch.float64)
        for k in ("sse", "crps", "var", "sse1", "sae")
    }
    n = torch.zeros((), device="cuda", dtype=torch.float64)

    rng = torch.cuda.get_rng_state()
    torch.cuda.manual_seed(1234)
    for x, ys, f in tqdm(
        loader,
        desc=desc,
        leave=False,
        dynamic_ncols=True,
        disable=not is_main_process(),
    ):
        x, ys, f = (t.cuda(non_blocking=True) for t in (x, ys, f))
        b, _, h, w = x.shape
        cur = x.repeat(members, 1, 1, 1)
        for m in range(1, max(lead) + 1):
            cur = netp(cur, f[:, m - 1].repeat(members, 1, 1, 1))
            if (i := lead.get(m)) is None:
                continue
            ens = cur.unflatten(0, (members, b))
            truth = ys[:, i]
            crps = fair_crps(ens, truth)
            acc["sse"][i] += (w_lat * (ens.mean(dim=0) - truth).square()).sum((0, 2, 3))
            acc["crps"][i] += (w_lat * crps).sum((0, 2, 3))
            acc["var"][i] += (w_lat * ens.var(dim=0, correction=1)).sum((0, 2, 3))
            acc["sse1"][i] += (w_lat * (ens[0] - truth).square()).sum((0, 2, 3))
            acc["sae"][i] += (w_lat * (ens - truth).abs().mean(dim=0)).sum((0, 2, 3))
        n += b * h * w
    torch.cuda.set_rng_state(rng)

    if dist.is_initialized():
        for t in (*acc.values(), n):
            dist.all_reduce(t)

    mse, var = acc["sse"] / n, acc["var"] / n
    rmse, spread, unbiased_rmse = mse.sqrt(), var.sqrt(), (mse - var / members).sqrt()
    return {
        "rmse": rmse,
        "crps": acc["crps"] / n,
        "spread": spread,
        "ssr": math.sqrt((members + 1) / members) * spread / rmse,
        "mae": acc["sae"] / n,
        "unbiased_rmse": unbiased_rmse,
        "unbiased_ssr": spread / unbiased_rmse,
        "1st_rmse": (acc["sse1"] / n).sqrt(),
    }


def report(metrics: dict[str, torch.Tensor], ds: ERA5Rollout, hours) -> list[str]:
    cols = [ds.lead_hours.index(h) for h in hours]
    lines = []
    for key in ("crps", "ssr"):
        lines.append(f"{key:<16}" + "".join(f"{h:>9}h" for h in hours))
        for name, title, scale in PANELS:
            row = metrics[key][cols, ds.names.index(name)].tolist()
            s = scale if key == "crps" else 1
            lines.append(f"{title:<16}" + "".join(f"{v * s:>10.4g}" for v in row))
    return lines


def evaluate(netp, members=16, batch_size=16, days=15) -> dict:
    loader = setup_dataloader("val", batch_size, steps=tuple(range(1, days * 4 + 1)))
    ds: ERA5Rollout = loader.dataset  # ty: ignore[invalid-assignment]
    metrics = rollout_metrics(netp, loader, ds, members, desc="eval")
    crps = metrics["crps"].tolist()
    ifs = json.loads(IFS.read_text())
    ref = ifs["scores"]["crps"]
    ratios = [
        math.log(crps[i][ds.names.index(v)] / ref[v][ifs["lead_hours"].index(h)])
        for v, _, _ in PANELS
        for i, h in enumerate(ds.lead_hours)
        if h % 12 == 0
    ]
    score = -100 * math.expm1(sum(ratios) / len(ratios))

    hours = [h for h in (24, 72, 120, 168, 240, 360) if h in ds.lead_hours]
    for line in report(metrics, ds, hours):
        print0(f"[eval] {line}")
    print0(f"[eval] score {score:+.2f}%")
    return {
        "score": score,
        "members": members,
        "lead_hours": ds.lead_hours,
        **{k: dict(zip(ds.names, v.T.tolist())) for k, v in metrics.items()},
    }


def main(args: argparse.Namespace) -> None:
    from train import load

    setup_torch()
    setup_distributed()

    out = Path("experiments", args.experiment)
    netp = load(args.checkpoint or out / "final.pt")
    result = evaluate(netp, args.ensemble, args.batch_size, args.days)
    if is_main_process():
        (out / "result.json").write_text(json.dumps(result))

    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main(parse_args())
