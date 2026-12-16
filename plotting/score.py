# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from utils.eval import IFS, PANELS

METRICS = {
    "crps": ("CRPS", "crps"),
    "rmse": ("RMSE", "mean_rmse"),
    "ssr": ("SSR", "unbiased_spread_skill"),
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("experiments", nargs="+")
    p.add_argument("--output", default="media/score")
    return p.parse_args()


def main(args: argparse.Namespace) -> None:
    ens = json.loads(IFS.read_text())
    baseline = ens["scores"]
    lead_hours = np.array(ens["lead_hours"])
    keep = (lead_hours > 0) & (lead_hours % 12 == 0)
    runs = [
        json.loads(Path("experiments", e, "result.json").read_text())
        for e in args.experiments
    ]
    colors = plt.cm.viridis(np.linspace(0.85, 0.1, len(runs)))
    for key, (ylabel, baseline_key) in METRICS.items():
        fig, axes = plt.subplots(3, 3, figsize=(10, 6.5), sharex=True)
        for ax, (name, title, scale) in zip(axes.flat, PANELS):
            s = 1 if key == "ssr" else scale
            baseline_values = np.array(baseline[baseline_key][name], dtype=float)[keep]
            ax.plot(
                lead_hours[keep] / 24,
                baseline_values * s,
                color="black",
                lw=1.5,
                label="IFS ENS",
            )
            for experiment, d, color in zip(args.experiments, runs, colors):
                hours = np.array(d["lead_hours"])
                twelve = hours % 12 == 0
                values = np.array(d[key][name])[twelve] * s
                ax.plot(
                    hours[twelve] / 24,
                    values,
                    color=color,
                    lw=2,
                    label=Path(experiment).name,
                )
            if key == "ssr":
                ax.axhline(1, color="0.7", lw=1, ls=":")
                lo, hi = ax.get_ylim()
                ax.set_ylim(np.floor(lo * 10) / 10, np.ceil(hi * 10) / 10)
                ax.yaxis.set_major_locator(plt.MultipleLocator(0.1))
                ax.yaxis.set_major_formatter("{x:.1f}")
            ax.set_title(title.split(" ")[0] if key == "ssr" else title)
            ax.grid(True, alpha=0.3)
            ax.set_xticks(np.arange(0, 16, 2))
            ax.set_xlim(0, 15)
        axes[0, 0].legend(frameon=False)
        axes[2, 1].set_xlabel("lead [days]")
        axes[1, 0].set_ylabel(ylabel)
        fig.tight_layout()
        fig.savefig(f"{args.output}_{key}.png", dpi=300)


if __name__ == "__main__":
    main(parse_args())
