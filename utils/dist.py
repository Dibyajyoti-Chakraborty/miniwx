# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import warnings
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.attention import activate_flash_attention_impl
from tqdm import tqdm

LOG_FILE: Path | None = None


def setup_torch(seed: int = 42, deterministic: bool = True) -> None:
    torch.manual_seed(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True)
        torch.utils.deterministic.fill_uninitialized_memory = False  # ty: ignore[missing-attribute]
    torch.backends.cudnn.benchmark = not deterministic
    torch.set_float32_matmul_precision("high")
    # flash-attn-4 for H100/Blackwell
    if torch.cuda.get_device_capability()[0] in (9, 10):
        activate_flash_attention_impl("FA4")
    warnings.filterwarnings("ignore", message="Argument aux_data")


def setup_distributed() -> tuple[int, int, int, bool]:
    """Returns (rank, local_rank, world_size, distributed) from torchrun env."""
    if "RANK" not in os.environ:
        return 0, 0, 1, False
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl", device_id=torch.device("cuda", local_rank))
    return dist.get_rank(), local_rank, dist.get_world_size(), True


def rank() -> int:
    return int(os.environ.get("RANK", "0"))


def world_size() -> int:
    return int(os.environ.get("WORLD_SIZE", "1"))


def is_main_process() -> bool:
    return rank() == 0


def print0(msg: str) -> None:
    if is_main_process():
        tqdm.write(msg)
        if LOG_FILE:
            with LOG_FILE.open("a") as fh:
                fh.write(f"{msg}\n")
