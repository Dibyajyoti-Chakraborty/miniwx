# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Stream WeatherBench2 ERA5 128x64 (1979-2021) from GCS into a zarr v3 store with
one time step per chunk and one year per shard.

uv run --group data scripts/rechunk.py data/era5_128x64.zarr
"""

import shutil
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import cache
from multiprocessing import get_context
from pathlib import Path
from typing import cast

import numpy as np
import zarr
from tqdm import tqdm
from zarr.codecs import BloscCodec

SRC = (
    "gs://weatherbench2/datasets/era5/1959-2022-6h-128x64_equiangular_conservative.zarr"
)
YEARS = ("1979", "2022")
SHARD = 1464
WORKERS = 16


def open_src() -> zarr.Group:
    return zarr.open_group(SRC, mode="r", storage_options={"token": "anon"})


def arr(g: zarr.Group, name: str) -> zarr.Array:
    a = g[name]
    assert isinstance(a, zarr.Array)
    return a


@cache
def groups(dst: str) -> tuple[zarr.Group, zarr.Group]:
    return open_src(), zarr.open_group(dst, mode="r+")


def copy(dst: str, name: str, lo: int, i: int) -> None:
    src, out = groups(dst)
    a, b = arr(src, name), arr(out, name)
    n = min(SHARD, b.shape[0] - i)
    b[i : i + n] = a[lo + i : lo + i + n]


def main(dst: Path) -> None:
    tmp = f"{dst}.partial"
    src = open_src()
    hours = np.asarray(arr(src, "time")[:]).astype("timedelta64[h]")
    lo, hi = np.searchsorted(
        np.datetime64("1959-01-01") + hours, np.array(YEARS, "datetime64[h]")
    ).tolist()

    shutil.rmtree(tmp, ignore_errors=True)
    out = zarr.create_group(tmp)
    tasks = []
    for name, a in src.arrays():
        attrs = dict(a.attrs)
        dims = cast(list[str], attrs.pop("_ARRAY_DIMENSIONS"))
        timed = dims[0] == "time"
        shape = (hi - lo, *a.shape[1:]) if timed else a.shape
        sharded = timed and a.ndim > 1
        b = out.create_array(
            name,
            shape=shape,
            dtype=a.dtype,
            fill_value=a.fill_value,
            chunks=(1, *shape[1:]) if sharded else shape,
            shards=(SHARD, *shape[1:]) if sharded else None,
            compressors=BloscCodec(cname="lz4", clevel=5, shuffle="shuffle"),
            dimension_names=dims,
            attributes=attrs,
        )
        if sharded:
            tasks += [(name, i) for i in range(0, shape[0], SHARD)]
        else:
            b[...] = a[lo:hi] if timed else a[...]

    with ProcessPoolExecutor(WORKERS, mp_context=get_context("spawn")) as pool:
        futures = [pool.submit(copy, tmp, name, lo, i) for name, i in tasks]
        for f in tqdm(
            as_completed(futures), total=len(futures), desc="ERA5", unit="shard"
        ):
            f.result()

    Path(tmp).rename(dst)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
