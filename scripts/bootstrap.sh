#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# one-time setup: uv environment + ERA5 2.8° 1979–2021 (~166 GiB)
#   bash scripts/bootstrap.sh              # data goes in data/
#   bash scripts/bootstrap.sh /path/to/dir # data goes in /path/to/dir, linked from data/
#   bash scripts/bootstrap.sh /path/to/store.zarr # existing store, linked from data/

set -euo pipefail
STORE=$(realpath -m "${1:-$(dirname "$0")/../data}")
[[ $STORE == *.zarr ]] || STORE=$STORE/era5_128x64.zarr
cd "$(dirname "$0")/.."

# install uv (if not already installed)
if ! command -v uv &>/dev/null; then
    echo "→ installing uv"
    curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"

# sync the environment from uv.lock
echo "→ syncing environment"
uv sync --locked

# stream ERA5 from WeatherBench2 (public bucket, no gcloud) and rechunk to 1 step/chunk, 1 year/shard
if [ -d "$STORE" ]; then
    echo "✓ data already at $STORE"
else
    echo "→ downloading data to $STORE (~166 GiB; to change, pass a directory)"
    uv run --group data scripts/rechunk.py "$STORE"
fi

# link the store into data/, where dataset.py reads it
mkdir -p data
[ "$STORE" -ef data/era5_128x64.zarr ] || ln -sfT "$STORE" data/era5_128x64.zarr

printf "✓ bootstrap done (%d:%02d)\n" $((SECONDS / 60)) $((SECONDS % 60))
