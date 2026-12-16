# Third-Party Software

This repository contains source code only. It does not bundle or redistribute any third-party software. The packages below are downloaded and installed separately by [uv](https://docs.astral.sh/uv/) from PyPI, the PyTorch wheel index (`download.pytorch.org/whl/cu126`) and GitHub (`microsoft/dion`), at the exact versions pinned in [`uv.lock`](uv.lock) (reviewed at release). Each package is governed by its own license, linked below.

Packages published by NVIDIA (`nvidia-*`, `cuda-*`) are not listed. Direct dependencies are in **bold**; the rest are transitive. A package needed by several sections is listed once, in the first.

## Runtime

Installed by `uv sync` and required to train and evaluate.

| Component | Version | License | License file |
|---|---|---|---|
| annotated-types | 0.8.0 | MIT | [LICENSE](https://github.com/annotated-types/annotated-types/blob/HEAD/LICENSE) |
| anyio | 4.16.0 | MIT | [LICENSE](https://github.com/agronholm/anyio/blob/HEAD/LICENSE) |
| apache-tvm-ffi | 0.1.14.post1 | Apache-2.0 | [LICENSE](https://github.com/apache/tvm-ffi/blob/HEAD/LICENSE) |
| certifi | 2026.7.22 | MPL-2.0 | [LICENSE](https://github.com/certifi/python-certifi/blob/HEAD/LICENSE) |
| charset-normalizer | 3.5.2 | MIT | [LICENSE](https://github.com/jawah/charset_normalizer/blob/HEAD/LICENSE) |
| click | 8.5.0 | BSD-3-Clause | [LICENSE.txt](https://github.com/pallets/click/blob/HEAD/LICENSE.txt) |
| cwevals | 0.0.1b3 | Apache-2.0 | [PyPI](https://pypi.org/project/cwevals/0.0.1b3/) |
| **dion** | git e730c60 | MIT | [LICENSE](https://github.com/microsoft/dion/blob/HEAD/LICENSE) |
| distro | 1.9.0 | Apache-2.0 | [LICENSE](https://github.com/python-distro/distro/blob/HEAD/LICENSE) |
| donfig | 0.8.1.post1 | MIT | [LICENSE.txt](https://github.com/pytroll/donfig/blob/HEAD/LICENSE.txt) |
| einops | 0.8.2 | MIT | [LICENSE](https://github.com/arogozhnikov/einops/blob/HEAD/LICENSE) |
| filelock | 4.2.0 | MIT | [LICENSE](https://github.com/tox-dev/filelock/blob/HEAD/LICENSE) |
| **flash-attn-4** | 4.0.0b43 | BSD-3-Clause | [LICENSE](https://github.com/Dao-AILab/flash-attention/blob/HEAD/LICENSE) |
| fsspec | 2026.9.0 | BSD-3-Clause | [LICENSE](https://github.com/fsspec/filesystem_spec/blob/HEAD/LICENSE) |
| google-crc32c | 1.9.0 | Apache-2.0 | [LICENSE](https://github.com/googleapis/python-crc32c/blob/HEAD/LICENSE) |
| googleapis-common-protos | 1.75.5 | Apache-2.0 | [LICENSE](https://github.com/googleapis/google-cloud-python/blob/HEAD/packages/googleapis-common-protos/LICENSE) |
| h11 | 0.16.0 | MIT | [LICENSE.txt](https://github.com/python-hyper/h11/blob/HEAD/LICENSE.txt) |
| httpcore | 1.0.9 | BSD-3-Clause | [LICENSE.md](https://github.com/encode/httpcore/blob/HEAD/LICENSE.md) |
| httpx | 0.29.0 | BSD-3-Clause | [LICENSE.md](https://github.com/encode/httpx/blob/HEAD/LICENSE.md) |
| idna | 3.20 | BSD-3-Clause | [LICENSE.md](https://github.com/kjd/idna/blob/HEAD/LICENSE.md) |
| jinja2 | 3.1.6 | BSD-3-Clause | [LICENSE.txt](https://github.com/pallets/jinja/blob/HEAD/LICENSE.txt) |
| markupsafe | 3.0.4 | BSD-3-Clause | [LICENSE.txt](https://github.com/pallets/markupsafe/blob/HEAD/LICENSE.txt) |
| mpmath | 1.3.0 | BSD-3-Clause | [LICENSE](https://github.com/mpmath/mpmath/blob/HEAD/LICENSE) |
| msgspec | 0.22.0 | BSD-3-Clause | [LICENSE](https://github.com/jcrist/msgspec/blob/HEAD/LICENSE) |
| networkx | 3.7 | BSD-3-Clause | [LICENSE.txt](https://github.com/networkx/networkx/blob/HEAD/LICENSE.txt) |
| numcodecs | 0.17.1 | MIT | [LICENSE.txt](https://github.com/zarr-developers/numcodecs/blob/HEAD/LICENSE.txt) |
| **numpy** | 2.5.5 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 | [LICENSE.txt](https://github.com/numpy/numpy/blob/HEAD/LICENSE.txt) |
| opentelemetry-api | 1.45.1 | Apache-2.0 | [LICENSE](https://github.com/open-telemetry/opentelemetry-python/blob/HEAD/LICENSE) |
| opentelemetry-exporter-otlp-proto-common | 1.45.1 | Apache-2.0 | [LICENSE](https://github.com/open-telemetry/opentelemetry-python/blob/HEAD/LICENSE) |
| opentelemetry-proto | 1.45.1 | Apache-2.0 | [LICENSE](https://github.com/open-telemetry/opentelemetry-python/blob/HEAD/LICENSE) |
| opentelemetry-sdk | 1.45.1 | Apache-2.0 | [LICENSE](https://github.com/open-telemetry/opentelemetry-python/blob/HEAD/LICENSE) |
| opentelemetry-semantic-conventions | 0.66b1 | Apache-2.0 | [LICENSE](https://github.com/open-telemetry/opentelemetry-python/blob/HEAD/LICENSE) |
| packaging | 26.3 | Apache-2.0 OR BSD-2-Clause | [LICENSE](https://github.com/pypa/packaging/blob/HEAD/LICENSE) |
| platformdirs | 4.13.0 | MIT | [LICENSE](https://github.com/tox-dev/platformdirs/blob/HEAD/LICENSE) |
| protobuf | 7.36.2 | BSD-3-Clause | [LICENSE](https://github.com/protocolbuffers/protobuf/blob/HEAD/LICENSE) |
| pydantic | 2.14.1 | MIT | [LICENSE](https://github.com/pydantic/pydantic/blob/HEAD/LICENSE) |
| pydantic-core | 2.50.1 | MIT | [LICENSE](https://github.com/pydantic/pydantic-core/blob/HEAD/LICENSE) |
| pyyaml | 6.0.3 | MIT | [LICENSE](https://github.com/yaml/pyyaml/blob/HEAD/LICENSE) |
| quack-kernels | 0.6.5 | Apache-2.0 | [LICENSE](https://github.com/Dao-AILab/quack/blob/HEAD/LICENSE) |
| requests | 2.34.2 | Apache-2.0 | [LICENSE](https://github.com/psf/requests/blob/HEAD/LICENSE) |
| setuptools | 84.0.0 | MIT | [LICENSE](https://github.com/pypa/setuptools/blob/HEAD/LICENSE) |
| sniffio | 1.3.1 | MIT OR Apache-2.0 | [LICENSE](https://github.com/python-trio/sniffio/blob/HEAD/LICENSE) |
| sympy | 1.14.0 | BSD-3-Clause | [LICENSE](https://github.com/sympy/sympy/blob/HEAD/LICENSE) |
| **torch** | 2.14.1+cu126 | Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND BSD-3-Clause AND BSL-1.0 AND MIT | [LICENSE](https://github.com/pytorch/pytorch/blob/HEAD/LICENSE) |
| torch-c-dlpack-ext | 0.1.5 | Apache-2.0 | [LICENSE](https://github.com/apache/tvm-ffi/blob/HEAD/LICENSE) |
| **tqdm** | 4.70.2 | MPL-2.0 AND MIT | [LICENCE](https://github.com/tqdm/tqdm/blob/HEAD/LICENCE) |
| triton | 3.8.0 | MIT | [LICENSE](https://github.com/triton-lang/triton/blob/HEAD/LICENSE) |
| typing-extensions | 4.16.0 | PSF-2.0 | [LICENSE](https://github.com/python/typing_extensions/blob/HEAD/LICENSE) |
| typing-inspection | 0.4.4 | MIT | [LICENSE](https://github.com/pydantic/typing-inspection/blob/HEAD/LICENSE) |
| urllib3 | 2.8.0 | MIT | [LICENSE.txt](https://github.com/urllib3/urllib3/blob/HEAD/LICENSE.txt) |
| **wandb** | 0.31.3 | MIT | [LICENSE](https://github.com/wandb/wandb/blob/HEAD/LICENSE) |
| xxhash | 4.0.1 | BSD-2-Clause | [LICENSE](https://github.com/ifduyue/python-xxhash/blob/HEAD/LICENSE) |
| **zarr** | 3.4.2 | MIT | [LICENSE.txt](https://github.com/zarr-developers/zarr-python/blob/HEAD/LICENSE.txt) |

## Data download

Installed only with `--group data`, which `scripts/bootstrap.sh` uses for the one-time ERA5 download (`scripts/rechunk.py`).

| Component | Version | License | License file |
|---|---|---|---|
| aiohappyeyeballs | 2.7.1 | PSF-2.0 | [LICENSE](https://github.com/aio-libs/aiohappyeyeballs/blob/HEAD/LICENSE) |
| aiohttp | 3.14.5 | Apache-2.0 AND MIT | [LICENSE.txt](https://github.com/aio-libs/aiohttp/blob/HEAD/LICENSE.txt) |
| aiosignal | 1.4.0 | Apache-2.0 | [LICENSE](https://github.com/aio-libs/aiosignal/blob/HEAD/LICENSE) |
| attrs | 26.1.0 | MIT | [LICENSE](https://github.com/python-attrs/attrs/blob/HEAD/LICENSE) |
| cffi | 2.1.1 | MIT-0 | [LICENSE](https://github.com/python-cffi/cffi/blob/HEAD/LICENSE) |
| cryptography | 50.0.2 | Apache-2.0 OR BSD-3-Clause | [LICENSE](https://github.com/pyca/cryptography/blob/HEAD/LICENSE) |
| decorator | 5.3.1 | BSD-2-Clause | [LICENSE.txt](https://github.com/micheles/decorator/blob/HEAD/LICENSE.txt) |
| frozenlist | 1.8.0 | Apache-2.0 | [LICENSE](https://github.com/aio-libs/frozenlist/blob/HEAD/LICENSE) |
| **gcsfs** | 2026.12.0 | BSD-3-Clause | [LICENSE.txt](https://github.com/fsspec/gcsfs/blob/HEAD/LICENSE.txt) |
| google-api-core | 2.44.0 | Apache-2.0 | [LICENSE](https://github.com/googleapis/google-cloud-python/blob/HEAD/packages/google-api-core/LICENSE) |
| google-auth | 2.62.2 | Apache-2.0 | [LICENSE](https://github.com/googleapis/google-cloud-python/blob/HEAD/packages/google-auth/LICENSE) |
| google-auth-oauthlib | 1.5.0 | Apache-2.0 | [LICENSE](https://github.com/googleapis/google-cloud-python/blob/HEAD/packages/google-auth-oauthlib/LICENSE) |
| google-cloud-core | 2.8.0 | Apache-2.0 | [LICENSE](https://github.com/googleapis/google-cloud-python/blob/HEAD/packages/google-cloud-core/LICENSE) |
| google-cloud-storage | 3.17.1 | Apache-2.0 | [LICENSE](https://github.com/googleapis/google-cloud-python/blob/HEAD/packages/google-cloud-storage/LICENSE) |
| google-cloud-storage-control | 1.17.0 | Apache-2.0 | [LICENSE](https://github.com/googleapis/google-cloud-python/blob/HEAD/packages/google-cloud-storage-control/LICENSE) |
| google-resumable-media | 2.11.0 | Apache-2.0 | [LICENSE](https://github.com/googleapis/google-cloud-python/blob/HEAD/packages/google-resumable-media/LICENSE) |
| grpc-google-iam-v1 | 0.14.6 | Apache-2.0 | [LICENSE](https://github.com/googleapis/google-cloud-python/blob/HEAD/packages/grpc-google-iam-v1/LICENSE) |
| grpcio | 1.85.3 | Apache-2.0 | [LICENSE](https://github.com/grpc/grpc/blob/HEAD/LICENSE) |
| grpcio-status | 1.85.3 | Apache-2.0 | [LICENSE](https://github.com/grpc/grpc/blob/HEAD/LICENSE) |
| multidict | 7.2.1 | Apache-2.0 | [LICENSE](https://github.com/aio-libs/multidict/blob/HEAD/LICENSE) |
| oauthlib | 4.0.1 | BSD-3-Clause | [LICENSE](https://github.com/oauthlib/oauthlib/blob/HEAD/LICENSE) |
| propcache | 0.5.4 | Apache-2.0 | [LICENSE](https://github.com/aio-libs/propcache/blob/HEAD/LICENSE) |
| proto-plus | 1.29.0 | Apache-2.0 | [LICENSE](https://github.com/googleapis/google-cloud-python/blob/HEAD/packages/proto-plus/LICENSE) |
| pyasn1 | 0.6.5 | BSD-2-Clause | [LICENSE.rst](https://github.com/pyasn1/pyasn1/blob/HEAD/LICENSE.rst) |
| pyasn1-modules | 0.4.2 | BSD-2-Clause | [LICENSE.txt](https://github.com/pyasn1/pyasn1-modules/blob/HEAD/LICENSE.txt) |
| pycparser | 3.12 | BSD-3-Clause | [LICENSE](https://github.com/eliben/pycparser/blob/HEAD/LICENSE) |
| requests-oauthlib | 2.0.0 | ISC | [LICENSE](https://github.com/requests/requests-oauthlib/blob/HEAD/LICENSE) |
| yarl | 1.25.1 | Apache-2.0 | [LICENSE](https://github.com/aio-libs/yarl/blob/HEAD/LICENSE) |

## Plotting (optional)

Used by the `plotting.score`, `plotting.spectra` and `plotting.generate` commands in the README; animations are written with Pillow through Matplotlib. Declared in the `dev` group, which `uv sync` and `uv run` install by default (`--no-dev` excludes it). Not needed to train or evaluate.

| Component | Version | License | License file |
|---|---|---|---|
| **cartopy** | 0.26.0 | BSD-3-Clause | [LICENSE](https://github.com/SciTools/cartopy/blob/HEAD/LICENSE) |
| contourpy | 1.4.0 | BSD-3-Clause | [LICENSE](https://github.com/contourpy/contourpy/blob/HEAD/LICENSE) |
| cycler | 0.12.1 | BSD-3-Clause | [LICENSE](https://github.com/matplotlib/cycler/blob/HEAD/LICENSE) |
| fonttools | 4.67.0 | MIT | [LICENSE](https://github.com/fonttools/fonttools/blob/HEAD/LICENSE) |
| kiwisolver | 1.5.1 | BSD-3-Clause | [LICENSE](https://github.com/nucleic/kiwi/blob/HEAD/LICENSE) |
| **matplotlib** | 3.11.2 | Matplotlib License (PSF-based) | [LICENSE](https://github.com/matplotlib/matplotlib/blob/HEAD/LICENSE/LICENSE) |
| pillow | 12.3.0 | MIT-CMU | [LICENSE](https://github.com/python-pillow/Pillow/blob/HEAD/LICENSE) |
| pyparsing | 3.3.3 | MIT | [LICENSE](https://github.com/pyparsing/pyparsing/blob/HEAD/LICENSE) |
| pyproj | 3.8.0 | MIT | [LICENSE](https://github.com/pyproj4/pyproj/blob/HEAD/LICENSE) |
| pyshp | 3.1.6 | MIT | [LICENSE.TXT](https://github.com/GeospatialPython/pyshp/blob/HEAD/LICENSE.TXT) |
| python-dateutil | 2.9.0.post0 | Apache-2.0 AND BSD-3-Clause | [LICENSE](https://github.com/dateutil/dateutil/blob/HEAD/LICENSE) |
| shapely | 2.2.0 | BSD-3-Clause | [LICENSE.txt](https://github.com/shapely/shapely/blob/HEAD/LICENSE.txt) |
| six | 1.17.0 | MIT | [LICENSE](https://github.com/benjaminp/six/blob/HEAD/LICENSE) |

## Development tools

Code formatting, linting and type checking. Also in the `dev` group.

| Component | Version | License | License file |
|---|---|---|---|
| **ruff** | 0.17.7 | MIT | [LICENSE](https://github.com/astral-sh/ruff/blob/HEAD/LICENSE) |
| **ty** | 1.4.0 | MIT | [LICENSE](https://github.com/astral-sh/ty/blob/HEAD/LICENSE) |
