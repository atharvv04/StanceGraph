# Institutional deployment

The transfer directory contains the application wheel, hash-pinned runtime wheelhouses for CPython 3.13 on Windows AMD64 and Linux x86-64, Vite assets, audited public data, source and frontend license notices, startup and diagnostic scripts, an nginx example and SHA-256 manifest. Keep this data directory dedicated to the shipped public profile. The owner review archive and local academic bundle are separate.

From the extracted release directory on Linux (a glibc-compatible distribution, Python 3.13 and venv):

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install --no-index --find-links wheels --require-hashes -r requirements.txt
.venv/bin/python -m pip install --no-index --no-deps wheels/stancegraph-0.1.0-py3-none-any.whl
.venv/bin/python start.py --port 8767
```

In a second terminal in the same directory:

```sh
.venv/bin/python verify.py --base http://127.0.0.1:8767 --profile public
```

On Windows use `py -3.13 -m venv .venv` and `.venv\Scripts\python.exe` in the equivalent commands. The application opens at [localhost](http://127.0.0.1:8767/) and readiness is reported at [the health endpoint](http://127.0.0.1:8767/api/health).

## Behind the institutional proxy

Use a single same-origin application worker. Place nginx on the same host network and use the example configuration with institutional TLS files, DNS name and appropriate local policy. Set `STANCEGRAPH_TRUSTED_PROXY=127.0.0.1` only when that immediate peer is the trusted proxy. The starter defaults to disabled forwarded-header handling. The proxy replaces client-supplied forwarding headers. Limit body size to 2 KiB on laboratory requests and apply the example per-client rates as starting settings, adjusting for observed traffic and shared NAT. Configure restart-on-failure and poll `/api/health`. Use a shared HTTPS origin for the frontend and API. The certificate paths and server name in the example are placeholders.

## Build from the research working tree

Start with the frozen named inputs and Python 3.13. Install Node dependencies from the existing lock and build assets. Export the runtime lock with hashes. Use a fresh target output path and keep downloaded dependency wheels in ignored working directories.

```sh
npm --prefix frontend ci
npm --prefix frontend run build
uv run --locked python scripts/prepare_studio.py --profile public --out work/final-release/data-public
uv run --locked python scripts/check_studio_release.py --profile public work/final-release/data-public
uv export --locked --no-dev --no-emit-project --format requirements-txt --output-file work/final-release/runtime-audit.txt
uv build --wheel --out-dir work/final-release/deploy/wheels
python -m pip download --require-hashes --only-binary=:all: --platform manylinux_2_28_x86_64 --platform manylinux_2_26_x86_64 --platform manylinux2014_x86_64 --implementation cp --python-version 3.13 --abi cp313 --dest work/final-release/deploy/wheels -r work/final-release/runtime-audit.txt
python deploy/assemble.py work/final-release/standalone --data work/final-release/data-public --requirements work/final-release/runtime-audit.txt --wheelhouse work/final-release/deploy/wheels
```

To include support for the owner’s Windows host, also run `python -m pip download --require-hashes --only-binary=:all: --dest work/final-release/windows-wheels -r work/final-release/runtime-audit.txt` on Windows AMD64, then pass its directory as a second `--wheelhouse` argument. To prepare the local academic preview, build a separate directory with `--profile local-review` and start `uv run --locked python deploy/start.py --data work/final-release/data-local --web frontend/dist --port 8771`. The runtime requires only the assembled release directory and an installed Python interpreter.

