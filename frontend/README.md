# StanceGraph Research and Studio

The web application consists of a Vite production build and a read-only FastAPI service. It uses the approved local fonts and shared B1 controls. Cytoscape and ECharts load with the relevant views. The B1 static fixture remains local to its approved baseline and is excluded by `publicDir: false`.

## Local production preview

Run from the repository root. The exporter needs the original local results tree and the two already-curated Indian case corpora. Use a fresh output directory. The server only needs the prepared bundle and built static assets.

```powershell
$env:npm_config_cache = Join-Path (Get-Location) 'work/production/npm-cache'
$env:UV_CACHE_DIR = Join-Path (Get-Location) '.uv-cache'
npm.cmd --prefix frontend ci
npm.cmd --prefix frontend run build
.\.bootstrap\bin\uv.exe run --locked python scripts/prepare_studio.py --profile local-review --out work/final-release/data-local
.\.bootstrap\bin\uv.exe run --locked python scripts/check_studio_release.py --profile local-review work/final-release/data-local
.\.bootstrap\bin\uv.exe run --locked python deploy/start.py --data work/final-release/data-local --web frontend/dist --port 8767
```

Open <http://127.0.0.1:8767/>. Available Studio routes are `overview`, `graph`, `stance`, `measurement`, `evidence`, `laboratory` and `experiments`. The same origin serves all registered deep links. On macOS or Linux use `npm` and `uv` where they are on `PATH`.

For hot reload, start the same API alone at port 8765 and run `npm.cmd --prefix frontend run dev -- --port 4173`. Vite proxies `/api` to that loopback process.

## Validation

```powershell
.\.bootstrap\bin\uv.exe run --locked python scripts/test_local.py -q
npm.cmd --prefix frontend run typecheck
$env:STANCEGRAPH_URL = 'http://127.0.0.1:8767'
$env:STANCEGRAPH_CHROME = 'C:\Program Files\Google\Chrome\Application\chrome.exe'
npm.cmd --prefix frontend run review
```

Playwright writes browser checks and screenshots under `work/production/review/` by default. Set `STANCEGRAPH_REVIEW_DIR` to a fresh absolute path for a new review. Use an installed Chromium executable, or the project's available Playwright browser path. The runner checks the public article and every Studio route at four target sizes plus a tablet breakpoint.

The `local-review` bundle is for authorized local academic use. For the portable same-origin release, follow the [deployment assembly guide](../deploy/README.md) with `--profile public` and the [public data decisions](../deploy/DATA_RIGHTS.md).

See [PRODUCT.md](../PRODUCT.md), [DESIGN.md](../DESIGN.md), the [API contract](../docs/RESEARCH_DATA_CONTRACT.md), and the [deployment guide](../docs/STUDIO_DEPLOYMENT.md).

