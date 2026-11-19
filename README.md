# StanceGraph

StanceGraph models evidence about the public positions of political organizations over time. Its first case study is India's Cockroach Janta Party (CJP). Current research evaluates whether changes in expressed positions can be distinguished from changes in who speaks, what gets covered, and how evidence is measured. Structural-community analysis and forecasting depend on additional evidence.

## Research website and Studio

The integrated application explores five discourse datasets, observed stance, dated evidence, frozen evaluation results and a live synthetic laboratory. The local build uses a separate allowlisted data bundle and one FastAPI service for the browser and API. See the [frontend build and preview instructions](frontend/README.md) and [deployment and data policy](docs/STUDIO_DEPLOYMENT.md).

## Reproduce the pilot

With Python 3.13 and uv installed, run from the project root.

    uv sync --locked --group retrieval
    uv run --locked pytest -q
    uv run --locked python scripts/build_cjp.py data/cjp work/cjp/pilot.json --attempts data/cjp/http_attempts.jsonl
    uv run --locked stancegraph validate work/cjp/pilot.json
    uv run --locked stancegraph audit work/cjp/pilot.json data/cjp/source_review.tsv work/cjp
    uv run --locked stancegraph snapshot work/cjp/pilot.json 2026-09-24

The audit emits JSON, a pending annotation CSV and typed Parquet files queryable in DuckDB. The build uses reviewed source metadata and researcher-written summaries. It can run offline after dependency installation. Retrieval and import instructions appear in the [data policy](docs/ETHICS_AND_DATA_POLICY.md) and [corpus audit](docs/CORPUS_FEASIBILITY.md).

- [Project specification](docs/PROJECT_SPEC.md), [professor requirements](docs/PROFESSOR_REQUIREMENTS.md), and [architecture](docs/ARCHITECTURE.md)
- [Literature and novelty matrix](docs/RELATED_WORK.md), [tool decisions](docs/DECISIONS.md), and [external validation sources](docs/EXTERNAL_DATA.md)
- [Research plan](docs/RESEARCH_PLAN.md), [evaluation protocol](docs/EVALUATION_PROTOCOL.md), and [progress](docs/PROGRESS.md)
- [Milestone 1 feasibility](docs/MILESTONE_1_FEASIBILITY.md) and [human annotation workflow](docs/ANNOTATION_GUIDE.md)

## Research pipeline

With the local CJP AI release available, the backend can export the retrospective and cutoff-safe evidence graphs, ordinal distributions, composition accounting and controlled perturbation experiments. The AI labels support exploratory analysis. The static classifier benchmarks use their separately published human labels and native classes.

    uv run --locked python -m stancegraph.research data/cjp-m2/corpus_ai.json describe results/m2/cjp --origin ai --disputed-group manifesto-defection --controlled-trials 200
    uv run --locked python -m stancegraph.research data/cjp-m2/corpus_ai.json query results/m2/cjp/as-of.json --as-of 2026-11-27

The [Milestone 2 results](docs/MILESTONE_2_RESULTS.md) record the reproduction commands and limitations. The [research data contract](docs/RESEARCH_DATA_CONTRACT.md) describes the graph and analytical outputs.

## Testing with local temporary files

Run this command if your Windows system temp directory is inaccessible. The runner allocates a unique pytest directory under ignored `work/` and executes the full suite.

    uv run --locked python scripts/test_local.py -q

The Phase A research scripts include two pinned CPU stance encoders, a latent-change evaluation at matched coverage, and typed multi-dataset exports consumed by Studio. [Phase A results](docs/MILESTONE_3_PHASE_A.md)

The Phase A reference extension adds public human-coded discourse from the UK Commons and German nuclear phase-out, native binary graph exports, held-out reconstruction experiments and a Dutch ParlaMint–CHES feasibility audit. The [reference validation report](docs/REFERENCE_VALIDATION.md) records inputs, actual results, reproduction commands and limitations.

The final methodology evaluation adds an independently replayed Zurich discourse-network benchmark, actor-aware prevalence quantification, finite-population sensitivity, and trailing-window comparisons. [Research evaluation](docs/FINAL_RESEARCH_EVALUATION.md) · [Public reproduction protocol](docs/PUBLIC_REPRODUCTION.md)
