# Reproduce the public reference experiments

The two protocol files in this directory are the exact frozen, LF-normalized analysis plans. `inputs.json` records the original checksums, published source identifiers, pinned CPU DeBERTa files and the stress-profile input digest. The small SemEval stress profile contains just the public-label confusion counts used by the reconstruction script. It preserves the input counts and class order. A run using this projection records the projection SHA for `noise_artifact_sha256`.

Use Python 3.13 from the repository root. Obtain sources from their original custodians under the applicable terms. Keep input corpora, newspaper text, model weights and generated artifacts under ignored local paths. The reference tasks are independent of the private Indian study corpora and annotation packets. See [data rights](../deploy/DATA_RIGHTS.md).

```powershell
uv sync --locked
uv run --locked python scripts/fetch_reference.py work/reference-validation
uv run --locked --with 'rdata==1.0.0' --with 'xarray==2025.1.2' --with 'pandas==2.2.3' python scripts/import_reference.py work/reference-validation data/reference-validation --retrieved-on 2026-12-10 --convert-rds
uv run --locked python scripts/import_angst.py work/reference-validation/angst.zip data/final-research/angst
uv run --locked python scripts/fetch_nli_m3.py models/m3-nli
uv run --locked --with-requirements requirements-phase-a.txt python scripts/final_reference_predictions.py work/reference-validation/dna_example_UKIraqWar2003.dna data/reference-validation/eder-iraq-commons/corpus.json models/m3-nli data/final-research/eder_predictions.json --threads 4
uv run --locked python scripts/final_quantification.py data/final-research data/reference-validation results/final-research --protocol reproducibility/FINAL_RESEARCH_PROTOCOL.md
uv run --locked python scripts/reference_experiments.py data/reference-validation results/reference-rerun --protocol reproducibility/REFERENCE_PROTOCOL.md --noise-benchmark reproducibility/semeval-stress-counts.json
uv run --locked --with-requirements requirements-research.txt python scripts/figures_final_research.py results/final-research results/final-research/figures
uv run --locked python scripts/test_local.py -q
```

Verify the DeBERTa checkpoint against `inputs.json` after download. The guarded downloader fetches several ancillary resources as well as the core frozen inputs. If an ancillary resource has moved, stage the original verified Eder ZIP and extracted DNA database, nuclear RDS and attributes table, and Zurich archive using the paths and digests in the manifest. The Eder archive snapshot is frozen by hash and the source by commit `f0904d01835f0680b2ea1e3bcfb025a9a0d9f23e`. A fresh download of a moving upstream branch can differ. `import_reference.py` requires the original Eder archive member structure. A mirror or author-supplied copy must match the original receipts.

Check the published Zurich 1,264-row join and the 1,012 canonical unambiguous paired keys. The organization count discrepancy remains unresolved: the paper reports 118, the exact edge keys match 102, and the two node inventories intersect at 111. The paired Zurich comparison uses 12 claim-window comparisons and five claim blocks. Equal-actor counting gave 14.24 pp change MAE and joint adjustment 26.30 pp there. The stress reconstructions reuse labeled claim-window panels. Eder remains exploratory reuse, and the independent survey join is feasibility evidence. Hardware timings, file acquisition receipts and classifier runtime may vary.

The full local Studio reconstruction also requires the frozen Phase A and final artifact exports and authorized CJP/BJP releases. A fresh clone can regenerate the public reference experiments using the above inputs. A fresh clone alone lacks the private inputs and a subset of historical product-export preparation assets. Use the assembled public bundle for independent deployment.

