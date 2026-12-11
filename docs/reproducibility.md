# Reproduction and provenance

The original full Kaggle experiment completed 2 December 2026 on CPU. The observed Python/package versions are recorded in provenance/kaggle_environment.json and requirements-kaggle-observed.txt. The portable requirements file is not a full environment lock, and exact numerical agreement on another software/hardware stack is not established.

The original results ZIP is retained byte-for-byte at results/thesis_results.original.zip. It includes simulation/model/mask caches, all tables/figures, exclusions, source snapshots and feeder inputs. The extracted result-view folders duplicate its numerical tables and manifests. The outer F7.1 PDF/PNG and F6.1 caption metadata correct two presentation-only field-capacity statements. Original archive bytes remain unchanged.

The executed notebook distributed here is explicitly a post-execution presentation derivative, with the same execution counts and numerical outputs, two caption corrections and removal of the student identifier. It was not re-executed. The exact original executed notebook hash is recorded separately in provenance/original_run.json. Prepared public notebooks retain every scientific module/setting, disable optional remote backup by default and require no secret for reproduction. If remote backup is enabled, supply your own Kaggle username and secret; never put tokens in a notebook or repository.

Run the standalone full or smoke notebook on Kaggle CPU with Internet enabled. Smoke is a development check and cannot be used as paper evidence. Alternatively install the package in an isolated Python environment and run `python scripts/run_pipeline.py --scale smoke`; select full deliberately for the multi-hour experiment. This command uses no remote checkpoint service. Never write a new run over the published result folder.

The separate numerical reconstruction audit passed 96/96 checks on the full run. Package verification is separate and does not rerun training or explanations. Use `python scripts/verify_repository.py` for hashes, notebooks, manifests, sources and archive integrity; use `python -m pytest tests -q` for implementation tests.

## Published version

Version 1.0.0 is openly available at https://doi.org/10.5281/zenodo.24930846 and the matching GitHub release. Public downloads from both services match the same release ZIP SHA-256; see provenance/release_publication.json. The DOI identifies software and results, not a published manuscript. The archived package was prepared with a pre-reserved DOI just before publication; its unchanged packaging-time wording does not describe the current DOI status.
