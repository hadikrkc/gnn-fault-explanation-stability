# GNN explanation stability for power-grid fault localization

Code and verified Kaggle results for evaluating post hoc explanations of a graph fault-zone localizer under measurement noise, missing PMUs and feeder reconfiguration.

Version **1.0.0**. [Zenodo DOI: 10.5281/zenodo.24930846](https://doi.org/10.5281/zenodo.24930846), published 11 December 2026. [GitHub release](https://github.com/hadikrkc/gnn-fault-explanation-stability/releases/tag/v1.0.0). Current release author: **Abdulhadi Kirkici**. Author metadata may be revised after supervisor review. This software/results release is separate from journal submission or acceptance.

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24930846.svg)](https://doi.org/10.5281/zenodo.24930846)

## Study

GATv2 with fixed zone pooling is explained by GNNExplainer and PGExplainer on the IEEE 123 distribution feeder. Feature-matched MLP and majority prediction references, matched ranking controls and an architectural field reference provide context. Seven research questions address noise, PMU loss, topology, prediction/explanation change, agreement, proximity and sensitivity. Their full unchanged wording is in [research_questions.md](docs/research_questions.md).

The completed 2 December 2026 full run is the sole numerical source. It produced 21,000 mask records for 100 preselected held-out scenarios. The separate numerical reconstruction audit passed 96/96 checks. All primary excess-loss effects were positive, but H4 was unsupported, topology exposure groups were underpowered, clean MLP accuracy exceeded GATv2, and explanation stability did not establish overall explanation quality. Read the [bounded findings](docs/findings.md) and [methods](docs/methods.md).

## Reproduce

Open notebooks/thesis_experiments.ipynb on Kaggle, enable Internet, keep full scale and run all on CPU. Start with notebooks/thesis_experiments.smoke.ipynb for a reduced development check. Remote Dataset backup is optional and disabled in these public reproduction copies; no token is required unless you explicitly enable that service. Full execution takes several hours. Results from smoke are not paper evidence.

For local use on macOS/Linux, create an isolated Python 3.12+ environment, run `python -m pip install -e .`, then `python scripts/run_pipeline.py --scale smoke --output runs/smoke/thesis_results`. Choose full deliberately to execute the full experiment. The observed Kaggle stack used Python 3.13.18, torch 2.11.0+cpu and PyG 2.6.1; the complete observed record is in [kaggle_environment.json](provenance/kaggle_environment.json). Portable dependencies are not a complete numerical-reproduction lock; other environments may change individual results.

## Results and checks

- [Original result archive](results/thesis_results.original.zip): immutable ZIP with caches, source snapshots, tables and figures.
- [Tables](results/full_run/tables/) and [figures](results/full_run/figures/): convenient views of the completed run, with disclosed presentation corrections.
- [Executed presentation derivative](notebooks/executed/thesis_experiments.kaggle.reviewed.ipynb): original numerical outputs retained; not re-executed.
- [Original hashes and derivative policy](provenance/original_run.json), [scientific audit](provenance/scientific_audit.json) and [reproduction notes](docs/reproducibility.md).

Run `python scripts/verify_repository.py` without training to verify package integrity. Run `python -m pytest tests -q` for the implementation suite. Both are different from independently repeating the full experiment.

## Layout

`src/thesis/` contains the complete implementation; `feeders/ieee123/` retains original EPRI inputs/license/source manifest; `notebooks/` contains standalone copies; `results/` contains the original archive and numerical views; `provenance/` records identity and checks; `docs/` explains the design, questions and limits.

## License and citation

Software: [MIT](LICENSE). Generated results/figures: [CC BY 4.0](LICENSE-DATA.md). Third-party EPRI files retain their original license. No third-party literature PDFs, student submission files or credentials are included. Cite this software/results version using [CITATION.cff](CITATION.cff). The DOI resolves to the published version. Both unauthenticated public ZIP downloads match SHA-256 `46d08a540bd6e53361921751477c3e21193a45feca7d601fdcb6d7f0ad83265d`; see [publication verification](provenance/release_publication.json). The frozen v1.0.0 archive was prepared immediately before DOI registration and retains its packaging-time reserved-DOI wording. Its release tag and ZIP have not been replaced. Target journal fit does not imply acceptance.
