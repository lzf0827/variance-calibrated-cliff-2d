# Variance-Calibrated Cross-Paradigm 2D Modeling for Activity Cliff Prediction

This repository benchmarks 2D molecular models and split-matched ensemble weights on 30 MoleculeACE datasets, 10 strict Bemis-Murcko scaffold holdouts, and 10 independent ChEMBL 37 temporal datasets.

## Install and verify

Run the commands from the repository root with Python 3.11.

```bash
python -m pip install -r requirements.txt
python physchem_delta/tests_leakage.py
python physchem_delta/tests_temporal_leakage.py
```

Both scripts can run offline from a fresh clone after dependency installation. The first checks split isolation and model determinism on three bundled MoleculeACE datasets. The second checks the frozen ChEMBL datasets, chronological folds, and prediction invariance after test-label permutation. Two additional checks run when the original ChEMBL response cache is present under `physchem_delta/chembl_temporal_cache/raw/`. They verify the raw page digests and repeat the historical curation audit. The original benchmark used RDKit 2026.09.2 and PyTorch 2.11.0. Use the same RDKit version for exact canonical SMILES checks.

## MoleculeACE and scaffold benchmarks

```bash
python -m physchem_delta moleculeace
python -m physchem_delta moleculeace-calibration
python -m physchem_delta scaffold
```

The first command runs the 30-dataset benchmark with seeds 42 to 46. The second evaluates the nested out-of-fold OptW and PriorN calibration. The scaffold command evaluates 10 datasets with seeds 42 and 43 and checks for zero scaffold overlap between train and test.

The loader downloads the official MoleculeACE CSVs as needed from the pinned upstream revision. The [MoleculeACE and scaffold split manifest](results/moleculeace_split_manifest.json) records source digests and split sizes for all 30 datasets and the exact held-out rows for both scaffold seeds. The published summary tables are in [refine-logs](refine-logs/).

## ChEMBL 37 temporal benchmark

The frozen split trains on publications through 2020 and tests on molecules first reported from 2021 through 2025. The [temporal manifest](physchem_delta/chembl_temporal_cache/manifest.json) records target selection, CSV digests, and the fold-year pChEMBL adjustments used for TimeOptW. The 10 curated CSVs retain the explicit train and test assignments. The evaluator uses these files offline and runs seeds 42, 43, and 44.

```bash
# Run one target.
python physchem_delta/eval_chembl_temporal.py --target CHEMBL284_IC50

# Run all 10 targets and regenerate the summary from the resulting checkpoints.
python physchem_delta/eval_chembl_temporal.py
```

Preserved [benchmark summaries](results/chembl_temporal_results/) include the per-target metrics, cross-target statistics, and benchmark report. The evaluator writes new checkpoints and tables to `refine-logs/chembl_temporal_results/`.

To repeat curation from source responses, run the following in a separate checkout. The script uses the official ChEMBL REST API by default and checks that it serves ChEMBL 37. Set `CHEMBL_API_URL` to use another ChEMBL 37 REST endpoint, or set `CHEMBL_API_WRAPPER` to the path to a compatible Python wrapper if you have `uv` installed.

```bash
python physchem_delta/curate_chembl_temporal.py
```

## License

Repository code is released under the [MIT License](LICENSE). The curated ChEMBL data derive from [EMBL-EBI ChEMBL 37](https://www.ebi.ac.uk/chembldb/) and are distributed under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). See the [MoleculeACE license](https://github.com/molML/MoleculeACE/blob/7e6de0bd2968c56589c580f2a397f01c531ede26/LICENCE) for the upstream benchmark.
