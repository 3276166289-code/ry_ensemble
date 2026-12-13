# Ry-Calibrated Ensemble — core code

Code accompanying **"…"** (npj Computational Materials, under review).

`Ry` is a Wasserstein-based descriptor of *how far the test distribution has
shifted* away from a random split: `Ry = Wy / Wy_random`, where `Wy` is the
optimal-transport distance between the predicted and true target distributions
and `Wy_random` is the same quantity for a random train/test split. `Ry ≈ 1`
means the split is ordinary; `Ry ≫ 1` means the test set sits outside the
training regime. The method uses this single scalar to (i) re-weight ensemble
members and (ii) isotonically recalibrate the predicted bias level
(`μ_corr = μ + b̂(Ry)`).

## What is here

| Path | What it does |
|---|---|
| `src/wax/ot.py` | Optimal-transport solver (`solve_transport`) — the `Wy` computation |
| `scripts/analysis/severity.py` | `Wy`, `Wx`, and `Ry = Wy / Wy_random` for each split protocol |
| `src/model/ry_ensemble.py` | `RyWeightedEnsembleRegressor`: Ry-weighted blending + isotonic bias calibration + severity-scaled spread |
| `src/model/{base,pipeline,numeric}.py` | Model interface, factory, and the sklearn/xgboost/lightgbm base learners |
| `scripts/benchmarks/model_comparison/splits.py` | The six split protocols (ID random holdout, high→low, low→high, 10% tails, LOCO cluster) and `TaskData` loading |
| `scripts/benchmarks/model_comparison/runner.py` | Benchmark driver: task × model grid → per-split predictions and metrics |
| `scripts/benchmarks/model_comparison/evaluate.py` | MAE / R², paired comparisons, cross-task aggregation |
| `scripts/benchmarks/model_comparison/plot.py` | Benchmark figures |
| `configs/paper.yaml` | Task order, method order, baseline, per-task labels used for the paper tables |
| `configs/benchmarks/model_comparison/*.yaml` | Task list and the base-model / Ry-ensemble model grid |

## Reading order

1. `scripts/analysis/severity.py` — how `Ry` is defined for a split.
2. `src/wax/ot.py` — what `Wy` actually is (Sinkhorn / exact OT between predicted and true target samples).
3. `src/model/ry_ensemble.py` — how `Ry` enters the ensemble: member weights, then isotonic bias calibration.
4. `scripts/benchmarks/model_comparison/splits.py` → `runner.py` — the protocols and how the numbers in the tables are produced.

## Not included

Datasets, prepared feature tables, pretrained models, and experiment outputs are
kept out of this repository (see `.gitignore`). The full pipeline runs on
Matbench task CSVs and a private Ti-UTS dataset that cannot be redistributed.
Baseline models unrelated to the paper (TabPFN, LLM-Prop, few-shot) and the
WaX analyses not used for `Ry` (shift-response, subspaces) are omitted as well.

## Environment

Python 3.10; `numpy scipy pandas scikit-learn joblib threadpoolctl pyyaml
matplotlib` plus `torch` and `POT` (imported as `ot`) for the transport solver,
and `xgboost` / `lightgbm` for those base learners. Run scripts from the
repository root with `PYTHONPATH=.:./src`.

```
PYTHONPATH='.;./src' py -3.10 -m scripts.benchmarks.model_comparison.runner --help
```

## Provenance

Extracted unchanged (apart from removing the exports of omitted modules) from
the manuscript's private codebase on 2026-12-13. All code here is the author's.
