# trying — MAE-oriented calibration upgrade (v2)

An independent experiment folder, on top of the original `ry_ensemble` code.
The base model is unchanged (RandomForest 100 trees, `min_samples_leaf=2`).
Only the post-hoc bias calibration is changed.

## What changed vs. the original calibration

Original (in `src/model/ry_ensemble.py`): predict `μ + δ(r)` where
`r = (μ − median) / dispersion` and `δ` is an **L2 isotonic regression** of
out-of-fold residuals `y − μ`. L2 regression estimates a conditional mean
residual.

v2 (`calib_v2.py`):

1. 5-fold out-of-fold RF gives `μ_oof`; a full RF fit gives `μ_te`.
2. Density-ratio weights from an **unlabeled** train-vs-test domain classifier
   (standardized features, logistic regression `C=0.05`, cross-fitted 5 folds):
   `w = p/(1−p) × n_train/n_test`. Weights are clipped at the 1–99% quantiles,
   then at their 90th percentile, and normalized to mean 1. Test labels are
   never used.
3. Split `r_oof` into 10 quantile bins; take the **weighted median** residual
   `y − μ` in each bin (MAE is minimized by a conditional median, not a mean),
   then fit a monotone isotonic projection on the bin centres.
4. Shrink factor `λ ∈ [0, 1]` is chosen by inner 5-fold CV on weighted OOF MAE
   (`λ = 0` falls back to the base RF). No gate.

## Files

- `calib_v2.py` — calibration functions and a small assert self-check
- `run_five_seed.py` — 10 tasks × 6 splits × 5 seeds benchmark
  (baseline RF, original λ=1 isotonic, v2)
- `make_report.py` — per-task PNGs + HTML report from `upgrade_cells.csv`
- `results/` — 5-seed (44,55,66,77,88) outputs used in the report:
  - `upgrade_cells.csv` — 300 rows, one per task × protocol × seed
  - `summary_by_split.csv`
  - `upgrade_report.html`
  - `figs/*.png` — 10 task figures

## Reproduce

From the repository root:

```bash
py -3.10 trying/calib_v2.py          # self-check
py -3.10 trying/run_five_seed.py --data-root ../代码 --seeds 44,55,66,77,88 --jobs 10
py -3.10 trying/make_report.py --dir trying/results
```

`datasets/` is gitignored, so pass `--data-root` to the local folder that
contains `datasets/` (omit it if datasets are placed at the repo root). The
run reads `configs/benchmarks/model_comparison/matbench_benchmark.yaml`,
`scripts/benchmarks/model_comparison/splits.py` and
`src/model/ry_ensemble.py` from this repository.

## Results on fresh seeds 44/55/66/77/88 (300 cells)

| comparison | cells | mean ΔMAE |
|---|---|---|
| v2 vs RF baseline | **258 lower**, 8 tie, 34 higher (86.0% lower) | **−5.39%** (median −5.13%) |
| original λ=1 vs RF | 221 lower, 79 higher | +4.33% |
| v2 vs original λ=1 | **235 / 300 lower** | −4.81% relative to original |

Per protocol (v2 vs RF baseline): ID 43/50 lower (−1.11%), low→high 48/50
(−7.20%), high→low 50/50 (−10.69%), low→high 10% 43/50 (−6.52%), high→low 10%
50/50 (−10.11%), LOCO 24/50 (+3.27%). LOCO is the remaining weak spot
(19 of the 34 worse cells).

The v2 form was selected on seeds 11/22/33 (87.2% lower, mean −5.75%); seeds
44–88 are a held-out confirmation. The original mean is inflated by tiny-MAE
`mp_gap` LOCO cells.
