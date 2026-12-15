"""Ten-task, six-protocol benchmark: RF baseline vs original isotonic vs calib v2.

Run from the repository root, e.g.
    py -3.10 trying/run_five_seed.py --data-root ../代码 --seeds 44,55,66,77,88 --jobs 10

Outputs per-task CSVs under <out>/cells/ and one combined <out>/upgrade_cells.csv.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from joblib import Parallel, delayed
from sklearn.model_selection import KFold

TRY_DIR = Path(__file__).resolve().parent
ROOT = TRY_DIR.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(TRY_DIR))
from calib_v2 import calibrate_v2, fit_iso, rf  # noqa: E402
from model.ry_ensemble import _target_dispersion  # noqa: E402
from scripts.benchmarks.model_comparison.splits import build_splits  # noqa: E402

SPLITS = ["ID_random_holdout", "OOD_low_to_high", "OOD_high_to_low",
          "OOD_low_to_high_10pct", "OOD_high_to_low_10pct", "LOCO_cluster"]
FOLDS = 5


def pct(a, b):
    return 0.0 if b == 0 else 100.0 * (a - b) / b


def run_task(task_cfg, seeds, data_root, out_dir, force):
    task_id = task_cfg["task_id"]
    cell_path = out_dir / "cells" / f"{task_id}.csv"
    if cell_path.exists() and not force:
        return task_id, len(pd.read_csv(cell_path)), "skip"
    frame = pd.read_csv(data_root / task_cfg["data_path"],
                        dtype={task_cfg["id_column"]: str})
    x = frame[task_cfg["feature_columns"]].to_numpy(dtype=float)
    y = pd.to_numeric(frame[task_cfg["target_column"]]).to_numpy(dtype=float)
    rows = []
    t0 = time.time()
    for seed in seeds:
        split_map = build_splits(
            pd.DataFrame(x, columns=task_cfg["feature_columns"]), y, seed=seed,
            test_fraction=0.2, extreme_tail_fraction=0.1, cluster_count=5,
            requested_splits=tuple(SPLITS), zero_tail="nonzero",
        )
        for split, (train_idx, test_idx) in split_map.items():
            x_tr, y_tr = x[train_idx], y[train_idx]
            x_te, y_te = x[test_idx], y[test_idx]
            med = float(np.median(y_tr))
            disp = _target_dispersion(y_tr)

            mu_oof = np.empty(len(y_tr))
            for tr, held in KFold(FOLDS, shuffle=True, random_state=seed).split(x_tr):
                mu_oof[held] = rf(seed).fit(x_tr[tr], y_tr[tr]).predict(x_tr[held])
            mu_te = rf(seed).fit(x_tr, y_tr).predict(x_te)

            r_oof = (mu_oof - med) / disp
            r_te = (mu_te - med) / disp
            e_oof = y_tr - mu_oof
            mae_base = float(np.mean(np.abs(y_te - mu_te)))

            # original: unweighted L2 isotonic, lambda = 1
            iso0 = fit_iso(r_oof, e_oof)
            mae_iso = float(np.mean(np.abs(y_te - (mu_te + iso0.predict(r_te)))))

            # v2: weighted binned-median isotonic + CV lambda
            pred, info = calibrate_v2(x_tr, x_te, y_tr, mu_oof, r_oof, e_oof,
                                      r_te, mu_te, seed)
            mae_ours = float(np.mean(np.abs(y_te - pred)))

            rows.append(dict(
                task_id=task_id, seed=seed, split=split,
                n_train=len(train_idx), n_test=len(test_idx),
                mae_base=mae_base, mae_iso=mae_iso, mae_ours=mae_ours,
                delta_iso_pct=pct(mae_iso, mae_base),
                delta_ours_pct=pct(mae_ours, mae_base),
                vs_iso_pct=pct(mae_ours, mae_iso),
                lam=info["lam"], domain_auc=info["auc"],
            ))
    df = pd.DataFrame(rows)
    cell_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cell_path, index=False)
    return task_id, len(df), f"{time.time() - t0:.1f}s"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="44,55,66,77,88")
    ap.add_argument("--data-root", default=str(ROOT),
                    help="folder containing datasets/ (gitignored); default repo root")
    ap.add_argument("--out", default=str(TRY_DIR / "results"))
    ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    data_root = Path(args.data_root).resolve()
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load((ROOT / "configs/benchmarks/model_comparison/matbench_benchmark.yaml")
                         .read_text(encoding="utf-8-sig"))
    tasks = cfg["tasks"]
    seeds = [int(s) for s in args.seeds.split(",")]

    res = Parallel(n_jobs=args.jobs)(
        delayed(run_task)(t, seeds, data_root, out_dir, args.force) for t in tasks)
    for tid, n, msg in res:
        print(f"{tid:32s} cells={n:3d} {msg}", flush=True)
    df = pd.concat([pd.read_csv(out_dir / "cells" / f"{t['task_id']}.csv")
                    for t in tasks], ignore_index=True)
    df.to_csv(out_dir / "upgrade_cells.csv", index=False)
    print(f"cells {len(df)} "
          f"| v2 win {(df.mae_ours < df.mae_base).sum()} "
          f"tie {(df.mae_ours == df.mae_base).sum()} "
          f"lose {(df.mae_ours > df.mae_base).sum()} "
          f"mean {df.delta_ours_pct.mean():.2f}% median {df.delta_ours_pct.median():.2f}%")
    print(f"orig win {(df.mae_iso < df.mae_base).sum()} "
          f"mean {df.delta_iso_pct.mean():.2f}% "
          f"| v2 beats orig {(df.mae_ours < df.mae_iso).sum()}/{len(df)} "
          f"mean {df.vs_iso_pct.mean():.2f}%")


if __name__ == "__main__":
    main()
