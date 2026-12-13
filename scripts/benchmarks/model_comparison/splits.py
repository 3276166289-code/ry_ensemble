"""Dataset loading and deterministic ID/OOD split construction for model comparison."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from scripts._shared.io import sha256


@dataclass(frozen=True)
class TaskData:
    task_id: str
    data_path: Path
    data_sha256: str
    ids: np.ndarray
    x_numeric: pd.DataFrame
    x_text: pd.DataFrame | None
    y: np.ndarray


def load_task_data(task_cfg: dict[str, Any]) -> TaskData:
    """Load and validate numeric, optional text, ID, and target arrays from one task config."""
    task_id = str(task_cfg["task_id"])
    data_path = Path(task_cfg["data_path"]).resolve()
    id_col = str(task_cfg["id_column"])
    target_col = str(task_cfg["target_column"])
    feature_cols = [str(col) for col in task_cfg["feature_columns"]]
    text_cols = [str(col) for col in task_cfg.get("text_columns", [])]

    if not feature_cols or len(set(feature_cols)) != len(feature_cols):
        raise ValueError(f"{task_id}: feature_columns must be non-empty and unique")
    if id_col in feature_cols or target_col in feature_cols:
        raise ValueError(f"{task_id}: ID and target columns cannot be in feature_columns")
    if set(text_cols).intersection(feature_cols):
        raise ValueError(f"{task_id}: text_columns cannot overlap numeric feature_columns")

    frame = pd.read_csv(data_path, dtype={id_col: str})
    required = {id_col, target_col, *feature_cols, *text_cols}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"{task_id}: input CSV is missing columns: {missing}")
    if frame.empty or frame[id_col].isna().any() or frame[id_col].astype(str).str.strip().eq("").any():
        raise ValueError(f"{task_id}: sample IDs must be non-empty")
    if frame[id_col].duplicated().any():
        raise ValueError(f"{task_id}: sample IDs must be unique")

    x_numeric = frame.loc[:, feature_cols].apply(pd.to_numeric, errors="raise")
    y = pd.to_numeric(frame[target_col], errors="raise").to_numpy(dtype=float)
    if not np.isfinite(np.column_stack([x_numeric.to_numpy(dtype=float), y])).all():
        raise ValueError(f"{task_id}: numeric features and target must be finite")

    x_text: pd.DataFrame | None = None
    if text_cols:
        x_text = frame.loc[:, text_cols].copy()
        for col in text_cols:
            if x_text[col].isna().any() or not x_text[col].map(
                lambda val: isinstance(val, str) and bool(val.strip())
            ).all():
                raise ValueError(f"{task_id}: text column '{col}' must contain non-empty strings")

    return TaskData(
        task_id=task_id,
        data_path=data_path,
        data_sha256=sha256(data_path),
        ids=frame[id_col].astype(str).to_numpy(),
        x_numeric=x_numeric.reset_index(drop=True),
        x_text=None if x_text is None else x_text.reset_index(drop=True),
        y=y,
    )


def build_splits(
    x_numeric: pd.DataFrame,
    y: np.ndarray,
    *,
    seed: int,
    test_fraction: float = 0.20,
    extreme_tail_fraction: float = 0.10,
    cluster_count: int = 5,
    requested_splits: tuple[str, ...] | None = None,
    zero_tail: str = "rank_all",
    groups: np.ndarray | None = None,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Build deterministic disjoint ID and OOD train/test index pairs.

    ``zero_tail`` selects how the low/high tail thresholds are ranked:

    * ``"rank_all"`` (default, historical behaviour) ranks every row, so a large block of
      ties at the bottom -- the zero block of a zero-inflated target -- can swallow both the
      20 % and the 10 % percentile and make the two tail splits the same experiment;
    * ``"nonzero"`` ranks only rows whose target is nonzero, which keeps the low tail inside
      the nonzero population. The zero block then only enters splits whose train rule already
      includes it, and it never defines a percentile.

    ``groups`` (optional) supplies a group label per row, for example a reduced formula. When
    given, an extra ``OOD_group_holdout`` split is available: whole groups with at least two
    members are held out, so no group label appears in both train and test. The historical
    ``LOCO_cluster`` split is kept unchanged; it is not a substitute for group holdout because
    a five-cluster split can leave a test set of a dozen rows.
    """
    n_rows = len(y)
    all_idx = np.arange(n_rows, dtype=int)
    random_train, random_test = train_test_split(
        all_idx, test_size=test_fraction, random_state=seed, shuffle=True
    )

    if zero_tail not in {"rank_all", "nonzero"}:
        raise ValueError(f"zero_tail must be 'rank_all' or 'nonzero', got {zero_tail!r}")
    eligible = np.ones(n_rows, dtype=bool) if zero_tail == "rank_all" else y != 0.0
    if int(eligible.sum()) < 4:
        raise ValueError(
            f"zero_tail='{zero_tail}' leaves {int(eligible.sum())} eligible rows; need >=4"
        )
    order = np.argsort(y, kind="stable")
    order = order[eligible[order]]

    tail_20 = max(2, len(random_test))
    low_threshold_20 = y[order[min(tail_20, order.size) - 1]]
    high_threshold_20 = y[order[max(0, order.size - tail_20)]]
    low_20 = np.flatnonzero(eligible & (y <= low_threshold_20))
    high_20 = np.flatnonzero(eligible & (y >= high_threshold_20))

    tail_10 = max(2, round(n_rows * extreme_tail_fraction))
    low_threshold_10 = y[order[min(tail_10, order.size) - 1]]
    high_threshold_10 = y[order[max(0, order.size - tail_10)]]
    low_10 = np.flatnonzero(eligible & (y <= low_threshold_10))
    high_10 = np.flatnonzero(eligible & (y >= high_threshold_10))

    candidates: dict[str, Callable[[], tuple[np.ndarray, np.ndarray]]] = {
        "ID_random_holdout": lambda: (np.sort(random_train), np.sort(random_test)),
        "OOD_low_to_high": lambda: (
            np.flatnonzero(eligible & (y < high_threshold_20)), np.sort(high_20)
        ),
        "OOD_high_to_low": lambda: (np.flatnonzero(y > low_threshold_20), np.sort(low_20)),
        "OOD_low_to_high_10pct": lambda: (
            np.flatnonzero(eligible & (y < high_threshold_10)), np.sort(high_10)
        ),
        "OOD_high_to_low_10pct": lambda: (
            np.flatnonzero(y > low_threshold_10), np.sort(low_10)
        ),
        "LOCO_cluster": lambda: _cluster_holdout(
            x_numeric, seed=seed, cluster_count=cluster_count
        ),
    }
    if groups is not None:
        candidates["OOD_group_holdout"] = lambda: _group_holdout(
            groups, seed=seed, test_fraction=test_fraction
        )

    selected = list(candidates) if requested_splits is None else list(requested_splits)
    splits: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for split_name in selected:
        if split_name not in candidates:
            if split_name == "OOD_group_holdout":
                raise ValueError("OOD_group_holdout requires a groups array")
            raise ValueError(f"Unknown split name: {split_name}")
        train_idx, test_idx = candidates[split_name]()
        if set(train_idx).intersection(test_idx):
            raise ValueError(f"Split '{split_name}' has overlapping train and test indices")
        if len(train_idx) < 10 or len(test_idx) < 2:
            raise ValueError(
                f"Split '{split_name}' requires >=10 train and >=2 test rows "
                f"(got {len(train_idx)}/{len(test_idx)})"
            )
        splits[split_name] = (train_idx, test_idx)
    return splits


def _group_holdout(
    groups: np.ndarray, *, seed: int, test_fraction: float
) -> tuple[np.ndarray, np.ndarray]:
    """Hold out whole groups that have at least two members; singles stay in train."""
    labels = np.asarray(groups).astype(str)
    if labels.shape[0] == 0:
        raise ValueError("groups must not be empty")
    _, inverse, counts = np.unique(labels, return_inverse=True, return_counts=True)
    shared = np.flatnonzero(counts >= 2)
    if shared.size < 2:
        raise ValueError("group holdout needs >=2 groups with >=2 members each")
    random_state = np.random.default_rng(seed)
    target_test = max(2, round(test_fraction * labels.size))
    chosen: list[int] = []
    taken = 0
    for group_id in random_state.permutation(shared):
        if taken >= target_test:
            break
        chosen.append(group_id)
        taken += counts[group_id]
    held_out = np.isin(inverse, chosen)
    train = np.flatnonzero(~held_out)
    test = np.flatnonzero(held_out)
    if set(labels[train]).intersection(labels[test]):
        raise ValueError("group holdout leaked a shared group label across train and test")
    return np.sort(train), np.sort(test)


def _cluster_holdout(
    x_numeric: pd.DataFrame, *, seed: int, cluster_count: int
) -> tuple[np.ndarray, np.ndarray]:
    scaled = StandardScaler().fit_transform(x_numeric.to_numpy(dtype=float))
    k = min(cluster_count, max(2, len(x_numeric) // 10))
    labels = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(scaled)
    valid_clusters = [
        cid for cid in sorted(np.unique(labels))
        if int((labels == cid).sum()) >= 2 and int((labels != cid).sum()) >= 10
    ]
    if not valid_clusters:
        raise ValueError("Unable to form a valid LOCO cluster split with >=10 train and >=2 test")
    chosen = valid_clusters[seed % len(valid_clusters)]
    return np.flatnonzero(labels != chosen), np.flatnonzero(labels == chosen)
