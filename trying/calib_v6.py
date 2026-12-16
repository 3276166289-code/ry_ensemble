"""V6 batch regression with training-only shift simulations.

Reproduction environment: Python 3.10, numpy 2.2.6, scipy 1.15.3, scikit-learn 1.7.2.
Use finite numerical arrays with identical feature order and at least 32 training rows.
    state = fit_v6(X_train, y_train, seed=44)
    predictions, diagnostics = apply_v6(state, X_batch)
Or call predict_v6(X_train, X_batch, y_train, seed=44).
The offset is shared by a batch. Preserve batch boundaries for reproducibility.
"""

import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def _forest(x, y, seed, trees):
    model = ExtraTreesRegressor(
        n_estimators=trees, max_features=0.35, bootstrap=True, random_state=seed
    ).fit(x, y)
    held = np.full((trees, len(y)), np.nan)
    for i, (tree, sample) in enumerate(
        zip(model.estimators_, model.estimators_samples_)
    ):
        mask = np.bincount(sample, minlength=len(y)) == 0
        if mask.any():
            held[i, mask] = tree.predict(x[mask])
    if np.isnan(held).all(axis=0).any():
        raise RuntimeError("Insufficient out-of-bag votes")
    mean, med = np.nanmean(held, axis=0), np.nanmedian(held, axis=0)
    # Exact L1 convex stack: weighted median of intersection points.
    diff = med - mean
    idx = np.flatnonzero(diff)
    w = 0.0
    if len(idx):
        ratios = (y[idx] - mean[idx]) / diff[idx]
        order = ratios.argsort()
        mass = np.cumsum(abs(diff[idx][order]))
        w = float(np.clip(ratios[order[mass.searchsorted(mass[-1] / 2)]], 0, 1))
    return model, mean, w


def _predict(fit, batch):
    model, ref, w = fit
    trees = np.stack([t.predict(batch) for t in model.estimators_])
    mean = trees.mean(axis=0)
    base = mean + w * (np.median(trees, axis=0) - mean)
    r = np.sort(ref)
    shift = (r.searchsorted(mean) + r.searchsorted(mean, "right")).mean() / (
        2 * len(r)
    ) - 0.5
    return mean, base, float(shift)


def _auc(x, batch, seed):
    # Canonical order makes CV folds invariant to the input batch permutation.
    batch = batch[np.lexsort(batch.T)]
    z = np.vstack([x, batch])
    labels = np.r_[np.zeros(len(x)), np.ones(len(batch))]
    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            solver="liblinear",
            class_weight="balanced",
            random_state=seed,
            max_iter=1000,
        ),
    )
    cv = StratifiedKFold(4, shuffle=True, random_state=seed)
    prob = cross_val_predict(clf, z, labels, cv=cv, method="predict_proba")[:, 1]
    return float(roc_auc_score(labels, prob))


def _fit_proposal(x_train, y_train, seed=44):
    """Fit both directions before seeing any target batch."""
    x = np.asarray(x_train, float).copy()
    y = np.asarray(y_train, float).reshape(-1)
    if x.ndim != 2 or not x.shape[1] or len(x) != len(y) or len(y) < 32:
        raise ValueError("Need at least 32 paired training samples")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Nonfinite training data")
    fit = _forest(x, y, seed, 128)
    tails = {}
    for sign in (-1, 1):
        score = sign * y
        hold = score > np.quantile(score, 0.85)
        if hold.sum() < 4 or np.ptp(y[~hold]) == 0:
            continue
        inner = _forest(x[~hold], y[~hold], seed, 64)
        _, pred, shift = _predict(inner, x[hold])
        if sign * shift <= 0:
            continue
        tails[sign] = dict(
            offset=float(np.median(y[hold] - pred)),
            rank_shift=shift,
            auc=_auc(x[~hold], x[hold], seed),
            n=int(hold.sum()),
        )
    return x, fit, tails, seed


def _propose(state, x_batch):
    """Return predictions, diagnostics and ablations, without test labels."""
    x, fit, tails, seed = state
    b = np.asarray(x_batch, float)
    if (
        b.ndim != 2
        or not len(b)
        or b.shape[1] != x.shape[1]
        or not np.isfinite(b).all()
    ):
        raise ValueError("Expected a finite nonempty batch with matching columns")
    _, base, shift = _predict(fit, b)
    tail = tails.get(int(np.sign(shift)))
    # Three null standard errors of the normalized Mann-Whitney statistic.
    noise = 3 * np.sqrt((len(x) + len(b) + 1) / (12 * len(x) * len(b)))
    offset = 0.0
    if tail and len(b) >= 4 and abs(shift) > noise:
        strength = np.clip(
            (abs(shift) - noise) / max(noise, abs(tail["rank_shift"]) - noise), 0.0, 1.0
        )
        raw = float(strength * tail["offset"])
        auc = _auc(x, b, seed)
        # Reject near-perfect feature separation beyond the simulated tail.
        if auc < (1 + tail["auc"]) / 2:
            offset = raw
    return base, offset


FRACTIONS = np.array([0.0, 0.25, 0.5, 0.75, 1.0])


def _scale(y):
    q = np.quantile(y, [0.1, 0.9])
    return float(q[1] - q[0]) or float(np.std(y)) or 1.0


def _proxy(x, y, seed):
    # Use the same small forest for both inner and query descriptors.
    return ExtraTreesRegressor(
        n_estimators=24, max_features="sqrt", random_state=seed, n_jobs=1
    ).fit(x, y)


def _describe(model, y, batch):
    votes = np.stack([t.predict(batch) for t in model.estimators_])
    ref = np.sort(y)
    ranks = (ref.searchsorted(votes) + ref.searchsorted(votes, "right")) / (2 * len(y))
    center = np.median(votes, axis=0)
    # Signed vote location, mass near each edge, disagreement and batch spread.
    f = [
        ranks.mean(),
        (ranks < 0.1).mean(),
        (ranks > 0.9).mean(),
        np.std(ranks, axis=0).mean(),
        np.std(ranks.mean(axis=0)),
    ]
    return np.array(f), center


def _folds(x, y, seed):
    ids = np.arange(len(y))
    rng = np.random.default_rng(seed)
    order = np.lexsort((rng.random(len(y)), y))
    for i, te in enumerate(np.array_split(order, 10)):
        yield f"D{i + 1:02d}", np.setdiff1d(ids, te), np.sort(te)
    tr, te = train_test_split(ids, test_size=0.1, random_state=seed)
    yield "Random10", np.sort(tr), np.sort(te)
    z = StandardScaler().fit_transform(x)
    labels = KMeans(
        n_clusters=min(5, len(np.unique(z, axis=0))), n_init=3, random_state=seed
    ).fit_predict(z)
    valid = [c for c in np.unique(labels) if 4 <= (labels == c).sum() <= len(x) - 10]
    if valid:
        c = valid[seed % len(valid)]
        yield "Cluster", ids[labels != c], ids[labels == c]


def fit_risk(x, y, seed):
    x = np.asarray(x, float)
    y = np.asarray(y, float).reshape(-1)
    records = []
    for label, tr, te in _folds(x, y, seed):
        model = _proxy(x[tr], y[tr], seed)
        f, center = _describe(model, y[tr], x[te])
        records.append((label, f, (y[te] - center) / _scale(y[tr])))
    return _proxy(x, y, seed), y.copy(), records


def choose(risk, batch, proposal):
    """Use prediction features only. Inner outcomes score candidate translations."""
    model, y, records = risk
    if proposal == 0 or len(batch) < 4:
        return 0.0, dict(fraction=0.0, expected_gain=0.0, neighbors=[])
    query, _ = _describe(model, y, batch)
    features = np.stack([r[1] for r in records])
    # Fixed scales in rank units. The two boundary probabilities are most
    # informative for distinguishing moderate and extreme shifts.
    dist = np.linalg.norm((features - query) / [0.15, 0.10, 0.10, 0.12, 0.12], axis=1)
    closest = dist.argsort()[:4]
    weight = 1 / (dist[closest] ** 2 + 0.05**2)
    weight /= weight.sum()
    actions = FRACTIONS * proposal / _scale(y)
    improvements = []
    for i in closest:
        err = records[i][2]
        losses = np.abs(err[:, None] - actions).mean(axis=0)
        improvements.append((losses[0] - losses) / max(losses[0], 1e-8))
    gains = np.stack(improvements)
    mean = weight @ gains
    spread = np.sqrt(weight @ ((gains - mean) ** 2))
    # Be conservative when otherwise similar validation scenarios disagree.
    score = mean - 0.5 * spread
    j = int(score.argmax())
    return float(proposal * FRACTIONS[j]), dict(
        fraction=float(FRACTIONS[j]),
        expected_gain=float(mean[j]),
        scores=score.tolist(),
        neighbors=[(records[i][0], float(w)) for i, w in zip(closest, weight)],
    )


def fit_v6(x_train, y_train, seed=44):
    state = _fit_proposal(x_train, y_train, seed)
    return state, fit_risk(x_train, y_train, seed)


def apply_v6(state, x_batch):
    forest, risk = state
    batch = np.asarray(x_batch, float)
    base, proposal = _propose(forest, batch)
    offset, diag = choose(risk, batch, proposal)
    return base + offset, dict(diag, offset=offset, proposal=proposal)


def predict_v6(x_train, x_batch, y_train, seed=44):
    return apply_v6(fit_v6(x_train, y_train, seed), x_batch)
