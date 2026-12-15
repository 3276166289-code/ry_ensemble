"""v2 calibration: density-ratio-weighted, binned-median isotonic bias correction.

Target: lower MAE. The original Ry calibration fits an L2 isotonic regression to
out-of-fold residuals, which estimates a conditional mean residual. MAE is
minimised by the conditional median, so v2 replaces the L2 fit with a weighted
median residual in each r bin, followed by a monotone (isotonic) projection on
the bin centres. Weights are density ratios w = p_test(x) / p_train(x) from an
unlabeled train-vs-test domain classifier, clipped at the 90th percentile.
The shrink factor lambda is chosen by inner 5-fold CV on weighted OOF MAE.
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

LAMBDAS = np.round(np.arange(0.0, 1.0001, 0.05), 2)
FOLDS = 5
NBINS = 10
WCLIP = 0.90


def rf(seed: int) -> RandomForestRegressor:
    """Base model used throughout: same as matbench_models.yaml rf."""
    return RandomForestRegressor(n_estimators=100, min_samples_leaf=2,
                                 random_state=seed, n_jobs=1)


def fit_iso(r, e, w=None) -> IsotonicRegression:
    """Original calibration form: L2 isotonic regression on r -> residual."""
    return IsotonicRegression(increasing=True, out_of_bounds="clip").fit(
        r, e, sample_weight=w)


def fit_binmed(r, e, w, nbins: int = NBINS):
    """Weighted median residual per r quantile bin + isotonic on bin centres."""
    qs = np.unique(np.quantile(r, np.linspace(0, 1, nbins + 1)))
    if len(qs) < 3:
        c = float(np.average(e, weights=w))
        return lambda rn: np.full(len(rn), c)
    idx = np.clip(np.searchsorted(qs, r, side="right") - 1, 0, len(qs) - 2)
    centers, meds, ws = [], [], []
    for b in range(len(qs) - 1):
        m = idx == b
        if m.sum() == 0:
            continue
        order = np.argsort(e[m])
        ee, ww = e[m][order], w[m][order]
        cw = np.cumsum(ww) / ww.sum()
        med = ee[np.searchsorted(cw, 0.5)]
        centers.append(np.average(r[m], weights=w[m]))
        meds.append(med)
        ws.append(ww.sum())
    iso = IsotonicRegression(increasing=True, out_of_bounds="clip").fit(
        np.asarray(centers), np.asarray(meds), sample_weight=np.asarray(ws))
    return lambda rn: iso.predict(rn)


def domain_weights(x_tr, x_te, seed: int):
    """Cross-fitted density-ratio weights for training rows + mean domain AUC."""
    n_tr, n_te = len(x_tr), len(x_te)
    all_x = StandardScaler().fit_transform(np.vstack([x_tr, x_te]))
    z_tr, z_te = all_x[:n_tr], all_x[n_tr:]
    kf = KFold(FOLDS, shuffle=True, random_state=seed)
    w = np.ones(n_tr)
    aucs = []
    for tr, held in kf.split(z_tr):
        clf = LogisticRegression(C=0.05, solver="liblinear", max_iter=2000,
                                 random_state=seed)
        clf.fit(np.vstack([z_tr[tr], z_te]),
                np.r_[np.zeros(len(tr)), np.ones(n_te)])
        p_held = clf.predict_proba(z_tr[held])[:, 1]
        p_test = clf.predict_proba(z_te)[:, 1]
        aucs.append(roc_auc_score(np.r_[np.zeros(len(held)), np.ones(n_te)],
                                  np.r_[p_held, p_test]))
        p = np.clip(p_held, 1e-4, 1 - 1e-4)
        w[held] = (p / (1 - p)) * (n_tr / n_te)
    w = np.clip(w, np.quantile(w, 0.01), np.quantile(w, 0.99))
    w = w / w.mean()
    return w, float(np.mean(aucs))


def select_lambda(r, e, w, y, mu, seed: int) -> float:
    """Inner 5-fold CV on weighted OOF MAE; lambda=0 is always a candidate."""
    kf = KFold(FOLDS, shuffle=True, random_state=seed + 1000)
    folds = []
    for tr, held in kf.split(r):
        folds.append((held, fit_binmed(r[tr], e[tr], w[tr])(r[held])))
    best_lam, best = 0.0, np.inf
    for lam in LAMBDAS:
        s = sum(float(np.sum(w[h] * np.abs(y[h] - (mu[h] + lam * bh))))
                for h, bh in folds)
        if s < best - 1e-12:
            best_lam, best = float(lam), s
    return best_lam


def calibrate_v2(x_tr, x_te, y_tr, mu_oof, r_oof, e_oof, r_te, mu_te, seed: int):
    """Return calibrated test predictions and diagnostics for one split."""
    w, auc = domain_weights(x_tr, x_te, seed)
    w = np.clip(w, 0, np.quantile(w, WCLIP))
    w = w / w.mean()
    lam = select_lambda(r_oof, e_oof, w, y_tr, mu_oof, seed)
    pred = mu_te + lam * fit_binmed(r_oof, e_oof, w)(r_te)
    return pred, dict(lam=lam, auc=auc)


def _selftest() -> None:
    rng = np.random.default_rng(0)
    r = rng.normal(size=400)
    e = 2.0 * np.sign(r) + rng.normal(scale=0.05, size=400)
    f = fit_binmed(r, e, np.ones(400), 10)
    r_te = np.linspace(-1.5, 1.5, 100)
    y_te = 2.0 * np.sign(r_te)
    assert np.mean(np.abs(y_te - f(r_te))) < 0.3, "binned median should recover the step"
    mu = np.zeros(400)
    lam = select_lambda(r, e, np.ones(400), mu + e, mu, 0)
    assert lam > 0, "lambda should be positive when bias is real"
    w, auc = domain_weights(rng.normal(size=(100, 2)), rng.normal(size=(100, 2)), 0)
    assert abs(w.mean() - 1.0) < 1e-8 and 0.0 <= auc <= 1.0
    print("calib_v2 self-check ok")


if __name__ == "__main__":
    _selftest()
