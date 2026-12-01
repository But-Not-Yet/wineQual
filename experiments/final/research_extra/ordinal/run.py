import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import cholesky, solve_triangular
from scipy.optimize import minimize
from scipy.spatial.distance import cdist, pdist
from scipy.special import log_ndtr, ndtr, ndtri
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

SOURCE = Path(__file__).resolve().parent
ARCHIVE = SOURCE.parents[1]
ROOT = Path(os.environ.get('WINE_RUN', ARCHIVE)).resolve()
HERE = ROOT / 'research_extra' / 'ordinal'
DESIGN = json.loads((SOURCE / 'design.json').read_text())
GRADES = np.arange(3, 9)


def interval_terms(cut, latent, y):
    edges = np.r_[-np.inf, cut, np.inf]
    low, high = edges[y] - latent, edges[y + 1] - latent
    right_tail = low > 0
    outer = log_ndtr(np.where(right_tail, -low, high))
    inner = log_ndtr(np.where(right_tail, -high, low))
    logp = outer + np.log(-np.expm1(inner - outer))
    log_density_offset = -0.5 * np.log(2 * np.pi) - logp
    density_low = np.exp(-0.5 * low**2 + log_density_offset)
    density_high = np.exp(-0.5 * high**2 + log_density_offset)
    return logp, low, high, density_low, density_high


def ordinal_predict(phi, y, phi_test):
    y = y - GRADES[0]
    cut = ndtri(np.clip(np.cumsum(np.bincount(y, minlength=6))[:-1] / len(y), 0.001, 0.999))
    size = phi.shape[1]
    initial = np.r_[np.zeros(size), cut[0], np.log(np.maximum(np.diff(cut), 0.05))]

    def unpack(theta):
        weights = theta[:size]
        gaps = np.exp(theta[size + 1:])
        cuts = theta[size] + np.r_[0, np.cumsum(gaps)]
        return weights, cuts, gaps

    def objective(theta):
        weights, cuts, gaps = unpack(theta)
        logp, _, _, a, b = interval_terms(cuts, phi @ weights, y)
        grad_weights = weights + phi.T @ (b - a)
        grad_cuts = (np.bincount(y, weights=a, minlength=7) -
                     np.bincount(y + 1, weights=b, minlength=7))[1:6] + cuts / 16
        grad_edges = np.r_[grad_cuts.sum(), np.cumsum(grad_cuts[:0:-1])[::-1] * gaps]
        value = -logp.sum() + 0.5 * (weights @ weights + cuts @ cuts / 16)
        return value, np.r_[grad_weights, grad_edges]

    opt = minimize(objective, initial, jac=True, method='L-BFGS-B',
                   bounds=[(None, None)] * (size + 1) + [(-6, 2)] * 4,
                   options={'maxiter': 500, 'ftol': 1e-11, 'gtol': 1e-6})
    if not opt.success:
        raise RuntimeError(opt.message)
    weights, cuts, _ = unpack(opt.x)
    _, low, high, a, b = interval_terms(cuts, phi @ weights, y)
    curvature = ((a - b)**2 - np.where(np.isfinite(low), low, 0) * a +
                 np.where(np.isfinite(high), high, 0) * b)
    if curvature.min() < -1e-8:
        raise RuntimeError("Unexpected negative probit curvature")
    precision = np.eye(size) + phi.T @ (np.maximum(curvature, 0)[:, None] * phi)
    factor = cholesky(precision, lower=True)
    variance = (solve_triangular(factor, phi_test.T, lower=True)**2).sum(0)
    cumulative = ndtr((cuts[None, :] - (phi_test @ weights)[:, None]) /
                      np.sqrt(1 + variance[:, None]))
    proba = np.diff(np.pad(cumulative, ((0, 0), (1, 1)), constant_values=(0, 1)), axis=1)
    np.testing.assert_allclose(proba.sum(1), 1)
    assert (proba >= 0).all()
    return proba, cuts, opt.nit


def gp_features(train, test):
    params = DESIGN['ordinal']
    rng = np.random.default_rng(params['inducing_seed'])
    inducing = train[rng.choice(len(train), params['gp_inducing'], replace=False)]
    scale = 0.5 * np.median(pdist(train))
    def kernel(a, b):
        return np.exp(-cdist(a, b, 'sqeuclidean') / (2 * scale**2))
    gram = kernel(inducing, inducing) + np.eye(len(inducing)) * 1e-8
    lower = cholesky(gram, lower=True)
    return tuple(solve_triangular(lower, kernel(x, inducing).T, lower=True).T for x in (train, test))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('kind', choices=['catboost', 'ordinal'])
    args = parser.parse_args()
    if ROOT == ARCHIVE:
        parser.error('Set WINE_RUN to a reproduction directory.')
    HERE.mkdir(parents=True, exist_ok=True)
    if args.kind == 'catboost':
        from catboost import CatBoostRegressor
    data = pd.read_csv(ROOT / 'development' / 'wines.csv', float_precision='round_trip')
    references = pd.read_csv(ROOT / 'development' / 'oof_predictions.csv')
    features = data.drop(columns=['wine_id', 'quality']).to_numpy()
    records = []
    diagnostics = []
    for seed in range(42, 47):
        for fold, (tr, va) in enumerate(KFold(5, shuffle=True, random_state=seed).split(features), 1):
            x, test_x = features[tr], features[va]
            y, test_y = data.quality.iloc[tr].to_numpy(), data.quality.iloc[va].to_numpy()
            ids = data.wine_id.iloc[va].to_numpy()
            previous = references[(references.seed == seed) & (references.fold == fold)]
            np.testing.assert_array_equal(ids, previous.wine_id.to_numpy())
            np.testing.assert_array_equal(test_y, previous.quality.to_numpy())
            common = {'seed': seed, 'fold': fold, 'wine_id': ids, 'quality': test_y}
            if args.kind == 'catboost':
                settings = DESIGN['catboost'].copy()
                losses = settings.pop('losses')
                for loss in losses:
                    model = CatBoostRegressor(loss_function=loss, allow_writing_files=False,
                                              verbose=False, **settings).fit(x, y)
                    raw = model.predict(test_x)
                    records.append(pd.DataFrame({**common, 'model': 'catboost_' + loss.lower(),
                                                  'raw': raw, 'integer': np.clip(np.rint(raw), GRADES[0], GRADES[-1]).astype(int)}))
            else:
                scaler = StandardScaler().fit(x)
                x, test_x = scaler.transform(x), scaler.transform(test_x)
                penalty = np.sqrt(DESIGN['ordinal']['linear_l2'])
                pairs = {'linear_probit': (x / penalty, test_x / penalty), 'ordinal_gp': gp_features(x, test_x)}
                for model, (phi, test_phi) in pairs.items():
                    p, cuts, nit = ordinal_predict(phi, y, test_phi)
                    med = GRADES[(p.cumsum(1) >= 0.5).argmax(1)]
                    frame = pd.DataFrame({**common, 'model': model, 'raw': p @ GRADES, 'integer': med})
                    for col, grade in enumerate(GRADES):
                        frame[f'p{grade}'] = p[:, col]
                    records.append(frame)
                    diagnostics.append({'seed': seed, 'fold': fold, 'model': model, 'cuts': cuts.tolist(),
                                        'iterations': nit})
            print(args.kind, seed, fold, flush=True)
    pd.concat(records, ignore_index=True).to_csv(HERE / f'{args.kind}_predictions.csv', index=False)
    if diagnostics:
        (HERE / 'optimizer.json').write_text(json.dumps(diagnostics, indent=2) + '\n')


if __name__ == '__main__':
    main()
