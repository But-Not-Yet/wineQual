"""Gaussian NB with a posterior median action on the five course development folds."""
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from develop import ARCHIVE, ROOT, wine_data


def main():
    if ROOT == ARCHIVE:
        raise SystemExit("Set WINE_RUN to a reproduction directory.")
    (ROOT / "research").mkdir(parents=True, exist_ok=True)
    X, y, ids = wine_data()
    rows = []
    for fold, (tr, va) in enumerate(KFold(5, shuffle=True, random_state=42).split(X), 1):
        model = make_pipeline(StandardScaler(), GaussianNB(var_smoothing=1e-9)).fit(X.iloc[tr], y.iloc[tr])
        proba = model.predict_proba(X.iloc[va])
        classes = model.classes_
        assert np.allclose(proba.sum(1), 1)
        frame = pd.DataFrame(proba, columns=[f"p{k}" for k in classes])
        frame = frame.assign(wine_id=ids.iloc[va].to_numpy(), fold=fold,
                             median=classes[(proba.cumsum(1)>=.5).argmax(1)],
                             mode=classes[proba.argmax(1)])
        rows.append(frame)
    pd.concat(rows).to_csv(ROOT/"research"/"nb_oof.csv", index=False)


if __name__ == "__main__":
    main()
