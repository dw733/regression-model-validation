"""Rebuild paired outer residuals and descriptive predictor correlations."""

import numpy as np, json
from sklearn.datasets import load_diabetes
from sklearn.model_selection import KFold
from experiment import candidate, ROOT, SEEDS


def run():
    x, y = load_diabetes(return_X_y=True, as_frame=True, scaled=False)
    ledger = json.loads((ROOT / "results/experiment.json").read_text())["ledger"]
    out = {}
    for name in ["Linear regression", "Ridge", "Polynomial + Ridge"]:
        details = []
        for seed in SEEDS:
            for fold, (a, b) in enumerate(
                KFold(5, shuffle=True, random_state=seed).split(x), 1
            ):
                reg = candidate(
                    name, KFold(3, shuffle=True, random_state=seed + fold)
                ).fit(x.iloc[a], y.iloc[a])
                estimate = reg.predict(x.iloc[b])
                errors = y.iloc[b].to_numpy() - estimate
                row = next(
                    r
                    for r in ledger
                    if (r["seed"], r["fold"], r["model"]) == (seed, fold, name)
                )
                if not np.isclose(np.mean(errors**2) ** 0.5, row["rmse"]):
                    raise ValueError("Ledger differs")
                details.append(
                    dict(
                        seed=seed,
                        fold=fold,
                        rmse=round(row["rmse"], 2),
                        alpha=row["alpha"],
                        points=(
                            np.stack([estimate, errors], axis=1).round(1).tolist()
                            if seed == SEEDS[0]
                            else []
                        ),
                    )
                )
        out[name] = details
    corr = x.corr()
    pairs = sorted(
        [(a, b, round(corr.loc[a, b], 3)) for a in x for b in x if a < b],
        key=lambda t: -abs(t[-1]),
    )
    (ROOT / "diagnostics.json").write_text(
        json.dumps(dict(models=out, correlations=pairs[:8]))
    )


if __name__ == "__main__":
    run()
