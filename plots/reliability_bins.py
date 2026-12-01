"""Proposal-pooled reliability statistics for the archived exact-26 figure."""
import numpy as np
import pandas as pd

MODEL = "native100_original26_logistic"
ENVIRONMENTS = ["Roundabout", "Town", "Bridge"]


def make_bins(data):
    records = []
    metrics = []
    for env in ENVIRONMENTS:
        group = data.loc[data.env.eq(env)]
        p = group.predicted_probability.to_numpy(dtype=np.float64)
        y = group.y_correct.to_numpy(dtype=np.int64)
        assert len(group) and np.isfinite(p).all()
        assert ((p >= 0) & (p <= 1)).all()
        assert np.isin(y, [0, 1]).all()
        edges = np.linspace(0.0, 1.0, 11)
        bins = np.clip(np.digitize(p, edges[1:-1]), 0, 9)
        ece = 0.0
        for index in range(10):
            mask = bins == index
            count = int(mask.sum())
            correct = int(y[mask].sum())
            mean = float(p[mask].mean()) if count else np.nan
            fraction = correct / count if count else np.nan
            contribution = count / len(group) * abs(mean - fraction) if count else 0.0
            ece += contribution
            records.append(dict(
                env=env, model=MODEL, bin_index=index, lower=edges[index],
                upper=edges[index + 1], includes_upper=index == 9,
                n=count, n_correct=correct, n_incorrect=count - correct,
                mean_probability=mean, fraction_correct=fraction,
                ece10_contribution=contribution,
            ))
        metrics.append(dict(
            env=env, model=MODEL, n=len(group), n_correct=int(y.sum()),
            directed_cells=len(group[["qs", "ds"]].drop_duplicates()),
            ECE10=ece, Brier=float(np.mean((p - y) ** 2)),
        ))
    return pd.DataFrame(records), pd.DataFrame(metrics)
