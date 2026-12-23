"""Additional document-level uncertainty, stress and feature-ablation experiments."""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, HistGradientBoostingClassifier
from sklearn.metrics import precision_score, recall_score, f1_score, average_precision_score
from tableguard import generate_documents, amounts, make_features, choose_threshold, SEED


def fit_detectors(data):
    docs = np.random.default_rng(SEED).permutation(data.doc.unique())
    train_docs, val_docs, _ = np.split(docs, [1260, 1530])
    train, val = data.doc.isin(train_docs), data.doc.isin(val_docs)
    x = make_features(data)
    y = (data.error != "none").astype(int)
    iso = IsolationForest(n_estimators=150, contamination="auto", random_state=SEED).fit(x[train])
    boost = HistGradientBoostingClassifier(max_iter=120, max_leaf_nodes=15,
        l2_regularization=1, early_stopping=False, random_state=SEED).fit(x[train], y[train])
    raw_cols = ["qty", "price", "discount", "net", "tax", "total"]
    raw = HistGradientBoostingClassifier(max_iter=120, max_leaf_nodes=15,
        l2_regularization=1, early_stopping=False, random_state=SEED).fit(x.loc[train, raw_cols], y[train])
    def scores(frame):
        f = make_features(frame)
        return {
            "Arithmetic rules": f[["net_gap", "tax_gap", "total_gap"]].max(axis=1).to_numpy(),
            "Isolation Forest": -iso.score_samples(f),
            "Gradient boosting": boost.predict_proba(f)[:, 1],
            "Boosting raw features": raw.predict_proba(f[raw_cols])[:, 1],
        }
    vs = scores(data[val].copy())
    thresholds = {name: (0.025 if name == "Arithmetic rules" else choose_threshold(y[val], s))
                  for name, s in vs.items()}
    return scores, thresholds


def evaluate(frame, scores, thresholds, condition):
    labels = (frame.error != "none").astype(int).to_numpy()
    records = []
    for name, values in scores(frame).items():
        pred = values >= thresholds[name]
        records.append(dict(condition=condition, model=name, rows=len(frame),
            positives=int(labels.sum()), precision=precision_score(labels, pred, zero_division=0),
            recall=recall_score(labels, pred, zero_division=0), F1=f1_score(labels, pred, zero_division=0),
            AP=average_precision_score(labels, values)))
    return records


def magnitude_variant(base, magnitude):
    frame = base.copy()
    rng = np.random.default_rng(901)
    for idx, row in frame.iterrows():
        kind = row.error
        if kind not in ("net", "tax", "total"):
            continue
        net, tax, total = amounts(row.qty, row.price, row.discount)
        values = {"net": net, "tax": tax, "total": total}
        sign = rng.choice([-1, 1])
        values[kind] = round(values[kind] * (1 + sign * magnitude), 2)
        for col, value in values.items():
            frame.at[idx, col] = value
    return frame


def bootstrap_f1(frame, score_fn, thresholds, repeats=1000):
    labels = (frame.error != "none").astype(int).to_numpy()
    scores = score_fn(frame)
    counts = []
    names = list(scores)
    for name in names:
        pred = scores[name] >= thresholds[name]
        parts = pd.DataFrame({"doc": frame.doc.to_numpy(), "tp": pred & (labels == 1),
                              "fp": pred & (labels == 0), "fn": ~pred & (labels == 1)})
        counts.append(parts.groupby("doc")[["tp", "fp", "fn"]].sum().to_numpy())
    counts = np.asarray(counts, dtype=float)
    rng = np.random.default_rng(2026)
    samples = []
    for _ in range(repeats):
        indices = rng.integers(0, counts.shape[1], counts.shape[1])
        tp, fp, fn = counts[:, indices, :].sum(axis=1).T
        samples.append(2 * tp / np.maximum(2 * tp + fp + fn, 1))
    samples = np.asarray(samples)
    rows = [dict(model=name, lower=float(np.quantile(samples[:, i], .025)),
                 upper=float(np.quantile(samples[:, i], .975))) for i, name in enumerate(names)]
    a, b = names.index("Gradient boosting"), names.index("Arithmetic rules")
    delta = samples[:, a] - samples[:, b]
    rows.append(dict(model="Boosting minus rules", lower=float(np.quantile(delta, .025)),
                     upper=float(np.quantile(delta, .975))))
    return rows


def main():
    original = generate_documents(include_reference=True)
    score_fn, thresholds = fit_detectors(original)
    docs = np.random.default_rng(SEED).permutation(original.doc.unique())
    heldout = original[original.doc.isin(docs[1530:])].copy()
    pd.DataFrame(bootstrap_f1(heldout, score_fn, thresholds)).to_csv("bootstrap_f1.csv", index=False)
    labels = (heldout.error != "none").astype(int).to_numpy()
    rule = score_fn(heldout)["Arithmetic rules"] >= thresholds["Arithmetic rules"]
    reference = (heldout.qty != heldout.reference_qty).to_numpy()
    combined = rule | reference
    ref_result = pd.DataFrame([dict(method="Rules plus exact source quantity",
        precision=precision_score(labels, combined, zero_division=0),
        recall=recall_score(labels, combined, zero_division=0),
        F1=f1_score(labels, combined, zero_division=0),
        coherent_recall=float(combined[heldout.error.to_numpy() == "coherent"].mean()))])
    ref_result.to_csv("reference_results.csv", index=False)
    base = generate_documents(n_docs=600, seed=2026)
    records = []
    for magnitude in [0.0001, 0.001, 0.005, 0.02, 0.10]:
        variant = magnitude_variant(base, magnitude)
        records.extend(evaluate(variant, score_fn, thresholds, f"{magnitude:.2%}"))
    result = pd.DataFrame(records)
    result.to_csv("stress_results.csv", index=False)
    print(result.round(4).to_string(index=False))
    print(pd.read_csv("bootstrap_f1.csv").round(4).to_string(index=False))
    print(ref_result.round(4).to_string(index=False))
    ablation = pd.DataFrame(evaluate(heldout, score_fn, thresholds, "original test"))
    ablation.to_csv("ablation_results.csv", index=False)
    print(ablation.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
