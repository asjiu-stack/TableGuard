# %% 1. Generate document tables
import numpy as np
import pandas as pd
from html.parser import HTMLParser
from sklearn.ensemble import IsolationForest, HistGradientBoostingClassifier
from sklearn.metrics import (precision_score, recall_score, f1_score,
                             average_precision_score, precision_recall_curve)

SEED = 42
RATE = 0.10

def amounts(qty, price, discount):
    net = round(qty * price * (1 - discount / 100), 2)
    tax = round(net * RATE, 2)
    return net, tax, round(net + tax, 2)

def generate_documents(n_docs=1800, seed=SEED, include_reference=False):
    rng = np.random.default_rng(seed)
    rows = []
    for doc in range(n_docs):
        for line in range(int(rng.integers(4, 10))):
            qty = int(rng.integers(1, 25))
            reference_qty = qty
            price = round(float(rng.lognormal(3.5, 0.8)), 2)
            discount = int(rng.choice([0, 5, 10, 15, 20]))
            net, tax, total = amounts(qty, price, discount)
            error = "none"
            if rng.random() < 0.18:
                error = str(rng.choice(["net", "tax", "total", "coherent"],
                                       p=[0.28, 0.24, 0.28, 0.20]))
                delta = float(rng.choice([-1, 1]) * rng.uniform(0.01, 0.15))
                if error == "net":
                    net = round(max(0, net * (1 + delta)), 2)
                elif error == "tax":
                    tax = round(max(0, tax * (1 + delta)), 2)
                elif error == "total":
                    total = round(max(0, total * (1 + delta)), 2)
                else:
                    old_qty = qty
                    qty = max(1, qty + int(rng.choice([-3, -1, 1, 3])))
                    if qty == old_qty:
                        qty += 1
                    net, tax, total = amounts(qty, price, discount)
            row = (doc, line, qty, price, discount, net, tax, total, error)
            rows.append(row + (reference_qty,) if include_reference else row)
    columns = ["doc", "line", "qty", "price", "discount", "net", "tax", "total", "error"]
    return pd.DataFrame(rows, columns=columns + (["reference_qty"] if include_reference else []))

if __name__ == "__main__":
    data = generate_documents()
    print("Documents:", data.doc.nunique(), "| rows:", len(data))
    print(data.error.value_counts().to_string())

# %% 2. Parse tables and build observable features
def extract_table(html):
    class Cells(HTMLParser):
        def __init__(self):
            super().__init__()
            self.rows, self.row, self.cell = [], None, None
        def handle_starttag(self, tag, attrs):
            if tag == "tr":
                self.row = []
            elif tag in ("th", "td") and self.row is not None:
                self.cell = []
        def handle_data(self, data):
            if self.cell is not None:
                self.cell.append(data)
        def handle_endtag(self, tag):
            if tag in ("th", "td") and self.cell is not None:
                self.row.append("".join(self.cell).strip())
                self.cell = None
            elif tag == "tr" and self.row:
                self.rows.append(self.row)
                self.row = None
    parser = Cells()
    parser.feed(html)
    if not parser.rows:
        raise ValueError("No table rows found")
    table = pd.DataFrame(parser.rows[1:], columns=parser.rows[0]).apply(pd.to_numeric)
    required = {"qty", "price", "discount", "net", "tax", "total"}
    if not required.issubset(table.columns):
        raise ValueError("Missing required numeric columns")
    return table

if __name__ == "__main__":
    sample_html = data[data.doc == 0][["qty", "price", "discount", "net", "tax", "total"]].to_html(index=False)
    sample = extract_table(sample_html)
    print("Parsed sample rows:", len(sample))

def make_features(frame):
    x = frame[["qty", "price", "discount", "net", "tax", "total"]].astype(float).copy()
    expected = (x.qty * x.price * (1 - x.discount / 100)).round(2)
    x["net_gap"] = (x.net - expected).abs().round(2)
    x["tax_gap"] = (x.tax - (x.net * RATE).round(2)).abs().round(2)
    x["total_gap"] = (x.total - (x.net + x.tax).round(2)).abs().round(2)
    for col in ["net_gap", "tax_gap", "total_gap"]:
        x[col + "_relative"] = x[col] / x.total.clip(lower=1)
    for col in ["qty", "price", "total"]:
        med = frame.groupby("doc")[col].transform("median")
        x[col + "_vs_doc"] = x[col] / med.clip(lower=1)
    return x

if __name__ == "__main__":
    X = make_features(data)
    y = (data.error != "none").astype(int)
    docs = np.random.default_rng(SEED).permutation(data.doc.unique())
    train_docs, val_docs, test_docs = np.split(docs, [1260, 1530])
    train = data.doc.isin(train_docs)
    val = data.doc.isin(val_docs)
    test = data.doc.isin(test_docs)
    assert not (set(train_docs) & set(test_docs) or set(val_docs) & set(test_docs))
    print("Rows train/validation/test:", train.sum(), val.sum(), test.sum())

# %% 3. Fit and compare three detectors
def choose_threshold(labels, scores):
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    f = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-12)
    return float(thresholds[int(np.argmax(f))])

if __name__ == "__main__":
    rule_scores = X[["net_gap", "tax_gap", "total_gap"]].max(axis=1)
    iso = IsolationForest(n_estimators=150, contamination="auto", random_state=SEED)
    iso.fit(X[train])
    iso_val = -iso.score_samples(X[val])
    iso_test = -iso.score_samples(X[test])
    boost = HistGradientBoostingClassifier(max_iter=120, max_leaf_nodes=15,
                                            l2_regularization=1, early_stopping=False, random_state=SEED)
    boost.fit(X[train], y[train])
    boost_val = boost.predict_proba(X[val])[:, 1]
    boost_test = boost.predict_proba(X[test])[:, 1]
    detectors = [
        ("Arithmetic rules", rule_scores[val].to_numpy(), rule_scores[test].to_numpy(), 0.025),
        ("Isolation Forest", iso_val, iso_test, choose_threshold(y[val], iso_val)),
        ("Gradient boosting", boost_val, boost_test, choose_threshold(y[val], boost_val)),
    ]
    records = []
    for name, vs, ts, threshold in detectors:
        for split, labels, scores in [("validation", y[val], vs), ("test", y[test], ts)]:
            pred = scores >= threshold
            records.append(dict(model=name, split=split, threshold=threshold,
                                precision=precision_score(labels, pred, zero_division=0),
                                recall=recall_score(labels, pred, zero_division=0),
                                F1=f1_score(labels, pred, zero_division=0),
                                AP=average_precision_score(labels, scores)))
    results = pd.DataFrame(records)
    print(results.round(4).to_string(index=False))

# %% 4. Save results and examine error types
if __name__ == "__main__":
    results.to_csv("tableguard_results.csv", index=False)
    test_predictions = pd.DataFrame({"error": data.loc[test, "error"].to_numpy()})
    for name, _, scores, threshold in detectors:
        test_predictions[name] = (scores >= threshold).astype(int)
    print("Detection rate by actual error type:")
    print(test_predictions.groupby("error").mean().round(3).to_string())
    import matplotlib.pyplot as plt
    results[results.split == "test"].set_index("model")[["precision", "recall", "F1"]].plot.bar(
        ylim=(0, 1), title="TableGuard | held-out document test", rot=15)
    plt.tight_layout()
    plt.show()
