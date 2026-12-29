import json
import platform
import time

import joblib
import matplotlib

if __name__ == "__main__":
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold, cross_val_predict,
                                     cross_val_score, train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from data import MODEL_DIR, RESULT_DIR, SEED, load, preprocess, split_xy
from eda import BLUE, GRAY, INK, ORANGE

personal_cols = ["SEX", "MARRIAGE", "AGE"]
CV = StratifiedKFold(5, shuffle=True, random_state=SEED)

MODELS = {
    "Logistic Regression": (
        LogisticRegression(max_iter=3000),
        {"C": [0.01, 0.1, 1, 10], "class_weight": [None, "balanced"]}),
    "KNN": (
        KNeighborsClassifier(),
        {"n_neighbors": [15, 51, 101], "weights": ["uniform", "distance"]}),
    "Decision Tree": (
        DecisionTreeClassifier(random_state=SEED),
        {"max_depth": [4, 6, 8, 12], "min_samples_leaf": [20, 50, 100]}),
    "Random Forest": (
        RandomForestClassifier(n_estimators=300, random_state=SEED),
        {"max_depth": [8, 12, None], "min_samples_leaf": [5, 20]}),
    "Gradient Boosting": (
        HistGradientBoostingClassifier(random_state=SEED),
        {"learning_rate": [0.03, 0.1], "max_leaf_nodes": [7, 15, 31],
         "max_iter": [100, 300]}),
}
COLORS = dict(zip(MODELS, [BLUE, ORANGE, "#00b894", "#f2a600", "#ee7fac"]))


def build_model(name, x):
    return Pipeline([("prep", preprocess(x)), ("model", MODELS[name][0])])


def find_cutoff(y, prob):
    p, r, t = precision_recall_curve(y, prob)
    f1 = 2 * p * r / np.maximum(p + r, 1e-12)
    return float(t[f1[:-1].argmax()])


def scores(y, prob, threshold):
    pred = (prob >= threshold).astype(int)
    # pr_auc баганад Average Precision хадгалсан.
    return {"roc_auc": roc_auc_score(y, prob), "pr_auc": average_precision_score(y, prob),
            "accuracy": accuracy_score(y, pred),
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred), "f1": f1_score(y, pred)}


def auc_interval(y, prob, n=1000):
    rng = np.random.default_rng(SEED)
    y, prob = np.asarray(y), np.asarray(prob)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        vals.append(roc_auc_score(y[i], prob[i]))
    return [float(v) for v in np.percentile(vals, [2.5, 97.5])]


def plot_roc(y, probs, table):
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    for name, prob in probs.items():
        fpr, tpr, _ = roc_curve(y, prob)
        ax.plot(fpr, tpr, lw=2, color=COLORS[name], label=f"{name} ({table.loc[name, 'roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], color=GRAY, lw=1, ls="--", label="Санамсаргүй таамаг (0.500)")
    ax.set(xlabel="Худал эерэгийн хувь (FPR)", ylabel="Үнэн эерэгийн хувь (TPR)",
           xlim=(0, 1), ylim=(0, 1.01))
    ax.legend(frameon=False, loc="lower right", fontsize=8.5, title="Тестийн ROC-AUC")
    return fig


def plot_matrix(cm):
    from matplotlib.colors import LinearSegmentedColormap
    fig, ax = plt.subplots(figsize=(3.9, 3.4))
    ax.imshow(cm, cmap=LinearSegmentedColormap.from_list("b", ["#eaf3fe", "#1757ac"]))
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i][j]:,}", ha="center", va="center", fontsize=14,
                    color="white" if cm[i][j] > np.max(cm) / 2 else INK)
    names = ["Төлсөн", "Зогсоосон"]
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=names, yticklabels=names,
           xlabel="Таамагласан", ylabel="Бодит")
    ax.spines[:].set_visible(False)
    return fig


def plot_features(imp):
    p = imp.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.barh(p.feature, p.importance, xerr=p["std"], color=BLUE, height=0.65,
            error_kw={"ecolor": GRAY, "lw": 1})
    ax.set_xlabel("Баганыг холиход ROC-AUC буурсан хэмжээ")
    return fig


def main():
    RESULT_DIR.mkdir(exist_ok=True)
    MODEL_DIR.mkdir(exist_ok=True)
    x, y = split_xy(load())
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, stratify=y, random_state=SEED)
    print(f"Сургалт {len(x_train)}, тест {len(x_test)}, шинж чанар {x.shape[1]}")

    rows, trained, probs, cutoffs = [], {}, {}, {}
    for name, (_, grid) in MODELS.items():
        t0 = time.time()
        search = GridSearchCV(build_model(name, x_train), {f"model__{k}": v for k, v in grid.items()},
                              scoring="roc_auc", cv=CV, n_jobs=-1).fit(x_train, y_train)
        best = search.best_estimator_
        oof = cross_val_predict(best, x_train, y_train, cv=CV, method="predict_proba", n_jobs=-1)[:, 1]
        cutoffs[name] = find_cutoff(y_train, oof)
        trained[name], probs[name] = best, best.predict_proba(x_test)[:, 1]
        rows.append({"model": name, "cv_auc": search.best_score_,
                     "cv_auc_std": search.cv_results_["std_test_score"][search.best_index_],
                     **scores(y_test, probs[name], cutoffs[name]),
                     "threshold": cutoffs[name],
                     "params": json.dumps({k[7:]: v for k, v in search.best_params_.items()}),
                     "seconds": round(time.time() - t0, 1)})
        print(f"{name:20s} CV AUC={rows[-1]['cv_auc']:.4f}  тест AUC={rows[-1]['roc_auc']:.4f} "
              f"F1={rows[-1]['f1']:.3f}  {rows[-1]['params']}", flush=True)

    table = pd.DataFrame(rows).set_index("model")
    table.round(6).to_csv(RESULT_DIR / "model_comparison.csv")

    winner = table.cv_auc.idxmax()
    model, prob, thr = trained[winner], probs[winner], cutoffs[winner]
    cm = confusion_matrix(y_test, prob >= thr).tolist()

    x_reduced = x_train.drop(columns=personal_cols)
    reduced = Pipeline([("prep", preprocess(x_reduced)), ("model", model.named_steps["model"])])
    reduced_cv = cross_val_score(reduced, x_reduced, y_train, cv=CV, scoring="roc_auc", n_jobs=-1)

    summary = {
        "winner": winner, "threshold": thr, "n_train": len(x_train), "n_test": len(x_test),
        "n_features": x.shape[1], "test_defaults": int(y_test.sum()),
        "majority_accuracy": float((y_test == 0).mean()),
        "test": {k: float(table.loc[winner, k]) for k in
                 ["roc_auc", "pr_auc", "accuracy", "precision", "recall", "f1"]},
        "test_at_0.5": {k: float(v) for k, v in scores(y_test, prob, 0.5).items()},
        "auc_ci95": auc_interval(y_test, prob), "confusion_matrix": cm,
        "cv_auc_without_sensitive": float(reduced_cv.mean()),
        "environment": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                        "pandas": pd.__version__},
    }
    (RESULT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                             encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    joblib.dump({"name": winner, "pipeline": model, "threshold": thr}, MODEL_DIR / "best_model.joblib")
    x_test.assign(default=y_test).sample(200, random_state=SEED).to_csv(
        RESULT_DIR / "test_customers.csv", index=False)

    r = permutation_importance(model, x_test, y_test, scoring="roc_auc", n_repeats=10,
                               random_state=SEED, n_jobs=-1)
    imp = pd.DataFrame({"feature": x_test.columns, "importance": r.importances_mean,
                        "std": r.importances_std}).sort_values("importance", ascending=False)
    imp.round(5).to_csv(RESULT_DIR / "feature_importance.csv", index=False)

    plot_roc(y_test, probs, table).savefig(RESULT_DIR / "fig4_roc_curves.png")
    plot_matrix(cm).savefig(RESULT_DIR / "fig5_confusion_matrix.png")
    plot_features(imp).savefig(RESULT_DIR / "fig6_feature_importance.png")


if __name__ == "__main__":
    main()
