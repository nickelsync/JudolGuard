"""Phase 1: split (ML-07), feature pipelines (ML-08), baseline CV (ML-09).

Main split: 80/20 stratified by label x source, seed 42. Test set is saved
and NOT evaluated here. Baseline: P-min + TF-IDF T2, six algorithms with
default params, StratifiedKFold(5) CV on train only. Per-source CV metrics
come from cross_val_predict on train (still no test peeking).
"""
from __future__ import annotations

import json
import platform as py_platform
import re
import time
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier  # noqa: F401  (kept for parity notes)
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from ml.pipeline.preprocess import preprocess

ROOT = Path(__file__).resolve().parents[2]
CLEAN = ROOT / "outputs" / "phase0" / "cleaned_dataset.csv"
OUT = ROOT / "outputs" / "phase1"
SEED = 42


def norm_key(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).casefold()
    s = re.sub(r"https?://\S+|www\.\S+", " url ", s)
    s = re.sub(r"@\w+", " user ", s)
    return re.sub(r"\s+", " ", s).strip()


def load_clean() -> pd.DataFrame:
    df = pd.read_csv(CLEAN, dtype={"source": str, "source_id": str, "text": str,
                                   "platform": str, "teknik": str, "template_id": str},
                     keep_default_na=False)
    df["label"] = df["label"].astype(int)
    return df


def make_split(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, dict]:
    strat = df["label"].astype(str) + "|" + df["source"]
    idx = np.arange(len(df))
    train_idx, test_idx = train_test_split(
        idx, test_size=0.2, random_state=SEED, stratify=strat
    )
    train_idx, test_idx = np.sort(train_idx), np.sort(test_idx)
    assert len(set(train_idx) & set(test_idx)) == 0
    train_keys = {norm_key(t) for t in df.iloc[train_idx]["text"]}
    test_keys = {norm_key(t) for t in df.iloc[test_idx]["text"]}
    overlap = len(train_keys & test_keys)
    assert overlap == 0, f"normalized text overlap across split: {overlap}"

    def props(idxs: np.ndarray) -> dict:
        sub = df.iloc[idxs]
        return {
            "n": int(len(sub)),
            "label_counts": {str(k): int(v) for k, v in sub["label"].value_counts().sort_index().items()},
            "source_counts": {str(k): int(v) for k, v in sub["source"].value_counts().items()},
            "source_x_label": {
                s: {str(k): int(v) for k, v in g["label"].value_counts().sort_index().items()}
                for s, g in sub.groupby("source")
            },
        }

    up_train = set(df.iloc[train_idx].loc[df["source"] == "upload", "template_id"])
    up_test = set(df.iloc[test_idx].loc[df["source"] == "upload", "template_id"])
    info = {
        "schema_version": 1,
        "seed": SEED,
        "test_size": 0.2,
        "stratify_by": "label x source",
        "train": props(train_idx),
        "test": props(test_idx),
        "normalized_text_overlap": overlap,
        "upload_templates_in_both": len(up_train & up_test),
        "upload_templates_total": len(up_train | up_test),
        "note": "Template overlap is expected in the main split; template holdout is Exp 4c. Test set not evaluated in Phase 1.",
        "train_indices": train_idx.tolist(),
        "test_indices": test_idx.tolist(),
        "train_source_ids": df.iloc[train_idx]["source_id"].tolist(),
        "test_source_ids": df.iloc[test_idx]["source_id"].tolist(),
    }
    return train_idx, test_idx, info


def tfidf(config: str) -> TfidfVectorizer:
    if config == "T1":
        return TfidfVectorizer(ngram_range=(1, 1), sublinear_tf=True, min_df=2,
                               max_features=20000, lowercase=False,
                               token_pattern=r"(?u)\b\w\w+\b")
    if config == "T2":
        return TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2,
                               max_features=30000, lowercase=False,
                               token_pattern=r"(?u)\b\w\w+\b")
    raise ValueError(config)


def classifiers() -> dict:
    return {
        "knn": KNeighborsClassifier(n_neighbors=5, metric="cosine", algorithm="brute"),
        "decision_tree": DecisionTreeClassifier(random_state=SEED),
        "random_forest": RandomForestClassifier(random_state=SEED, n_jobs=-1),
        "xgboost": XGBClassifier(tree_method="hist", random_state=SEED, n_jobs=-1,
                                 eval_metric="logloss"),
        "multinomial_nb": MultinomialNB(),
        "linear_svm": LinearSVC(random_state=SEED),
    }


def make_pipeline(model_name: str, tfidf_config: str = "T2", profile: str = "P-min") -> Pipeline:
    # Preprocessing is applied to texts before the pipeline (pure function,
    # no fitted state), TF-IDF stays inside the pipeline/fold: no leakage.
    return Pipeline([("tfidf", tfidf(tfidf_config)), ("clf", classifiers()[model_name])])


def baseline(df: pd.DataFrame, train_idx: np.ndarray) -> dict:
    train = df.iloc[train_idx].reset_index(drop=True)
    x = train["text"].map(lambda t: preprocess(t, "P-min"))
    y = train["label"].to_numpy()
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "macro_f1": "f1_macro",
    }
    rows = []
    for name in classifiers():
        pipe = make_pipeline(name, "T2", "P-min")
        t0 = time.time()
        res = cross_validate(pipe, x, y, cv=cv, scoring=scoring)
        pred = cross_val_predict(make_pipeline(name, "T2", "P-min"), x, y, cv=cv)
        per_source = {}
        for source, mask in train.groupby("source").groups.items():
            m = train.index.isin(mask)
            per_source[source] = {
                "macro_f1": round(float(f1_score(y[m], pred[m], average="macro")), 4),
                "f1": round(float(f1_score(y[m], pred[m])), 4),
                "recall": round(float(recall_score(y[m], pred[m])), 4),
                "accuracy": round(float(accuracy_score(y[m], pred[m])), 4),
            }
        row = {
            "model_name": name,
            "profile": "P-min",
            "tfidf": "T2",
            "cv_macro_f1_mean": round(float(res["test_macro_f1"].mean()), 4),
            "cv_macro_f1_std": round(float(res["test_macro_f1"].std()), 4),
            "cv_f1_mean": round(float(res["test_f1"].mean()), 4),
            "cv_precision_mean": round(float(res["test_precision"].mean()), 4),
            "cv_recall_mean": round(float(res["test_recall"].mean()), 4),
            "cv_accuracy_mean": round(float(res["test_accuracy"].mean()), 4),
            "fit_seconds_mean": round(float(res["fit_time"].mean()), 3),
            "per_source_cv": per_source,
            "wall_seconds_total": round(time.time() - t0, 1),
        }
        rows.append(row)
        print(name, row["cv_macro_f1_mean"], "+/-", row["cv_macro_f1_std"],
              "per_source", {k: v["macro_f1"] for k, v in per_source.items()})
    rows.sort(key=lambda r: -r["cv_macro_f1_mean"])
    return {
        "schema_version": 1,
        "stage": "baseline CV (ML-09), train only, test untouched",
        "environment": {
            "python": py_platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
            "pandas": pd.__version__,
            "seed": SEED,
        },
        "train_n": int(len(train)),
        "profile": "P-min",
        "tfidf": "T2 (uni+bigram, sublinear, min_df=2, max_features=30000)",
        "cv": "StratifiedKFold(5, shuffle=True, random_state=42)",
        "models": rows,
    }


def main() -> int:
    print(f"python {py_platform.python_version()} | sklearn {sklearn.__version__} | xgboost {xgboost.__version__}")
    df = load_clean()
    train_idx, test_idx, split_info = make_split(df)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "split_indices.json").write_text(json.dumps(split_info, indent=2) + "\n", encoding="utf-8")
    print("split train", split_info["train"], "test", split_info["test"],
          "template overlap", split_info["upload_templates_in_both"], "/", split_info["upload_templates_total"])
    # ML-08 smoke test: fit all six on a small sample, both TF-IDF configs.
    sample = df.iloc[train_idx].sample(n=400, random_state=SEED)
    xs = sample["text"].map(lambda t: preprocess(t, "P-min"))
    for cfg in ("T1", "T2"):
        for name in classifiers():
            make_pipeline(name, cfg).fit(xs, sample["label"])
    print("smoke test OK: 6 models x T1/T2")
    result = baseline(df, train_idx)
    (OUT / "baseline_cv.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT / 'split_indices.json'} and {OUT / 'baseline_cv.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
