"""Phase 2: experiments (ML-10..ML-16).

Stages (each writes JSON to outputs/phase2/ and is skipped on rerun when its
output already exists, so an interrupted run resumes where it stopped):
  exp23  ML-10 Exp2 (TF-IDF) + ML-11 Exp3 (preprocessing) as a 2x2 factorial
         {T1,T2} x {P-min,P-full}, 6 default models, 5-fold CV on train only.
         T2+P-min reuses outputs/phase1/baseline_cv.json (identical folds).
  tune   ML-12 Exp5 hyperparameter tuning on train (CV f1_macro), grids from
         plan section 6, plus selection.json applying plan section 7.
  final  ML-13 retrain 6 tuned models on full train, evaluate test ONCE,
         metrics.json + error_analysis.json.
  exp4   ML-14 generalization holdouts with the selected model (robustness
         only, never used for model selection; may overlap the main test).
  all    exp23 -> tune -> final -> exp4

Rules honored: split unchanged, test untouched before final, only `text` is a
feature (source/platform/teknik/template_id are metadata), TF-IDF fit inside
each fold / on the training side only, seed 42 everywhere.
"""
from __future__ import annotations

import json
import os
import pickle
import platform as py_platform
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold

from ml.pipeline.phase1 import SEED, classifiers, load_clean, tfidf
from ml.pipeline.preprocess import preprocess

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "phase2"
PHASE1 = ROOT / "outputs" / "phase1"
MODEL_NAMES = ["knn", "decision_tree", "random_forest", "xgboost",
               "multinomial_nb", "linear_svm"]
EXPORTABLE = {"linear_svm", "multinomial_nb"}  # D-005: trivial JSON export
FORCE = os.environ.get("JUDOLGUARD_FORCE") == "1"


def env() -> dict:
    return {
        "python": py_platform.python_version(),
        "scikit_learn": sklearn.__version__,
        "xgboost": xgboost.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "seed": SEED,
    }


def save_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_split() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    df = load_clean()
    split = load_json(PHASE1 / "split_indices.json")
    return df, np.array(split["train_indices"]), np.array(split["test_indices"])


def make_clf(name: str, params: dict | None = None, n_jobs_cap: int = 2):
    """Default classifier with internal parallelism capped for memory."""
    clf = classifiers()[name]
    if hasattr(clf, "n_jobs"):
        clf.set_params(n_jobs=n_jobs_cap)
    if params:
        clf.set_params(**params)
    return clf


def make_pipe(name: str, tfidf_cfg: str, params: dict | None = None, n_jobs_cap: int = 2):
    from sklearn.pipeline import Pipeline
    return Pipeline([("tfidf", tfidf(tfidf_cfg)),
                     ("clf", make_clf(name, params, n_jobs_cap))])


def texts_for(df: pd.DataFrame, profile: str) -> pd.Series:
    return df["text"].map(lambda t: preprocess(t, profile))


def metric_block(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
    }


def confusion(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


# ---------------------------------------------------------------- exp23
def cv_evaluate(name: str, tfidf_cfg: str, x: pd.Series, y: np.ndarray,
                sources: pd.Series) -> dict:
    """One manual 5-fold pass: per-fold metrics + OOF per-source metrics.

    Same folds as Phase 1 (StratifiedKFold(5, shuffle, seed 42) on train),
    computed in a single pass instead of cross_validate+cross_val_predict.
    """
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    oof = np.zeros_like(y)
    fold_metrics, fit_times = [], []
    for tr, va in cv.split(x, y):
        pipe = make_pipe(name, tfidf_cfg)
        t0 = time.time()
        pipe.fit(x.iloc[tr], y[tr])
        fit_times.append(time.time() - t0)
        pred = pipe.predict(x.iloc[va])
        oof[va] = pred
        fold_metrics.append(metric_block(y[va], pred))
    row: dict = {"model_name": name, "tfidf": tfidf_cfg}
    for key in ["accuracy", "precision", "recall", "f1", "macro_f1"]:
        vals = np.array([m[key] for m in fold_metrics])
        row[f"cv_{key}_mean"] = round(float(vals.mean()), 4)
        row[f"cv_{key}_std"] = round(float(vals.std()), 4)
    row["fit_seconds_mean"] = round(float(np.mean(fit_times)), 3)
    row["per_source_cv"] = {}
    for source in sorted(sources.unique()):
        m = (sources == source).to_numpy()
        row["per_source_cv"][source] = {
            "macro_f1": round(float(f1_score(y[m], oof[m], average="macro")), 4),
            "f1": round(float(f1_score(y[m], oof[m])), 4),
            "recall": round(float(recall_score(y[m], oof[m])), 4),
            "accuracy": round(float(accuracy_score(y[m], oof[m])), 4),
        }
    return row


def stage_exp23() -> dict:
    out_path = OUT / "exp23.json"
    if out_path.exists() and not FORCE:
        print("exp23: output exists, skipping (resume)")
        return load_json(out_path)
    t_start = time.time()
    df, train_idx, _ = load_split()
    train = df.iloc[train_idx].reset_index(drop=True)
    y = train["label"].to_numpy()
    sources = train["source"]
    x_by_profile = {p: texts_for(train, p) for p in ("P-min", "P-full")}

    baseline = load_json(PHASE1 / "baseline_cv.json")
    combos: dict[str, dict] = {}
    partial_path = OUT / "exp23_partial.json"
    done: dict = load_json(partial_path) if partial_path.exists() and not FORCE else {}

    for tfidf_cfg in ("T1", "T2"):
        for profile in ("P-min", "P-full"):
            key = f"{tfidf_cfg}+{profile}"
            if key == "T2+P-min":
                rows = []
                for m in baseline["models"]:
                    rows.append({
                        "model_name": m["model_name"], "tfidf": "T2",
                        "cv_accuracy_mean": m["cv_accuracy_mean"],
                        "cv_precision_mean": m["cv_precision_mean"],
                        "cv_recall_mean": m["cv_recall_mean"],
                        "cv_f1_mean": m["cv_f1_mean"],
                        "cv_macro_f1_mean": m["cv_macro_f1_mean"],
                        "cv_macro_f1_std": m["cv_macro_f1_std"],
                        "fit_seconds_mean": m["fit_seconds_mean"],
                        "per_source_cv": m["per_source_cv"],
                        "reused_from": "outputs/phase1/baseline_cv.json (identical folds)",
                    })
                combos[key] = {"tfidf": tfidf_cfg, "profile": profile,
                               "reused_baseline": True, "models": rows}
                print(f"exp23 {key}: reused baseline_cv.json")
                continue
            rows = []
            for name in MODEL_NAMES:
                ck = f"{key}|{name}"
                if ck in done:
                    rows.append(done[ck])
                    print(f"exp23 {key} {name}: checkpoint reused")
                    continue
                t0 = time.time()
                row = cv_evaluate(name, tfidf_cfg, x_by_profile[profile], y, sources)
                row["wall_seconds"] = round(time.time() - t0, 1)
                done[ck] = row
                save_json(partial_path, done)
                rows.append(row)
                print(f"exp23 {key} {name}: macro-F1 {row['cv_macro_f1_mean']:.4f} "
                      f"+/- {row['cv_macro_f1_std']:.4f} ({row['wall_seconds']}s)", flush=True)
            combos[key] = {"tfidf": tfidf_cfg, "profile": profile,
                           "reused_baseline": False, "models": rows}

    # Summary + selection of the combo for tuning/final.
    summary = {}
    for key, combo in combos.items():
        means = [m["cv_macro_f1_mean"] for m in combo["models"]]
        best = max(combo["models"], key=lambda m: m["cv_macro_f1_mean"])
        summary[key] = {
            "mean_macro_f1_across_models": round(float(np.mean(means)), 4),
            "best_model": best["model_name"],
            "best_macro_f1": best["cv_macro_f1_mean"],
            "best_macro_f1_std": best["cv_macro_f1_std"],
            "mean_hf_macro_f1": round(float(np.mean(
                [m["per_source_cv"]["hf"]["macro_f1"] for m in combo["models"]])), 4),
            "mean_upload_macro_f1": round(float(np.mean(
                [m["per_source_cv"]["upload"]["macro_f1"] for m in combo["models"]])), 4),
        }

    def paired(a: str, b: str) -> dict:
        """Per-model macro-F1 difference a - b."""
        ma = {m["model_name"]: m["cv_macro_f1_mean"] for m in combos[a]["models"]}
        mb = {m["model_name"]: m["cv_macro_f1_mean"] for m in combos[b]["models"]}
        diffs = {n: round(ma[n] - mb[n], 4) for n in MODEL_NAMES}
        return {"per_model_diff": diffs,
                "mean_diff": round(float(np.mean(list(diffs.values()))), 4)}

    comparisons = {
        "T2_vs_T1_at_P-min": paired("T2+P-min", "T1+P-min"),
        "T2_vs_T1_at_P-full": paired("T2+P-full", "T1+P-full"),
        "P-full_vs_P-min_at_T1": paired("T1+P-full", "T1+P-min"),
        "P-full_vs_P-min_at_T2": paired("T2+P-full", "T2+P-min"),
    }
    ranked = sorted(summary, key=lambda k: -summary[k]["mean_macro_f1_across_models"])
    top, default = ranked[0], "T2+P-min"
    lead_mean = summary[top]["mean_macro_f1_across_models"] - summary[default]["mean_macro_f1_across_models"]
    lead_best = summary[top]["best_macro_f1"] - summary[default]["best_macro_f1"]
    if top != default and lead_mean <= 0.002 and lead_best <= 0.002:
        selected, reason = default, (
            f"{top} leads {default} by only {lead_mean:.4f} mean / {lead_best:.4f} best "
            "macro-F1, within noise (fold std ~0.003); keep the simpler default "
            "T2+P-min (D-007: P-full needs a clear gain).")
    else:
        selected = top
        reason = (f"{top} has the highest mean macro-F1 across models "
                  f"({summary[top]['mean_macro_f1_across_models']:.4f}) and best model "
                  f"{summary[top]['best_model']} at {summary[top]['best_macro_f1']:.4f}; "
                  f"lead over T2+P-min is {lead_mean:.4f} mean / {lead_best:.4f} best.")
    result = {
        "schema_version": 1,
        "stage": "Exp2 TF-IDF + Exp3 preprocessing factorial (ML-10, ML-11), train CV only",
        "environment": env(),
        "train_n": int(len(train)),
        "cv": "StratifiedKFold(5, shuffle=True, random_state=42)",
        "note": "T2+P-min rows reused from outputs/phase1/baseline_cv.json (identical folds, seed, data).",
        "combos": combos,
        "summary": summary,
        "paired_comparisons": comparisons,
        "selected_combo": selected,
        "selected_tfidf": combos[selected]["tfidf"],
        "selected_profile": combos[selected]["profile"],
        "selection_reason": reason,
        "wall_seconds": round(time.time() - t_start, 1),
    }
    save_json(out_path, result)
    print(f"exp23 done: selected {selected} | summary {summary}")
    return result


# ---------------------------------------------------------------- tune
SEARCH_SPACES: dict[str, dict] = {
    "knn": {"kind": "randomized", "n_iter": 10, "space": {
        "clf__n_neighbors": [3, 5, 7, 11, 15],
        "clf__weights": ["uniform", "distance"],
    }},  # metric=cosine, algorithm=brute fixed in classifiers()
    "decision_tree": {"kind": "grid", "space": {
        "clf__max_depth": [None, 10, 20, 40],
        "clf__min_samples_split": [2, 5, 10],
        "clf__min_samples_leaf": [1, 2, 4],
        "clf__criterion": ["gini", "entropy"],
    }},
    "random_forest": {"kind": "randomized", "n_iter": 15, "space": {
        "clf__n_estimators": [100, 200, 300],
        "clf__max_depth": [None, 30, 60],
        "clf__min_samples_split": [2, 5],
        "clf__max_features": ["sqrt", "log2"],
    }},
    "xgboost": {"kind": "randomized", "n_iter": 20, "space": {
        "clf__n_estimators": [200, 400],
        "clf__max_depth": [4, 6, 8],
        "clf__learning_rate": [0.05, 0.1, 0.2],
        "clf__subsample": [0.8, 1.0],
        "clf__colsample_bytree": [0.6, 0.8],
    }},  # tree_method=hist fixed in classifiers()
    "multinomial_nb": {"kind": "grid", "space": {
        "clf__alpha": [0.01, 0.05, 0.1, 0.5, 1.0],
        "clf__fit_prior": [True, False],
    }},
    "linear_svm": {"kind": "grid", "space": {
        "clf__C": [0.01, 0.1, 0.5, 1, 2, 5, 10],
        "clf__class_weight": [None, "balanced"],
    }},
}


def stage_tune() -> dict:
    out_path = OUT / "exp5.json"
    if out_path.exists() and not FORCE:
        print("tune: output exists, skipping (resume)")
        return load_json(out_path)
    exp23 = load_json(OUT / "exp23.json")
    tfidf_cfg, profile = exp23["selected_tfidf"], exp23["selected_profile"]
    t_start = time.time()
    df, train_idx, _ = load_split()
    train = df.iloc[train_idx].reset_index(drop=True)
    x = texts_for(train, profile)
    y = train["label"].to_numpy()
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    scoring = {"macro_f1": "f1_macro", "recall": "recall", "f1": "f1"}

    partial_path = OUT / "exp5_partial.json"
    done: dict = load_json(partial_path) if partial_path.exists() and not FORCE else {}
    rows = []
    for name in MODEL_NAMES:
        if name in done:
            rows.append(done[name])
            print(f"tune {name}: checkpoint reused")
            continue
        spec = SEARCH_SPACES[name]
        # Internal model parallelism off during search; search itself n_jobs=2.
        pipe = make_pipe(name, tfidf_cfg, n_jobs_cap=1)
        if spec["kind"] == "grid":
            search = GridSearchCV(pipe, spec["space"], scoring=scoring,
                                  refit="macro_f1", cv=cv, n_jobs=2)
        else:
            search = RandomizedSearchCV(pipe, spec["space"], n_iter=spec["n_iter"],
                                        scoring=scoring, refit="macro_f1", cv=cv,
                                        n_jobs=2, random_state=SEED)
        t0 = time.time()
        search.fit(x, y)
        wall = time.time() - t0
        i = search.best_index_
        res = search.cv_results_
        best_params = {k.replace("clf__", ""): v for k, v in search.best_params_.items()}
        # Artifact size + speed of the tuned model fit on full train (tie-breaks).
        fitted = search.best_estimator_
        size = len(pickle.dumps(fitted))
        sample = x.iloc[:500]
        t1 = time.time()
        fitted.predict(sample)
        predict_ms = (time.time() - t1) * 1000 / len(sample)
        row = {
            "model_name": name,
            "search": spec["kind"],
            "n_candidates": int(len(res["params"])),
            "best_params": best_params,
            "cv_macro_f1_mean": round(float(res["mean_test_macro_f1"][i]), 4),
            "cv_macro_f1_std": round(float(res["std_test_macro_f1"][i]), 4),
            "cv_recall_mean": round(float(res["mean_test_recall"][i]), 4),
            "cv_f1_mean": round(float(res["mean_test_f1"][i]), 4),
            "mean_fit_seconds": round(float(res["mean_fit_time"][i]), 3),
            "tuning_wall_seconds": round(wall, 1),
            "artifact_pickle_bytes_full_train": int(size),
            "predict_ms_per_text_sample500": round(float(predict_ms), 3),
            "exportable_trivially": name in EXPORTABLE,
        }
        done[name] = row
        save_json(partial_path, done)
        rows.append(row)
        print(f"tune {name}: best macro-F1 {row['cv_macro_f1_mean']:.4f} "
              f"+/- {row['cv_macro_f1_std']:.4f} params={best_params} ({wall:.0f}s)", flush=True)

    rows_sorted = sorted(rows, key=lambda r: -r["cv_macro_f1_mean"])
    result = {
        "schema_version": 1,
        "stage": "Exp5 hyperparameter tuning (ML-12), train CV only",
        "environment": env(),
        "combo": exp23["selected_combo"], "tfidf": tfidf_cfg, "profile": profile,
        "cv": "StratifiedKFold(5, shuffle=True, random_state=42), scoring f1_macro",
        "search_parallelism": "search n_jobs=2, model internal n_jobs=1 (memory cap)",
        "models": rows_sorted,
        "wall_seconds": round(time.time() - t_start, 1),
    }
    save_json(out_path, result)
    selection = select_model(rows_sorted)
    selection.update({"combo": exp23["selected_combo"], "tfidf": tfidf_cfg,
                      "profile": profile, "environment": env()})
    save_json(OUT / "selection.json", selection)
    print(f"tune done: selected {selection['selected_model']}")
    return result


def select_model(rows_sorted: list[dict]) -> dict:
    """Plan section 7 selection rule, step by step."""
    steps = []
    best = rows_sorted[0]
    steps.append(f"Step 1 highest CV macro-F1: {best['model_name']} "
                 f"{best['cv_macro_f1_mean']:.4f} +/- {best['cv_macro_f1_std']:.4f}.")
    pool = [r for r in rows_sorted
            if best["cv_macro_f1_mean"] - r["cv_macro_f1_mean"] <= 0.005
            or best["cv_macro_f1_mean"] - r["cv_macro_f1_mean"] <= best["cv_macro_f1_std"]]
    steps.append("Step 2 tie pool (within 0.5pt or one std of best): "
                 + ", ".join(f"{r['model_name']} ({r['cv_macro_f1_mean']:.4f}, "
                             f"recall {r['cv_recall_mean']:.4f})" for r in pool) + ".")
    pool_by_recall = sorted(pool, key=lambda r: -r["cv_recall_mean"])
    winner = pool_by_recall[0]
    if len(pool) > 1:
        steps.append(f"Step 2 tie-break by CV recall class 1: {winner['model_name']} "
                     f"recall {winner['cv_recall_mean']:.4f}.")
        tied = [r for r in pool if winner["cv_recall_mean"] - r["cv_recall_mean"] < 0.001]
        if len(tied) > 1:
            winner = min(tied, key=lambda r: (r["artifact_pickle_bytes_full_train"],
                                              r["predict_ms_per_text_sample500"]))
            steps.append(f"Step 3 still tied on recall (<0.001): smallest/fastest "
                         f"artifact wins -> {winner['model_name']} "
                         f"({winner['artifact_pickle_bytes_full_train']} bytes, "
                         f"{winner['predict_ms_per_text_sample500']} ms/text).")
    deployed = winner
    if winner["model_name"] not in EXPORTABLE:
        best_exportable = next(r for r in rows_sorted if r["model_name"] in EXPORTABLE)
        diff = winner["cv_macro_f1_mean"] - best_exportable["cv_macro_f1_mean"]
        if diff > 0.005 and diff > winner["cv_macro_f1_std"]:
            deployed = best_exportable
            steps.append(
                f"Step 4 deployability (D-005): {winner['model_name']} is not trivially "
                f"exportable and leads best exportable {best_exportable['model_name']} by "
                f"{diff:.4f} (> tie margin); per D-005 deploy the best exportable model "
                f"and document the gap (EX-04 exporter remains an option in Phase 3).")
        else:
            steps.append(
                f"Step 4 deployability (D-005): {winner['model_name']} is not trivially "
                f"exportable but its lead over best exportable "
                f"{best_exportable['model_name']} is only {diff:.4f} (within tie margin); "
                f"deploy {best_exportable['model_name']} instead.")
            deployed = best_exportable
    else:
        steps.append(f"Step 4 deployability (D-005): {winner['model_name']} exports "
                     "trivially to JSON (linear/NB weights).")
    return {
        "schema_version": 1,
        "rule": "plan section 7: CV macro-F1, tie recall, tie size/speed, deployability",
        "steps": steps,
        "cv_winner": winner["model_name"],
        "selected_model": deployed["model_name"],
        "selected_params": deployed["best_params"],
        "selected_cv_macro_f1": deployed["cv_macro_f1_mean"],
        "selected_cv_macro_f1_std": deployed["cv_macro_f1_std"],
        "selected_cv_recall": deployed["cv_recall_mean"],
    }


# ---------------------------------------------------------------- final
def bootstrap_ci(y_true: np.ndarray, y_pred: np.ndarray, n: int = 1000) -> list[float]:
    rng = np.random.default_rng(SEED)
    code = y_true * 2 + y_pred  # 0=TN 1=FP 2=FN 3=TP
    scores = np.empty(n)
    idx_all = np.arange(len(y_true))
    for i in range(n):
        counts = np.bincount(code[rng.choice(idx_all, size=len(idx_all), replace=True)],
                             minlength=4)
        tn, fp, fn, tp = counts
        f1_pos = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        f1_neg = 2 * tn / (2 * tn + fp + fn) if (2 * tn + fp + fn) else 0.0
        scores[i] = (f1_pos + f1_neg) / 2
    return [round(float(np.percentile(scores, 2.5)), 4),
            round(float(np.percentile(scores, 97.5)), 4)]


def scores_of(pipe, x: pd.Series) -> np.ndarray | None:
    if hasattr(pipe, "predict_proba"):
        proba = pipe.predict_proba(x)
        classes = list(pipe.classes_)
        return proba[:, classes.index(1)]
    if hasattr(pipe, "decision_function"):
        return pipe.decision_function(x)
    return None


def mask_text(s: str) -> str:
    s = re.sub(r"https?://\S+|www\.\S+", "[URL]", s, flags=re.IGNORECASE)
    s = re.sub(r"@\w+", "[USER]", s)
    return s[:200]


def stage_final() -> dict:
    out_path = OUT / "metrics.json"
    if out_path.exists() and not FORCE:
        print("final: output exists, skipping (test must be evaluated once)")
        return load_json(out_path)
    exp23 = load_json(OUT / "exp23.json")
    exp5 = load_json(OUT / "exp5.json")
    selection = load_json(OUT / "selection.json")
    tfidf_cfg, profile = exp23["selected_tfidf"], exp23["selected_profile"]
    params_by_model = {m["model_name"]: m["best_params"] for m in exp5["models"]}
    t_start = time.time()
    df, train_idx, test_idx = load_split()
    train = df.iloc[train_idx].reset_index(drop=True)
    test = df.iloc[test_idx].reset_index(drop=True)
    x_train, y_train = texts_for(train, profile), train["label"].to_numpy()
    x_test, y_test = texts_for(test, profile), test["label"].to_numpy()

    rows, fitted_selected = [], None
    for name in MODEL_NAMES:
        pipe = make_pipe(name, tfidf_cfg, params_by_model[name], n_jobs_cap=2)
        t0 = time.time()
        pipe.fit(x_train, y_train)
        train_seconds = time.time() - t0
        t0 = time.time()
        pred = pipe.predict(x_test)
        predict_ms = (time.time() - t0) * 1000 / len(x_test)
        score = scores_of(pipe, x_test)
        per_source = {}
        for source in sorted(test["source"].unique()):
            m = (test["source"] == source).to_numpy()
            per_source[source] = {**metric_block(y_test[m], pred[m]),
                                  "confusion_matrix": confusion(y_test[m], pred[m]),
                                  "n": int(m.sum())}
        row = {
            "model_name": name,
            "params": params_by_model[name],
            **metric_block(y_test, pred),
            "confusion_matrix": confusion(y_test, pred),
            "pr_auc": (round(float(average_precision_score(y_test, score)), 4)
                       if score is not None else None),
            "macro_f1_ci95": bootstrap_ci(y_test, pred),
            "train_seconds": round(train_seconds, 3),
            "predict_ms_per_text": round(float(predict_ms), 3),
            "per_source_test": per_source,
        }
        rows.append(row)
        print(f"final {name}: test macro-F1 {row['macro_f1']:.4f} "
              f"CI {row['macro_f1_ci95']} per-source "
              f"{ {k: v['macro_f1'] for k, v in per_source.items()} }", flush=True)
        if name == selection["selected_model"]:
            fitted_selected = (pipe, pred, score)

    rows_sorted = sorted(rows, key=lambda r: -r["macro_f1"])
    result = {
        "schema_version": 1,
        "stage": "final test evaluation (ML-13), single evaluation",
        "environment": env(),
        "combo": exp23["selected_combo"], "tfidf": tfidf_cfg, "profile": profile,
        "train_n": int(len(train)), "test_n": int(len(test)),
        "selected_model": selection["selected_model"],
        "cv_ranking": [m["model_name"] for m in exp5["models"]],
        "test_ranking": [r["model_name"] for r in rows_sorted],
        "models": rows_sorted,
        "wall_seconds": round(time.time() - t_start, 1),
    }
    save_json(out_path, result)

    # Error analysis for the selected model.
    pipe, pred, score = fitted_selected
    if score is None:
        score = pred.astype(float)
    errors = []
    for kind, mask, reverse in [("false_positive", (y_test == 0) & (pred == 1), True),
                                ("false_negative", (y_test == 1) & (pred == 0), False)]:
        idxs = np.where(mask)[0]
        idxs = idxs[np.argsort(score[idxs])[::-1] if reverse else np.argsort(score[idxs])]
        for i in idxs[:10]:
            r = test.iloc[i]
            errors.append({
                "kind": kind, "score": round(float(score[i]), 4),
                "source": r["source"], "platform": r["platform"] or None,
                "teknik": r["teknik"] or None, "template_id": r["template_id"] or None,
                "true_label": int(y_test[i]), "predicted_label": int(pred[i]),
                "text_masked_truncated": mask_text(r["text"]),
            })
    fp_all = test[(y_test == 0) & (pred == 1)]
    fn_all = test[(y_test == 1) & (pred == 0)]
    save_json(OUT / "error_analysis.json", {
        "schema_version": 1,
        "model_name": selection["selected_model"],
        "note": "Top errors by model score; URLs/mentions masked, text truncated to 200 chars.",
        "false_positive_total": int(len(fp_all)),
        "false_negative_total": int(len(fn_all)),
        "fp_by_source": {str(k): int(v) for k, v in fp_all["source"].value_counts().items()},
        "fn_by_source": {str(k): int(v) for k, v in fn_all["source"].value_counts().items()},
        "fp_by_platform_hf": {str(k): int(v) for k, v in fp_all[fp_all["source"] == "hf"]["platform"].value_counts().items()},
        "fn_by_platform_hf": {str(k): int(v) for k, v in fn_all[fn_all["source"] == "hf"]["platform"].value_counts().items()},
        "fp_by_teknik_upload": {str(k): int(v) for k, v in fp_all[fp_all["source"] == "upload"]["teknik"].value_counts().items()},
        "fn_by_teknik_upload": {str(k): int(v) for k, v in fn_all[fn_all["source"] == "upload"]["teknik"].value_counts().items()},
        "top_errors": errors,
    })
    print("final done")
    return result


# ---------------------------------------------------------------- exp4
def holdout(name: str, tfidf_cfg: str, profile: str, params: dict,
            train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict:
    pipe = make_pipe(name, tfidf_cfg, params, n_jobs_cap=2)
    pipe.fit(texts_for(train_df, profile), train_df["label"].to_numpy())
    pred = pipe.predict(texts_for(test_df, profile))
    y = test_df["label"].to_numpy()
    return {
        "n_train": int(len(train_df)), "n_test": int(len(test_df)),
        "train_label_counts": {str(k): int(v) for k, v in train_df["label"].value_counts().sort_index().items()},
        "test_label_counts": {str(k): int(v) for k, v in test_df["label"].value_counts().sort_index().items()},
        **metric_block(y, pred),
        "confusion_matrix": confusion(y, pred),
    }


def stage_exp4() -> dict:
    out_path = OUT / "exp4.json"
    if out_path.exists() and not FORCE:
        print("exp4: output exists, skipping (resume)")
        return load_json(out_path)
    exp23 = load_json(OUT / "exp23.json")
    selection = load_json(OUT / "selection.json")
    name, params = selection["selected_model"], selection["selected_params"]
    tfidf_cfg, profile = exp23["selected_tfidf"], exp23["selected_profile"]
    t_start = time.time()
    df = load_clean()
    hf = df[df["source"] == "hf"].reset_index(drop=True)
    up = df[df["source"] == "upload"].reset_index(drop=True)
    scenarios: dict[str, dict] = {}

    for platform_name in sorted(hf["platform"].unique()):
        key = f"4a_platform_holdout_{platform_name}"
        scenarios[key] = holdout(name, tfidf_cfg, profile, params,
                                 hf[hf["platform"] != platform_name],
                                 hf[hf["platform"] == platform_name])
        print(f"exp4 {key}: macro-F1 {scenarios[key]['macro_f1']:.4f}", flush=True)
    for teknik in sorted(up["teknik"].unique()):
        key = f"4b_teknik_holdout_{teknik}"
        scenarios[key] = holdout(name, tfidf_cfg, profile, params,
                                 up[up["teknik"] != teknik], up[up["teknik"] == teknik])
        print(f"exp4 {key}: macro-F1 {scenarios[key]['macro_f1']:.4f}", flush=True)

    rng = np.random.default_rng(SEED)
    held_templates: list[str] = []
    for prefix, frac in [("J", 4), ("N", 5)]:  # ~20% of 18 J + 24 N templates
        templates = sorted(t for t in up["template_id"].unique() if t.startswith(prefix))
        held_templates += sorted(rng.choice(templates, size=frac, replace=False).tolist())
    key = "4c_template_holdout"
    scenarios[key] = {
        **holdout(name, tfidf_cfg, profile, params,
                  up[~up["template_id"].isin(held_templates)],
                  up[up["template_id"].isin(held_templates)]),
        "held_out_templates": held_templates,
    }
    print(f"exp4 {key} {held_templates}: macro-F1 {scenarios[key]['macro_f1']:.4f}", flush=True)

    scenarios["4d_train_hf_test_upload"] = holdout(name, tfidf_cfg, profile, params, hf, up)
    print(f"exp4 4d hf->upload: macro-F1 {scenarios['4d_train_hf_test_upload']['macro_f1']:.4f}", flush=True)
    scenarios["4d_train_upload_test_hf"] = holdout(name, tfidf_cfg, profile, params, up, hf)
    print(f"exp4 4d upload->hf: macro-F1 {scenarios['4d_train_upload_test_hf']['macro_f1']:.4f}", flush=True)

    result = {
        "schema_version": 1,
        "stage": "Exp4 generalization holdouts (ML-14)",
        "environment": env(),
        "model_name": name, "params": params,
        "combo": exp23["selected_combo"], "tfidf": tfidf_cfg, "profile": profile,
        "note": ("Robustness evaluation only, never used for model selection. "
                 "Uses full cleaned subsets, so rows may overlap the main test set. "
                 "TF-IDF fit on the training side of each scenario only."),
        "scenarios": scenarios,
        "wall_seconds": round(time.time() - t_start, 1),
    }
    save_json(out_path, result)
    print("exp4 done")
    return result


STAGES = {"exp23": stage_exp23, "tune": stage_tune,
          "final": stage_final, "exp4": stage_exp4}


def main(stage: str = "all") -> int:
    print(f"python {py_platform.python_version()} | sklearn {sklearn.__version__} "
          f"| xgboost {xgboost.__version__} | phase2 stage {stage}")
    OUT.mkdir(parents=True, exist_ok=True)
    if stage == "all":
        for s in ["exp23", "tune", "final", "exp4"]:
            STAGES[s]()
    elif stage in STAGES:
        STAGES[stage]()
    else:
        raise ValueError(stage)
    return 0


if __name__ == "__main__":
    import sys
    raise SystemExit(main(sys.argv[1] if len(sys.argv) > 1 else "all"))
