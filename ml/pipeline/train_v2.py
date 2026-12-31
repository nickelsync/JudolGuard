"""Model v2 training, calibration, evaluation and artifact export.

Protocol (see outputs/v2/LAPORAN_V2.md):
- Augmentation touches the TRAINING side only. The original test split is
  reused as a v1-vs-v2 comparator, not a first blind evaluation.
- Feature candidates are compared by 5-fold CV on the augmented training
  set plus a synthetic holdout from different phrase families.
- Platt calibration is fit on out-of-fold decision scores of the augmented
  training set, never on the test set.
- The user's example text / brand token never enter training data.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import platform as py_platform
import re
import shutil
import subprocess
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, brier_score_loss,
    confusion_matrix, f1_score, log_loss, precision_score, recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from ml.pipeline.augment_v2 import build as build_augmentation, norm_key
from ml.pipeline.export import (
    EDGE_CASES, HF_REVISION, preprocessing_block, save_json,
)
from ml.pipeline.phase1 import load_clean, tfidf
from ml.pipeline.preprocess import preprocess, tokenize

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "v2"
ART = ROOT / "outputs" / "artifacts"
PUBLIC = ROOT / "public" / "artifacts"
SEED = 42
USER_EXAMPLE = "4YO M4IN D! MKDIR999"


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_json(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def char_vec() -> TfidfVectorizer:
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                           sublinear_tf=True, min_df=2, max_features=20000,
                           lowercase=False)


def make_candidate(kind: str, c: float, char_weight: float = 1.0) -> Pipeline:
    if kind == "word":
        feats = tfidf("T2")
    else:
        feats = FeatureUnion(
            [("word", tfidf("T2")), ("char", char_vec())],
            transformer_weights={"word": 1.0, "char": char_weight},
        )
    return Pipeline([("feats", feats),
                     ("clf", LinearSVC(C=c, class_weight="balanced",
                                       random_state=SEED))])


def metrics(y: np.ndarray, scores: np.ndarray) -> dict:
    pred = (scores > 0).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "n": int(len(y)),
        "accuracy": round(float(accuracy_score(y, pred)), 4),
        "precision": round(float(precision_score(y, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y, pred, zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y, pred, average="macro", zero_division=0)), 4),
        "pr_auc": round(float(average_precision_score(y, scores)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def calibration_metrics(y: np.ndarray, prob: np.ndarray) -> dict:
    bins = []
    ece = 0.0
    edges = np.linspace(0, 1, 11)
    for i in range(10):
        m = (prob >= edges[i]) & (prob < edges[i + 1] if i < 9 else prob <= 1)
        if m.sum() == 0:
            bins.append({"bin": f"{edges[i]:.1f}-{edges[i+1]:.1f}", "n": 0,
                         "mean_prob": None, "frac_positive": None})
            continue
        mp, fp_ = float(prob[m].mean()), float(y[m].mean())
        ece += (m.sum() / len(y)) * abs(mp - fp_)
        bins.append({"bin": f"{edges[i]:.1f}-{edges[i+1]:.1f}", "n": int(m.sum()),
                     "mean_prob": round(mp, 4), "frac_positive": round(fp_, 4)})
    eps = 1e-15
    return {
        "brier": round(float(brier_score_loss(y, prob)), 4),
        "log_loss": round(float(log_loss(y, np.clip(prob, eps, 1 - eps))), 4),
        "ece_10bin": round(float(ece), 4),
        "reliability_bins": bins,
    }


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    df = load_clean()
    split = load_json(ROOT / "outputs" / "phase1" / "split_indices.json")
    train = df.iloc[split["train_indices"]].reset_index(drop=True)
    test = df.iloc[split["test_indices"]].reset_index(drop=True)

    exclude = {norm_key(t) for t in test["text"]} | {norm_key(USER_EXAMPLE)}
    aug_rows, hold_rows, aug_log = build_augmentation(exclude)
    assert not ({norm_key(r["text"]) for r in aug_rows} & exclude)
    assert all("mkdir999" not in norm_key(r["text"]) for r in aug_rows + hold_rows)
    pd.DataFrame(aug_rows).to_csv(OUT / "augmentation_train.csv", index=False)
    pd.DataFrame(hold_rows).to_csv(OUT / "synthetic_holdout.csv", index=False)
    save_json(OUT / "augmentation_log.json", aug_log)
    print("aug", len(aug_rows), "holdout", len(hold_rows))
    for k, v in aug_log["samples"].items():
        print(k, v[:3])

    aug = pd.DataFrame(aug_rows)
    hold = pd.DataFrame(hold_rows)
    x_train_orig = train["text"].map(lambda t: preprocess(t, "P-full"))
    y_train_orig = train["label"].to_numpy()
    x_aug = pd.concat([x_train_orig,
                       aug["text"].map(lambda t: preprocess(t, "P-full"))],
                      ignore_index=True)
    y_aug = np.concatenate([y_train_orig, aug["label"].to_numpy()])
    x_test = test["text"].map(lambda t: preprocess(t, "P-full"))
    y_test = test["label"].to_numpy()
    x_hold = hold["text"].map(lambda t: preprocess(t, "P-full"))
    y_hold = hold["label"].to_numpy()
    x_user = pd.Series([preprocess(USER_EXAMPLE, "P-full")])
    print("augmented train", len(x_aug), Counter(y_aug.tolist()))

    # ---- v1 reference (retrained exactly as deployed) -------------------
    v1 = Pipeline([("tfidf", tfidf("T2")),
                   ("clf", LinearSVC(C=1, class_weight="balanced",
                                     random_state=SEED))])
    v1.fit(x_train_orig, y_train_orig)

    def evaluate(pipe, label: str) -> dict:
        out = {
            "test_original": metrics(y_test, pipe.decision_function(x_test)),
            "synthetic_holdout": metrics(y_hold, pipe.decision_function(x_hold)),
            "user_example": {
                "text": USER_EXAMPLE,
                "cleaned": x_user.iloc[0],
                "score": round(float(pipe.decision_function(x_user)[0]), 4),
                "label": int(pipe.decision_function(x_user)[0] > 0),
            },
        }
        per_source = {}
        scores_test = pipe.decision_function(x_test)
        for source, idx in test.groupby("source").groups.items():
            m = test.index.isin(idx)
            per_source[source] = metrics(y_test[m], scores_test[m])
        out["test_per_source"] = per_source
        print(label, "test", out["test_original"]["macro_f1"],
              "holdout", out["synthetic_holdout"]["macro_f1"],
              "user", out["user_example"])
        return out

    v1_eval = evaluate(v1, "v1")

    # ---- candidate comparison -------------------------------------------
    candidates = []
    specs = [("word", c, None) for c in (0.5, 1.0, 2.0)] + [
        ("word+char", c, w) for w in (0.5, 1.0) for c in (0.5, 1.0, 2.0)
    ]
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    for kind, c, w in specs:
        pipe = make_candidate(kind, c, w or 1.0)
        t0 = time.time()
        res = cross_validate(pipe, x_aug, y_aug, cv=cv,
                             scoring={"macro_f1": "f1_macro",
                                      "recall": "recall",
                                      "precision": "precision"})
        pipe.fit(x_aug, y_aug)
        feats = pipe.named_steps["feats"]
        if kind == "word":
            vocab = len(feats.get_feature_names_out())
        else:
            vocab = sum(len(t.get_feature_names_out())
                        for _, t in feats.transformer_list)
        ev = evaluate(pipe, f"{kind} C={c} w={w}")
        row = {
            "features": kind, "C": c, "char_weight": w,
            "cv_macro_f1_mean": round(float(res["test_macro_f1"].mean()), 4),
            "cv_macro_f1_std": round(float(res["test_macro_f1"].std()), 4),
            "cv_recall_mean": round(float(res["test_recall"].mean()), 4),
            "cv_precision_mean": round(float(res["test_precision"].mean()), 4),
            "vocab_total": int(vocab),
            "wall_seconds": round(time.time() - t0, 1),
            **ev,
        }
        candidates.append(row)
        print(" candidate", kind, c, w, "cv", row["cv_macro_f1_mean"],
              "vocab", vocab)

    # Selection: CV + synthetic holdout first; original test must not drop
    # materially vs v1 (>0.002 macro-F1). Size breaks near-ties.
    eligible = [r for r in candidates
                if r["test_original"]["macro_f1"] >= v1_eval["test_original"]["macro_f1"] - 0.002
                and r["user_example"]["label"] == 1]
    assert eligible, "no candidate passes test/user-example guard"
    best = max(eligible, key=lambda r: (
        round(r["cv_macro_f1_mean"] + r["synthetic_holdout"]["macro_f1"], 4),
        -r["vocab_total"]))
    print("SELECTED", best["features"], best["C"], best["char_weight"])

    kind, c, w = best["features"], best["C"], best["char_weight"] or 1.0
    final = make_candidate(kind, c, w)
    final.fit(x_aug, y_aug)

    # ---- Platt calibration on out-of-fold scores ------------------------
    oof = cross_val_predict(make_candidate(kind, c, w), x_aug, y_aug, cv=cv,
                            method="decision_function")
    platt = LogisticRegression(C=1.0, solver="lbfgs", random_state=SEED)
    platt.fit(oof.reshape(-1, 1), y_aug)
    a, b = float(platt.coef_[0][0]), float(platt.intercept_[0])
    print("platt a,b", a, b)

    def prob_of(pipe, x) -> np.ndarray:
        return sigmoid(a * pipe.decision_function(x) + b)

    v2_eval = evaluate(final, "v2-final")
    calib = {
        "method": "platt_sigmoid_on_oof_decision_scores",
        "a": a, "b": b,
        "trained_on": "out-of-fold scores of augmented training set (5-fold, seed 42)",
        "oof": calibration_metrics(y_aug, sigmoid(a * oof + b)),
        "test_original": calibration_metrics(y_test, prob_of(final, x_test)),
        "synthetic_holdout": calibration_metrics(y_hold, prob_of(final, x_hold)),
        "user_example_probability": round(float(prob_of(final, x_user)[0]), 4),
    }
    print("calibration", {k: calib[k] for k in
                          ("oof", "test_original", "synthetic_holdout")})

    results = {
        "schema_version": 1,
        "generated_at": now_iso(),
        "protocol": {
            "augmentation_train_only": True,
            "original_test_role": "reused as v1-vs-v2 comparator, not a first blind evaluation",
            "user_example_in_training": False,
            "cv": "StratifiedKFold(5, shuffle=True, random_state=42) on augmented train",
            "selection_guard": "original-test macro-F1 within 0.002 of v1 and user example detected",
        },
        "augmented_train_n": int(len(x_aug)),
        "augmented_train_label_counts": {str(k): int(v) for k, v in Counter(y_aug.tolist()).items()},
        "v1": v1_eval,
        "candidates": candidates,
        "selected": {k: best[k] for k in ("features", "C", "char_weight",
                                          "cv_macro_f1_mean", "cv_macro_f1_std",
                                          "vocab_total")},
        "v2": v2_eval,
        "calibration": calib,
    }
    save_json(OUT / "v2_results.json", results)

    export_artifacts(final, kind, c, w, a, b, results, aug_log, test, x_test, y_test)
    return 0


# ------------------------------------------------------------------- export
def vectorizer_block(feats):
    word_vec, char_block = feats, None
    if isinstance(feats, FeatureUnion):
        blocks = dict(feats.transformer_list)
        word_vec, char_vec_ = blocks["word"], blocks["char"]
        char_block = {
            "analyzer": "char_wb",
            "ngram_range": list(char_vec_.ngram_range),
            "sublinear_tf": True,
            "use_idf": True,
            "smooth_idf": True,
            "norm": "l2",
            "min_df": 2,
            "max_features": char_vec_.max_features,
            "lowercase": False,
            "weight": feats.transformer_weights["char"],
            "terms": char_vec_.get_feature_names_out().tolist(),
            "idf": [float(v) for v in char_vec_.idf_],
        }
    return {
        "token_pattern": word_vec.token_pattern, "ngram_range": list(word_vec.ngram_range),
        "sublinear_tf": True, "use_idf": True, "smooth_idf": True,
        "norm": "l2", "min_df": word_vec.min_df, "max_features": word_vec.max_features,
        "lowercase": False,
        "terms": word_vec.get_feature_names_out().tolist(),
        "idf": [float(v) for v in word_vec.idf_],
        "char_block": char_block,
    }


def export_artifacts(final, kind, c, w, a, b, results, aug_log, test, x_test, y_test):
    trained_at = now_iso()
    old_model = load_json(PUBLIC / "model.json")
    vectorizer = vectorizer_block(final.named_steps["feats"])
    char_block = vectorizer["char_block"]
    clf = final.named_steps["clf"]
    model = {
        "schema_version": 1,
        "model_name": "linear_svm",
        "model_version": "v2",
        "role": "deployed",
        "trained_at": trained_at,
        "params": {"C": c, "class_weight": "balanced",
                   "features": kind, "char_weight": w if kind != "word" else None},
        "preprocessing": preprocessing_block(),
        "vectorizer": vectorizer,
        "classifier": {
            "type": "linear", "classes": [0, 1],
            "coef": [float(v) for v in clf.coef_[0]],
            "intercept": float(clf.intercept_[0]),
            "decision_threshold": 0.0,
        },
        "calibration": {
            "method": "platt_sigmoid",
            "a": a, "b": b,
            "trained_on": "out-of-fold decision scores, augmented training set",
            "note": "probability = sigmoid(a * model_score + b); calibrated promotion probability, not accuracy",
        },
    }
    n_word = len(model["vectorizer"]["terms"])
    n_char = len(char_block["terms"]) if char_block else 0
    assert len(model["classifier"]["coef"]) == n_word + n_char

    # Golden: same sampled texts as v1 + edge cases, expected values from v2.
    old_golden = load_json(PUBLIC / "golden_tests.json")
    nb_model = load_json(PUBLIC / "nb_model.json")
    entries = []
    for e in old_golden["entries"]:
        cleaned = preprocess(e["text"], "P-full")
        score = float(final.decision_function([cleaned])[0])
        entries.append({
            **{k: e[k] for k in ("id", "origin", "source", "platform",
                                 "teknik", "true_label", "text",
                                 "nb_expected_score", "nb_expected_label")},
            "expected_cleaned": cleaned,
            "expected_tokens": tokenize(cleaned),
            "expected_score": score,
            "expected_probability": float(sigmoid(np.array([a * score + b]))[0]),
            "expected_label": int(score > 0),
        })
    golden = {**old_golden,
              "note": ("Held-out test texts + edge cases for Python<->TS parity. "
                       "expected_score/probability/label from deployed model v2; "
                       "nb_* from the unchanged v1 NB comparison model."),
              "model_version": "v2",
              "entries": entries}

    # metrics / experiments / dataset_stats: keep v1 history, add v2 blocks.
    metrics_art = load_json(PUBLIC / "metrics.json")
    metrics_art["note"] = ("models[] = v1 Phase 2 (ML-12 CV, ML-13 single test "
                           "evaluation). v2 = 2026-12-27 retrain with training-side "
                           "augmentation; original test reused as comparator.")
    metrics_art["v2"] = {
        "model_version": "v2",
        "selected": results["selected"],
        "augmented_train_n": results["augmented_train_n"],
        "v1": results["v1"], "v2": results["v2"],
        "calibration": results["calibration"],
    }
    experiments_art = load_json(PUBLIC / "experiments.json")
    experiments_art["experiments"] = [
        e for e in experiments_art["experiments"] if e["id"] != "exp6_v2_augmentation"
    ] + [{
        "id": "exp6_v2_augmentation",
        "title": "Model v2: augmentasi teks pendek + fitur kata/karakter + kalibrasi Platt",
        "question": "Apakah augmentasi ajakan pendek + brand generik dan char n-gram memperbaiki deteksi tanpa merusak test asli?",
        "answers_rq": ["RQ4"],
        "protocol": results["protocol"],
        "rows": [{
            "config": f"{r['features']} C={r['C']} char_weight={r['char_weight']}",
            "model_name": "linear_svm",
            "cv_macro_f1_mean": r["cv_macro_f1_mean"],
            "cv_macro_f1_std": r["cv_macro_f1_std"],
            "cv_recall_mean": r["cv_recall_mean"],
            "synthetic_holdout_macro_f1": r["synthetic_holdout"]["macro_f1"],
            "test_original_macro_f1": r["test_original"]["macro_f1"],
            "vocab_total": r["vocab_total"],
        } for r in results["candidates"]],
        "selection": results["selected"],
        "conclusion": "Lihat outputs/v2/LAPORAN_V2.md",
    }]
    dataset_art = load_json(PUBLIC / "dataset_stats.json")
    dataset_art["augmentation_v2"] = {
        "note": "Synthetic short-text augmentation added to TRAINING side only in model v2; original clean dataset counts above unchanged.",
        **{k: aug_log[k] for k in ("augmentation_rows", "augmentation_per_class",
                                   "holdout_rows", "brand_policy", "train_seed",
                                   "holdout_seed")},
    }

    # Error analysis regenerated for v2 on the original test (comparator).
    scores = final.decision_function(x_test)
    probs = sigmoid(a * scores + b)
    errors = []
    for i, (_, r) in enumerate(test.iterrows()):
        pred = int(scores[i] > 0)
        if pred != int(r["label"]):
            text = re.sub(r"https?://\S+|www\.\S+", "[URL]", r["text"], flags=re.I)
            text = re.sub(r"@\w+", "[USER]", text)[:160]
            errors.append({
                "kind": "false_positive" if pred == 1 else "false_negative",
                "score": round(float(scores[i]), 4),
                "probability": round(float(probs[i]), 4),
                "source": r["source"],
                "platform": r["platform"] or None,
                "teknik": r["teknik"] or None,
                "true_label": int(r["label"]),
                "predicted_label": pred,
                "text_masked_truncated": text,
            })
    errors.sort(key=lambda e: -abs(e["score"]))
    fp = [e for e in errors if e["kind"] == "false_positive"]
    fn = [e for e in errors if e["kind"] == "false_negative"]
    error_art = {
        "schema_version": 1,
        "model_name": "linear_svm",
        "model_version": "v2",
        "note": "v2 errors on the original test split (reused as comparator after augmentation training).",
        "false_positive_total": len(fp),
        "false_negative_total": len(fn),
        "top_errors": (fp[:10] + fn[:10]),
    }

    artifacts = {
        "model.json": model,
        "nb_model.json": nb_model,
        "golden_tests.json": golden,
        "metrics.json": metrics_art,
        "experiments.json": experiments_art,
        "dataset_stats.json": dataset_art,
        "error_analysis.json": error_art,
    }
    for name, obj in artifacts.items():
        save_json(ART / name, obj)
    sizes = {}
    for name in artifacts:
        raw = (ART / name).read_bytes()
        sizes[name] = {"bytes": len(raw),
                       "gzip_bytes": len(gzip.compress(raw, compresslevel=9))}
    detector_gz = sum(sizes[n]["gzip_bytes"] for n in
                      ("model.json", "metrics.json", "experiments.json",
                       "dataset_stats.json", "error_analysis.json"))

    manifest = load_json(PUBLIC / "manifest.json")
    manifest.update({
        "generated_at": now_iso(),
        "model_version": "v2",
        "deployed_params": model["params"],
        "tfidf": {"config": "T2+char_wb(3-5)" if char_block else "T2",
                  "ngram_range": [1, 2], "min_df": 2, "max_features": 30000,
                  "sublinear_tf": True,
                  "vocab_size": n_word, "char_vocab_size": n_char,
                  "vocab_total": n_word + n_char},
        "calibration": model["calibration"],
        "augmentation_v2": dataset_art["augmentation_v2"],
        "sizes": sizes,
        "detector_gzip_bytes": detector_gz,
        "files": {name: {"sha256": hashlib.sha256((ART / name).read_bytes()).hexdigest(),
                         "bytes": sizes[name]["bytes"],
                         "gzip_bytes": sizes[name]["gzip_bytes"]}
                  for name in artifacts},
        "note": ("manifest.json tidak mencantumkan hash dirinya sendiri. "
                 "Model v2 (2026-12-27): augmentasi training-side + kalibrasi Platt. "
                 "golden_tests.json hanya untuk parity test."),
    })
    manifest["environment"].update({
        "python": py_platform.python_version(),
        "scikit_learn": sklearn.__version__,
        "node": (subprocess.run(["node", "--version"], capture_output=True,
                                text=True).stdout.strip().lstrip("v")
                 if shutil.which("node") else None),
    })
    save_json(ART / "manifest.json", manifest)
    for path in ART.glob("*.json"):
        shutil.copyfile(path, PUBLIC / path.name)
    print("artifacts exported; detector gz", detector_gz, "sizes", sizes)
    results["artifact_sizes"] = sizes
    results["detector_gzip_bytes"] = detector_gz
    save_json(OUT / "v2_results.json", results)


if __name__ == "__main__":
    raise SystemExit(main())
