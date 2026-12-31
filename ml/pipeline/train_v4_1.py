"""Retrain the v4 recipe with short, non-gambling uses of ambiguous slang."""
from __future__ import annotations

from collections import Counter
from itertools import product

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from ml.pipeline.phase1 import load_clean
from ml.pipeline.preprocess import tokenize
from ml.pipeline.train_v2 import calibration_metrics, load_json, make_candidate, metrics, sigmoid
from ml.pipeline.train_v4 import OUT, ROOT, SEED, export_artifacts, prep

VERSION = "v4.1"
CONTEXT_WEIGHT = 10.0
CONTEXT_TEMPLATES = (
    "{activity} dulu biar gacor",
    "{activity} biar makin gacor",
    "yuk {activity} biar gacor",
    "habis {activity} langsung gacor",
    "rajin {activity} pasti gacor",
    "{activity} rutin, auto gacor",
)
ACTIVITIES = (
    "salat", "solat", "sholat subuh", "ngaji", "doa", "tadarus", "zikir", "beribadah",
    "sarapan", "makan dulu", "makan siang", "ngopi", "minum air", "tidur cukup",
    "istirahat", "lari pagi", "latihan futsal", "olahraga", "main gitar", "latihan vokal",
    "belajar", "baca buku", "ngerjain tugas", "ngoding", "latihan debat", "latihan basket",
)
REGRESSION_CASES = {
    "slang_alone": ("GACOR", 0),
    "religious_short": ("SHOLAT PASTI GACOR", 0),
    "meal_short": ("AYO MAKAN BIAR GACOR", 0),
    "birdsong": ("Burungnya gacor", 0),
    "leet": ("4YO M4IN D! MKDIR999", 1),
    "religious": ("solat 5 waktu pahala pasti gacor", 0),
    "slot": ("Slot gacor", 1),
    "slot_invite": ("Yuk daftar slot gacor", 1),
}


def read_rows(path):
    return pd.read_csv(ROOT / path, keep_default_na=False, usecols=["text", "label"])


def feature_keys(cleaned):
    """Compare the word features the model receives after preprocessing."""
    return cleaned.map(lambda text: " ".join(tokenize(text)))


def training_data():
    """Reuse the selected v4 datasets and the saved splits from the repo."""
    clean = load_clean()
    split = load_json(ROOT / "outputs/phase1/split_indices.json")
    train = clean.iloc[split["train_indices"]]
    test = clean.iloc[split["test_indices"]].reset_index(drop=True)
    selected = load_json(OUT / "v4_results.json")["selected"]
    source_paths = {
        "v2aug": "outputs/v2/augmentation_train.csv",
        "v3aug": "outputs/v3/augmentation_v3_train.csv",
        "smsa": "data/external_v3/smsa_subset.csv",
        "A_manual": "outputs/v4/manual_train.csv",
        "B_kyyyy8": "outputs/v4/kyyyy8_used.csv",
        "C_ahmadigardi": "outputs/v4/ahmadigardi_used.csv",
    }
    groups = {"orig": train[["text", "label"]]}
    for name in ("v2aug", "v3aug", "smsa", *selected["combo"]):
        groups[name] = read_rows(source_paths[name])
    original_train = pd.concat(
        [rows.assign(group=name) for name, rows in groups.items()], ignore_index=True
    )
    holdouts = {
        "test_original": test,
        "holdout_v2_synthetic": read_rows("outputs/v2/synthetic_holdout.csv"),
        "holdout_v3": read_rows("outputs/v3/holdout_v3.csv"),
        "holdout_real_manual": read_rows("outputs/v4/manual_holdout_real.csv"),
        "smsa_validation": read_rows("data/external_v3/smsa_validation_subset.csv"),
    }
    return original_train, test, holdouts, selected


def contextual_negatives(excluded):
    candidates = [
        template.format(activity=activity)
        for activity, template in product(ACTIVITIES, CONTEXT_TEMPLATES)
    ]
    candidates.extend([
        "burung kicau gacor tiap pagi", "burungnya makin gacor", "burungnya lagi gacor banget",
        "murai batu gacor", "kenari lagi gacor", "kacer gacor", "lovebird makin gacor",
        "kicauan burung gacor", "ayam jago lagi gacor", "burung peliharaan gacor terus",
    ])
    cleaned = prep(candidates)
    keys = feature_keys(cleaned)
    return cleaned[~keys.isin(excluded) & ~keys.duplicated()].reset_index(drop=True)


def main():
    train, test, holdouts, selected = training_data()
    x_base = prep(train["text"])
    x_holdouts = {name: prep(rows["text"]) for name, rows in holdouts.items()}
    x_examples = prep([text for text, _ in REGRESSION_CASES.values()])
    example_keys = set(feature_keys(x_examples))
    keep = ~feature_keys(x_base).isin(example_keys)
    x_base, train = x_base[keep], train[keep]
    excluded = set(feature_keys(x_base)) | example_keys
    for cleaned in x_holdouts.values():
        excluded.update(feature_keys(cleaned))
    added = contextual_negatives(excluded)

    x = pd.concat([x_base, added], ignore_index=True)
    y = np.concatenate([train["label"].to_numpy(), np.zeros(len(added), dtype=int)])
    base_weights = np.where(train["group"].isin(selected["combo"]), selected["new_weight"], 1.0)
    weights = np.concatenate([base_weights, np.full(len(added), CONTEXT_WEIGHT)])

    model = make_candidate("word", selected["C"])
    model.fit(x, y, clf__sample_weight=weights)
    example_scores = model.decision_function(x_examples)
    for (text, expected), score in zip(REGRESSION_CASES.values(), example_scores):
        if int(score > 0) != expected:
            raise RuntimeError(f"Regression failed for {text!r} (score={score:.4f})")

    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    oof = cross_val_predict(
        make_candidate("word", selected["C"]), x, y, cv=cv,
        method="decision_function", params={"clf__sample_weight": weights},
    )
    platt = LogisticRegression(solver="lbfgs", random_state=SEED)
    platt.fit(oof.reshape(-1, 1), y)
    a, b = float(platt.coef_[0][0]), float(platt.intercept_[0])

    scores = {name: model.decision_function(cleaned) for name, cleaned in x_holdouts.items()}
    evaluation = {
        name: metrics(holdouts[name]["label"].to_numpy(), score)
        for name, score in scores.items()
        if name != "smsa_validation"
    }
    evaluation["smsa_validation_fpr"] = round(float((scores["smsa_validation"] > 0).mean()), 4)
    evaluation["smsa_validation_n"] = len(holdouts["smsa_validation"])
    evaluation["examples"] = {
        name: {
            "text": text, "score": round(float(score), 4), "label": int(score > 0),
            "probability": round(float(prob), 4),
        }
        for (name, (text, _)), score, prob in zip(
            REGRESSION_CASES.items(), example_scores, sigmoid(a * example_scores + b)
        )
    }
    train_groups = dict(Counter(train["group"]))
    train_groups["contextual_negatives"] = len(added)
    results = {
        "selected": {
            **{key: selected[key] for key in ("combo", "C", "new_weight")},
            "train_n": len(x), "train_label_counts": dict(Counter(map(str, y))),
            "vocab_total": len(model.named_steps["feats"].get_feature_names_out()),
            "contextual_negative_weight": CONTEXT_WEIGHT,
        },
        "train_groups": train_groups,
        "evaluation": evaluation,
        "calibration": {
            "method": "platt_sigmoid_on_oof_decision_scores", "a": a, "b": b,
            "trained_on": "out-of-fold scores of v4.1 training set (5-fold, seed 42)",
            "oof": calibration_metrics(y, sigmoid(a * oof + b)),
            **{
                name: calibration_metrics(holdouts[name]["label"].to_numpy(), sigmoid(a * scores[name] + b))
                for name in ("test_original", "holdout_real_manual", "holdout_v3")
            },
        },
    }
    export_artifacts(model, results["selected"], a, b, results, test, x_holdouts["test_original"],
                     version=VERSION)
    for name, entry in evaluation["examples"].items():
        print(name, entry["label"], entry["probability"], entry["text"])
    for name in ("test_original", "holdout_real_manual", "holdout_v3", "holdout_v2_synthetic"):
        print(name, "macro-F1", evaluation[name]["macro_f1"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
