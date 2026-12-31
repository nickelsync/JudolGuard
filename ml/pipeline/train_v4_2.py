"""Compare word and character models on 4,000 newly prepared training rows."""
from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from ml.pipeline.augment_v4_2 import ADDITIONS, CHALLENGE, OUT, row_keys
from ml.pipeline.train_v2 import calibration_metrics, make_candidate, metrics, save_json, sigmoid
from ml.pipeline.train_v4 import SEED, export_artifacts, prep
from ml.pipeline.train_v4_1 import (
    CONTEXT_WEIGHT, REGRESSION_CASES, contextual_negatives, feature_keys, training_data,
)

VERSION = "v4.2"
CHAR_MAX_FEATURES = 8000
AMBIGUOUS_WEIGHT = 16.0
# Character, addition, prior-context, human-label, standalone-slang and prior-promo weights.
CONFIGS = (
    (0.28, 0.20, 11.0, 3.0, 40.0, 1.0),
    (0.38, 0.24, 11.0, 3.25, 48.0, 1.0),
    (0.38, 0.24, 11.0, 3.25, 65.0, 1.30),
)


def candidate(c, char_weight):
    kind = "word+char" if char_weight else "word"
    pipe = make_candidate(kind, c, char_weight)
    if char_weight:
        pipe.set_params(feats__char__max_features=CHAR_MAX_FEATURES)
    return pipe


def evaluate(model, cleaned, holdouts):
    scores = {name: model.decision_function(x) for name, x in cleaned.items()}
    evaluation = {
        name: metrics(rows["label"].to_numpy(), scores[name])
        for name, rows in holdouts.items()
        if name != "smsa_validation"
    }
    evaluation["smsa_validation_fpr"] = round(float((scores["smsa_validation"] > 0).mean()), 4)
    evaluation["smsa_validation_n"] = len(scores["smsa_validation"])
    evaluation["challenge_by_family"] = {
        name: metrics(rows["label"].to_numpy(), scores["challenge"][rows.index])
        for name, rows in holdouts["challenge"].groupby("family")
    }
    return evaluation, scores


def main():
    train, test, holdouts, recipe = training_data()
    x_base = prep(train["text"])
    x_old_holdouts = {name: prep(rows["text"]) for name, rows in holdouts.items()}
    inherited = prep([text for text, _ in REGRESSION_CASES.values()])
    inherited.index = list(REGRESSION_CASES)
    expected = np.array([label for _, label in REGRESSION_CASES.values()])
    keep = ~feature_keys(x_base).isin(feature_keys(inherited))
    x_base, train = x_base[keep], train[keep]
    excluded = set(feature_keys(inherited)) | set(feature_keys(x_base))
    for cleaned in x_old_holdouts.values():
        excluded.update(feature_keys(cleaned))
    context = contextual_negatives(excluded)
    x_base = pd.concat([x_base, context], ignore_index=True)
    y_base = np.concatenate([train["label"].to_numpy(), np.zeros(len(context), dtype=int)])
    w_base = np.concatenate([
        np.where(train["group"].isin(recipe["combo"]), recipe["new_weight"], 1.0),
        np.full(len(context), CONTEXT_WEIGHT),
    ])

    added = pd.read_csv(ADDITIONS, keep_default_na=False)
    x_added = prep(added["text"])
    base_keys = set(row_keys(x_base))
    challenge = pd.DataFrame(CHALLENGE, columns=["family", "text", "label"])
    x_challenge = prep(challenge["text"])
    novel = ~row_keys(x_challenge).isin(base_keys)
    challenge = challenge[novel].reset_index(drop=True)
    x_challenge = x_challenge[novel].reset_index(drop=True)
    holdouts["challenge"] = challenge
    x_holdouts = {**x_old_holdouts, "challenge": x_challenge}
    excluded = base_keys | set(row_keys(inherited.drop(index="slang_alone")))
    for cleaned in x_holdouts.values():
        excluded.update(row_keys(cleaned))
    new_keys = row_keys(x_added)
    if len(added) != 4000 or new_keys.duplicated().any() or new_keys.isin(excluded).any():
        raise ValueError("The 4,000 additions must be unique and disjoint from training and evaluation")

    c = recipe["C"]
    baseline = candidate(c, 0)
    baseline.fit(x_base, y_base, clf__sample_weight=w_base)
    baseline_eval, _ = evaluate(baseline, x_holdouts, holdouts)
    print("v4.1", summary(baseline_eval), flush=True)

    x = pd.concat([x_base, x_added], ignore_index=True)
    y = np.concatenate([y_base, added["label"].to_numpy()])
    comparisons = []
    eligible = []
    for char_weight, added_weight, context_weight, manual_weight, slang_weight, promo_weight in CONFIGS:
        existing_weights = np.where(train["group"].eq("A_manual"), manual_weight, w_base[:len(train)])
        prior_promo = train["group"].isin(["v2aug", "v3aug"]) & train["label"].eq(1)
        existing_weights[prior_promo] = promo_weight
        ambiguous = added["family"].eq("ambiguous_alone")
        added_weights = np.where(ambiguous, AMBIGUOUS_WEIGHT, added_weight)
        added_weights[ambiguous & added["text"].eq("gacor")] = slang_weight
        weights = np.concatenate([
            existing_weights, np.full(len(context), context_weight), added_weights,
        ])
        config = {"char_weight": char_weight, "added_weight": added_weight,
                  "contextual_negative_weight": context_weight, "manual_comment_weight": manual_weight,
                  "ambiguous_token_weight": AMBIGUOUS_WEIGHT, "standalone_gacor_weight": slang_weight,
                  "prior_promo_weight": promo_weight}
        model = candidate(c, char_weight)
        model.fit(x, y, clf__sample_weight=weights)
        evaluation, scores = evaluate(model, x_holdouts, holdouts)
        wrong = np.flatnonzero((model.decision_function(inherited) > 0) != expected)
        passes = (
            not len(wrong)
            and evaluation["challenge"]["macro_f1"] >= baseline_eval["challenge"]["macro_f1"]
            and evaluation["test_original"]["macro_f1"] >= baseline_eval["test_original"]["macro_f1"] - 0.008
            and evaluation["holdout_real_manual"]["macro_f1"] >= baseline_eval["holdout_real_manual"]["macro_f1"] - 0.025
            and evaluation["holdout_v2_synthetic"]["macro_f1"] >= baseline_eval["holdout_v2_synthetic"]["macro_f1"] - 0.025
            and evaluation["holdout_v3"]["macro_f1"] >= baseline_eval["holdout_v3"]["macro_f1"] - 0.025
            and evaluation["smsa_validation_fpr"] <= baseline_eval["smsa_validation_fpr"] + 0.005
        )
        failures = inherited.index[wrong].tolist()
        print(char_weight, summary(evaluation), "prior regressions failed:", failures, flush=True)
        comparisons.append({**config, **summary(evaluation), "eligible": passes})
        if passes:
            ranking = (evaluation["challenge"]["macro_f1"], evaluation["holdout_real_manual"]["macro_f1"])
            eligible.append((ranking, config, model, evaluation, scores, weights))
    if not eligible:
        raise RuntimeError("No character model met the regression checks")
    _, config, model, evaluation, scores, weights = max(eligible, key=lambda row: row[0])
    char_weight = config["char_weight"]

    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    oof = cross_val_predict(candidate(c, char_weight), x, y, cv=cv, method="decision_function",
                            params={"clf__sample_weight": weights})
    platt = LogisticRegression(solver="lbfgs", random_state=SEED).fit(oof.reshape(-1, 1), y)
    a, b = float(platt.coef_[0][0]), float(platt.intercept_[0])
    challenge["score"] = scores["challenge"].round(6)
    challenge["prediction"] = (scores["challenge"] > 0).astype(int)
    for row in challenge[challenge["label"] != challenge["prediction"]].itertuples():
        print("Challenge miss:", row.family, row.score, ascii(row.text), flush=True)

    train_groups = {**dict(Counter(train["group"])), "contextual_negatives": len(context)}
    additions = added.groupby(["source", "label"]).size().unstack(fill_value=0)
    train_groups.update({f"v4.2_{source}": int(n) for source, n in additions.sum(axis=1).items()})
    results = {
        "selected": {
            **{key: recipe[key] for key in ("combo", "C", "new_weight")},
            **config, "train_n": len(x), "train_label_counts": dict(Counter(map(str, y))),
            "added_counts": {name: {str(k): int(v) for k, v in row.items()}
                             for name, row in additions.iterrows()},
        },
        "train_groups": train_groups, "evaluation": evaluation,
        "comparison_v4_1": baseline_eval, "candidates": comparisons,
        "calibration": {
            "method": "platt_sigmoid_on_oof_decision_scores", "a": a, "b": b,
            "trained_on": "out-of-fold scores of v4.2 training set (5-fold, seed 42)",
            "oof": calibration_metrics(y, sigmoid(a * oof + b)),
            "test_original": calibration_metrics(test["label"], sigmoid(a * scores["test_original"] + b)),
        },
    }
    save_json(OUT / "evaluation.json", results)
    challenge.to_csv(OUT / "challenge_results.csv", index=False, lineterminator="\n")
    export_artifacts(model, results["selected"], a, b, results, test, x_holdouts["test_original"],
                     version=VERSION)
    print("Selected character weight", char_weight, summary(evaluation))
    return 0


def summary(evaluation):
    keys = ("challenge", "test_original", "holdout_real_manual", "holdout_v2_synthetic", "holdout_v3")
    return {**{key: evaluation[key]["macro_f1"] for key in keys},
            "smsa_validation_fpr": evaluation["smsa_validation_fpr"]}


if __name__ == "__main__":
    raise SystemExit(main())
