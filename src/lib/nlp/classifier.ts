/**
 * Browser inference for the exported linear SVM (deployed) and Multinomial
 * NB (comparison). Pure TypeScript, zero network calls.
 *
 * Model v2 adds Platt calibration: probability = sigmoid(a * score + b),
 * fit on out-of-fold training scores. It is a calibrated promotion
 * probability — not "accuracy" (a dataset-level metric). The raw SVM
 * margin stays available as `score`.
 */
import type { ModelArtifact } from "../artifacts/schema";
import { preprocess } from "./preprocess";
import { tfidfWeights } from "./tfidf";
import { tokenize } from "./tokenize";

export interface Contribution {
  term: string;
  /** Signed contribution to the score: positive pushes toward promotion. */
  value: number;
  /** "word" n-gram or "char" char_wb n-gram (model v2). */
  kind: "word" | "char";
}

export interface Prediction {
  label: 0 | 1;
  score: number;
  /** Calibrated promotion probability in [0, 1], null when uncalibrated. */
  probability: number | null;
  /** Intercept (linear) or prior log-odds (NB); contributions + bias = score. */
  bias: number;
  cleaned: string;
  tokens: string[];
  /** Sorted by absolute value, descending. */
  contributions: Contribution[];
}

export function calibratedProbability(
  score: number,
  model: ModelArtifact,
): number | null {
  if (!model.calibration) return null;
  const z = model.calibration.a * score + model.calibration.b;
  return 1 / (1 + Math.exp(-z));
}

function run(
  text: string,
  model: ModelArtifact,
  weightOf: (idx: number) => number,
  bias: number,
): Prediction {
  const cleaned = preprocess(text, model.preprocessing);
  const tokens = tokenize(cleaned);
  const weights = tfidfWeights(model, tokens, cleaned);
  const nWord = model.vectorizer.terms.length;
  let score = bias;
  const contributions: Contribution[] = [];
  for (const [idx, w] of weights) {
    const value = weightOf(idx) * w;
    score += value;
    contributions.push({
      term:
        idx < nWord
          ? model.vectorizer.terms[idx]
          : (model.vectorizer.char_block?.terms[idx - nWord] ?? ""),
      value,
      kind: idx < nWord ? "word" : "char",
    });
  }
  contributions.sort((a, b) => Math.abs(b.value) - Math.abs(a.value));
  return {
    label: score > model.classifier.decision_threshold ? 1 : 0,
    score,
    probability: calibratedProbability(score, model),
    bias,
    cleaned,
    tokens,
    contributions,
  };
}

/** Deployed Linear SVM prediction. */
export function predict(text: string, model: ModelArtifact): Prediction {
  if (model.classifier.type !== "linear") {
    throw new Error(
      `predict() needs a linear model, got ${model.classifier.type}`,
    );
  }
  const { coef, intercept } = model.classifier;
  return run(text, model, (idx) => coef[idx], intercept);
}

/** Comparison Multinomial NB prediction; score = log-odds difference. */
export function predictNb(text: string, model: ModelArtifact): Prediction {
  if (model.classifier.type !== "multinomial_nb") {
    throw new Error(
      `predictNb() needs a multinomial_nb model, got ${model.classifier.type}`,
    );
  }
  const [prior0, prior1] = model.classifier.class_log_prior;
  const [flp0, flp1] = model.classifier.feature_log_prob;
  return run(text, model, (idx) => flp1[idx] - flp0[idx], prior1 - prior0);
}
