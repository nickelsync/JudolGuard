/**
 * TF-IDF transform using the exported vocabulary/IDF arrays (TECHSTACK §7).
 * The IDF values come from model.json — TS never recomputes them.
 * Sublinear TF (1 + ln tf) when configured, then L2 normalization,
 * exactly like sklearn's TfidfVectorizer transform.
 *
 * Model v2 may add a char_wb block: each block is L2-normalized on its
 * own (sklearn FeatureUnion semantics), scaled by its weight, and the
 * char features are concatenated after the word features, matching the
 * exported coef order.
 */
import type { ModelArtifact } from "../artifacts/schema";
import { splitWhitespace } from "./preprocess";
import { ngrams } from "./tokenize";

const indexCache = new WeakMap<ModelArtifact, Map<string, number>>();
const charIndexCache = new WeakMap<ModelArtifact, Map<string, number>>();

/** Word term -> column index map, built once per loaded model artifact. */
export function termIndex(model: ModelArtifact): Map<string, number> {
  let index = indexCache.get(model);
  if (!index) {
    index = new Map(model.vectorizer.terms.map((t, i) => [t, i]));
    indexCache.set(model, index);
  }
  return index;
}

function charIndex(model: ModelArtifact): Map<string, number> {
  let index = charIndexCache.get(model);
  if (!index) {
    index = new Map(
      (model.vectorizer.char_block?.terms ?? []).map((t, i) => [t, i]),
    );
    charIndexCache.set(model, index);
  }
  return index;
}

/**
 * sklearn char_wb analyzer: whitespace tokens padded with a single space
 * on both sides, character n-grams inside the padded token only.
 */
export function charWbGrams(
  cleaned: string,
  ngramRange: readonly [number, number],
): string[] {
  const [minN, maxN] = ngramRange;
  const grams: string[] = [];
  for (const word of splitWhitespace(cleaned)) {
    if (!word) continue;
    // Python slices Unicode code points. JS strings index UTF-16 code units.
    const padded = Array.from(` ${word} `);
    for (let n = minN; n <= maxN; n++) {
      grams.push(padded.slice(0, n).join(""));
      for (let i = 1; i + n <= padded.length; i++) {
        grams.push(padded.slice(i, i + n).join(""));
      }
      if (n >= padded.length) break;
    }
  }
  return grams;
}

function blockWeights(
  grams: string[],
  index: Map<string, number>,
  idf: number[],
  sublinear: boolean,
  offset: number,
  scale: number,
  into: Map<number, number>,
): void {
  const counts = new Map<number, number>();
  for (const gram of grams) {
    const idx = index.get(gram);
    if (idx !== undefined) counts.set(idx, (counts.get(idx) ?? 0) + 1);
  }
  const weights = new Map<number, number>();
  let normSq = 0;
  for (const [idx, tf] of counts) {
    const w = (sublinear ? 1 + Math.log(tf) : tf) * idf[idx];
    weights.set(idx, w);
    normSq += w * w;
  }
  const norm = Math.sqrt(normSq) || 1;
  for (const [idx, w] of weights) into.set(offset + idx, (w / norm) * scale);
}

/**
 * Sparse TF-IDF weights keyed by feature index (word block first, then
 * char block). Terms outside the vocabulary are ignored (sklearn
 * behavior); an all-OOV text yields an empty map, so the classifier
 * score falls back to the intercept alone.
 */
export function tfidfWeights(
  model: ModelArtifact,
  tokens: string[],
  cleaned = "",
): Map<number, number> {
  const weights = new Map<number, number>();
  blockWeights(
    ngrams(tokens, model.vectorizer.ngram_range),
    termIndex(model),
    model.vectorizer.idf,
    model.vectorizer.sublinear_tf,
    0,
    1,
    weights,
  );
  const char = model.vectorizer.char_block;
  if (char) {
    blockWeights(
      charWbGrams(cleaned, char.ngram_range),
      charIndex(model),
      char.idf,
      char.sublinear_tf,
      model.vectorizer.terms.length,
      char.weight,
      weights,
    );
  }
  return weights;
}
