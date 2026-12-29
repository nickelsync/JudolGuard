/**
 * Explanation utilities (WF-08): top-k signed contributions, mapping each
 * n-gram back to character spans in the cleaned text for highlighting, and
 * legend data. Contributions come from the trained model only — no word
 * lists influence the verdict (RULES §1).
 */
import type { Contribution, Prediction } from "./classifier";

export interface TermSpan {
  term: string;
  value: number;
  /** Character offsets into the cleaned text, [start, end). */
  start: number;
  end: number;
}

export interface Explanation {
  /** Top-k contributions by absolute value, signed. */
  top: Contribution[];
  /** Spans of the top terms inside the cleaned text (all occurrences). */
  spans: TermSpan[];
  legend: { label: string; direction: "promotion" | "non-promotion" }[];
}

/** Top-k contributions by absolute value (input is already sorted). */
export function topContributions(
  contributions: Contribution[],
  k = 5,
): Contribution[] {
  return [...contributions]
    .sort((a, b) => Math.abs(b.value) - Math.abs(a.value))
    .slice(0, k);
}

const WORD_CHAR = /[\p{L}\p{N}_]/u;

/**
 * Find every occurrence of `term` (unigram or space-joined bigram) in the
 * cleaned text on token boundaries, so "slot" does not match inside
 * "slotnya" but a bigram matches across its single separating space.
 */
export function findSpans(
  cleaned: string,
  term: string,
  value: number,
): TermSpan[] {
  const spans: TermSpan[] = [];
  let from = 0;
  for (;;) {
    const start = cleaned.indexOf(term, from);
    if (start === -1) break;
    const end = start + term.length;
    const before = start > 0 ? cleaned[start - 1] : "";
    const after = end < cleaned.length ? cleaned[end] : "";
    if (!WORD_CHAR.test(before) && !WORD_CHAR.test(after)) {
      spans.push({ term, value, start, end });
    }
    from = start + 1;
  }
  return spans;
}

export function explain(prediction: Prediction, k = 5): Explanation {
  const top = topContributions(prediction.contributions, k);
  const spans = top
    .filter((c) => c.kind === "word")
    .flatMap((c) => findSpans(prediction.cleaned, c.term, c.value))
    .sort((a, b) => a.start - b.start);
  return {
    top,
    spans,
    legend: [
      { label: "Pushes toward promotion", direction: "promotion" },
      { label: "Pushes toward non-promotion", direction: "non-promotion" },
    ],
  };
}
