/**
 * Tokenization mirrors sklearn's token_pattern (?u)\b\w\w+\b exactly
 * (RULES §3.1): runs of at least two Unicode letters/numbers/underscore.
 * Pure functions — no DOM, no network.
 */
export function tokenize(cleaned: string): string[] {
  return cleaned.match(/[\p{L}\p{N}_]{2,}/gu) ?? [];
}

/** All n-grams for n in [minN, maxN], joined with a single space (sklearn). */
export function ngrams(
  tokens: string[],
  ngramRange: readonly [number, number],
): string[] {
  const [minN, maxN] = ngramRange;
  const grams: string[] = [];
  for (let n = minN; n <= maxN; n++) {
    for (let i = 0; i + n <= tokens.length; i++) {
      grams.push(tokens.slice(i, i + n).join(" "));
    }
  }
  return grams;
}
