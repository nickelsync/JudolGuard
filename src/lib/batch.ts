/**
 * Batch prediction core (CF-03), shared by the Web Worker and tests.
 * Pure: same predict() as the single-text Detector, zero network.
 */
import type { ModelArtifact } from "./artifacts/schema";
import { predict } from "./nlp/classifier";

export const BATCH_MAX_BYTES = 5 * 1024 * 1024;
export const BATCH_MAX_ROWS = 5000;
export const BATCH_CHUNK = 200;

export interface BatchResult {
  index: number;
  text: string;
  label: 0 | 1;
  score: number;
  probability: number | null;
  /** Top contributing term, for a quick "why" in the table. */
  topTerm: string | null;
}

export function predictBatchChunk(
  model: ModelArtifact,
  texts: string[],
  startIndex: number,
): BatchResult[] {
  return texts.map((text, i) => {
    const p = predict(text, model);
    return {
      index: startIndex + i,
      text,
      label: p.label,
      score: p.score,
      probability: p.probability,
      topTerm: p.contributions[0]?.term ?? null,
    };
  });
}

export interface BatchSummary {
  total: number;
  promotion: number;
  nonPromotion: number;
}

export function summarizeBatch(results: BatchResult[]): BatchSummary {
  const promotion = results.filter((r) => r.label === 1).length;
  return {
    total: results.length,
    promotion,
    nonPromotion: results.length - promotion,
  };
}
