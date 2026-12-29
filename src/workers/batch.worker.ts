/**
 * Batch Web Worker (CF-03 / BATCH-4): runs the same trained-model
 * predict() off the main thread in chunks of 200, posting progress.
 * The model artifact is structured-cloned in once; user text never
 * leaves the browser and the worker makes zero network requests.
 */
import type { ModelArtifact } from "../lib/artifacts/schema";
import { BATCH_CHUNK, predictBatchChunk, type BatchResult } from "../lib/batch";

export interface BatchRequest {
  type: "run";
  model: ModelArtifact;
  texts: string[];
}

export type BatchMessage =
  | { type: "progress"; done: number; total: number; results: BatchResult[] }
  | { type: "done"; total: number }
  | { type: "error"; message: string };

const ctx = self as unknown as {
  onmessage: ((e: MessageEvent<BatchRequest>) => void) | null;
  postMessage: (msg: BatchMessage) => void;
};

ctx.onmessage = (e) => {
  const { model, texts } = e.data;
  try {
    for (let start = 0; start < texts.length; start += BATCH_CHUNK) {
      const chunk = texts.slice(start, start + BATCH_CHUNK);
      const results = predictBatchChunk(model, chunk, start);
      ctx.postMessage({
        type: "progress",
        done: Math.min(start + BATCH_CHUNK, texts.length),
        total: texts.length,
        results,
      });
    }
    ctx.postMessage({ type: "done", total: texts.length });
  } catch (err) {
    ctx.postMessage({
      type: "error",
      message: err instanceof Error ? err.message : String(err),
    });
  }
};
