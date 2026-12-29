// @vitest-environment jsdom
/**
 * useArtifact hook states (WF-04): loading -> ready, and loading -> error
 * with the explicit message the UI must surface.
 */
import { renderHook, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { clearArtifactCache } from "../src/lib/artifacts/loader";
import { useArtifact } from "../src/lib/artifacts/useArtifact";

beforeEach(() => clearArtifactCache());
afterEach(() => vi.unstubAllGlobals());

describe("useArtifact (WF-04)", () => {
  it("transitions loading -> ready with validated data", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () =>
        Response.json({
          schema_version: 1,
          test_size: 1926,
          selected_model: "linear_svm",
          models: Array.from({ length: 6 }, (_, i) => ({
            model_name: `m${i}`,
            params: {},
            preprocessing_profile: "P-full",
            cv: { macro_f1_mean: 0.9, macro_f1_std: 0.01 },
            test: {
              accuracy: 0.9,
              precision: 0.9,
              recall: 0.9,
              f1: 0.9,
              macro_f1: 0.9,
              pr_auc: null,
            },
            macro_f1_ci95: [0.88, 0.92],
            confusion_matrix: { tn: 1, fp: 0, fn: 0, tp: 1 },
            train_seconds: 1,
            predict_ms_per_text: 0.1,
          })),
        }),
      ),
    );
    const { result } = renderHook(() => useArtifact("metrics"));
    expect(result.current.status).toBe("loading");
    await waitFor(() => expect(result.current.status).toBe("ready"));
    if (result.current.status === "ready") {
      expect(result.current.data.selected_model).toBe("linear_svm");
    }
  });

  it("transitions loading -> error when the artifact is missing", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => new Response("not found", { status: 404 })),
    );
    const { result } = renderHook(() => useArtifact("model"));
    await waitFor(() => expect(result.current.status).toBe("error"));
    if (result.current.status === "error") {
      expect(result.current.error.message).toMatch(/model\.json missing/);
      expect(result.current.data).toBeNull();
    }
  });
});
