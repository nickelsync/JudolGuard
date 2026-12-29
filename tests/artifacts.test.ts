/**
 * Artifact layer tests (WF-04): valid fixtures load and cache; missing or
 * invalid files produce explicit ArtifactErrors — never a fallback.
 */
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { beforeEach, describe, expect, it, vi } from "vitest";
import {
  ArtifactError,
  clearArtifactCache,
  loadArtifact,
  type FetchFn,
} from "../src/lib/artifacts/loader";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "content-type": "application/json" },
  });
}

beforeEach(() => clearArtifactCache());

describe("loadArtifact (WF-04)", () => {
  it("loads and validates a real artifact fixture", async () => {
    const raw = JSON.parse(
      readFileSync(join(ROOT, "public/artifacts/manifest.json"), "utf-8"),
    );
    const fetchFn: FetchFn = vi.fn(async () => jsonResponse(raw));
    const manifest = await loadArtifact("manifest", fetchFn);
    expect(manifest.deployed_model).toBe("linear_svm");
    expect(manifest.dataset.n_clean).toBe(9628);
    expect(fetchFn).toHaveBeenCalledWith("/artifacts/manifest.json");
  });

  it("caches: second load does not refetch", async () => {
    const raw = JSON.parse(
      readFileSync(join(ROOT, "public/artifacts/metrics.json"), "utf-8"),
    );
    const fetchFn: FetchFn = vi.fn(async () => jsonResponse(raw));
    const a = await loadArtifact("metrics", fetchFn);
    const b = await loadArtifact("metrics", fetchFn);
    expect(a).toBe(b);
    expect(fetchFn).toHaveBeenCalledTimes(1);
  });

  it("missing file (404) is an explicit missing error", async () => {
    const fetchFn: FetchFn = async () => jsonResponse({}, 404);
    await expect(loadArtifact("model", fetchFn)).rejects.toMatchObject({
      name: "ArtifactError",
      reason: "missing",
    });
  });

  it("schema-invalid JSON is an explicit invalid error", async () => {
    const fetchFn: FetchFn = async () =>
      jsonResponse({ schema_version: 99, deployed_model: 42 });
    const err = await loadArtifact("manifest", fetchFn).catch(
      (e: unknown) => e,
    );
    expect(err).toBeInstanceOf(ArtifactError);
    expect((err as ArtifactError).reason).toBe("invalid");
  });

  it("non-JSON response is invalid, network failure is network", async () => {
    const badJson: FetchFn = async () => new Response("<html>nope</html>");
    await expect(loadArtifact("metrics", badJson)).rejects.toMatchObject({
      reason: "invalid",
    });
    clearArtifactCache();
    const down: FetchFn = async () => {
      throw new Error("offline");
    };
    await expect(loadArtifact("metrics", down)).rejects.toMatchObject({
      reason: "network",
    });
  });

  it("failures are evicted so a retry can succeed", async () => {
    const raw = JSON.parse(
      readFileSync(join(ROOT, "public/artifacts/manifest.json"), "utf-8"),
    );
    let calls = 0;
    const flaky: FetchFn = async () =>
      ++calls === 1 ? jsonResponse({}, 500) : jsonResponse(raw);
    await expect(loadArtifact("manifest", flaky)).rejects.toBeInstanceOf(
      ArtifactError,
    );
    const ok = await loadArtifact("manifest", flaky);
    expect(ok.deployed_model).toBe("linear_svm");
  });
});
