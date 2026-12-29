/**
 * Artifact layer (WF-04): the only path components may use to reach
 * /artifacts/*.json (RULES §4.3). Every file is zod-validated at load and
 * cached in memory. A missing or invalid artifact is an explicit error —
 * prediction stays disabled, there is no fallback (RULES §1).
 */
import { z } from "zod";
import {
  artifactSchemas,
  type ArtifactName,
  type Manifest,
  type ModelArtifact,
} from "./schema";

export type ArtifactKey =
  | "manifest"
  | "model"
  | "nb_model"
  | "metrics"
  | "experiments"
  | "dataset_stats"
  | "golden_tests"
  | "error_analysis";

const FILE_OF: Record<ArtifactKey, ArtifactName> = {
  manifest: "manifest.json",
  model: "model.json",
  nb_model: "nb_model.json",
  metrics: "metrics.json",
  experiments: "experiments.json",
  dataset_stats: "dataset_stats.json",
  golden_tests: "golden_tests.json",
  error_analysis: "error_analysis.json",
};

interface ArtifactDataMap {
  manifest: z.infer<(typeof artifactSchemas)["manifest.json"]>;
  model: z.infer<(typeof artifactSchemas)["model.json"]>;
  nb_model: z.infer<(typeof artifactSchemas)["nb_model.json"]>;
  metrics: z.infer<(typeof artifactSchemas)["metrics.json"]>;
  experiments: z.infer<(typeof artifactSchemas)["experiments.json"]>;
  dataset_stats: z.infer<(typeof artifactSchemas)["dataset_stats.json"]>;
  golden_tests: z.infer<(typeof artifactSchemas)["golden_tests.json"]>;
  error_analysis: z.infer<(typeof artifactSchemas)["error_analysis.json"]>;
}

export type ArtifactData<K extends ArtifactKey> = ArtifactDataMap[K];

export class ArtifactError extends Error {
  readonly key: ArtifactKey;
  readonly reason: "missing" | "invalid" | "network";
  constructor(
    key: ArtifactKey,
    reason: ArtifactError["reason"],
    detail: string,
  ) {
    super(`Artifact ${FILE_OF[key]} ${reason}: ${detail}`);
    this.name = "ArtifactError";
    this.key = key;
    this.reason = reason;
  }
}

export type FetchFn = (url: string) => Promise<Response>;

const cache = new Map<ArtifactKey, Promise<unknown>>();

/** Test-only: drop the in-memory cache between cases. */
export function clearArtifactCache(): void {
  cache.clear();
}

async function fetchAndValidate<K extends ArtifactKey>(
  key: K,
  fetchFn: FetchFn,
): Promise<ArtifactData<K>> {
  const file = FILE_OF[key];
  let res: Response;
  try {
    res = await fetchFn(`/artifacts/${file}`);
  } catch (err) {
    throw new ArtifactError(key, "network", String(err));
  }
  if (!res.ok) {
    throw new ArtifactError(key, "missing", `HTTP ${res.status}`);
  }
  let raw: unknown;
  try {
    raw = await res.json();
  } catch {
    throw new ArtifactError(key, "invalid", "response is not valid JSON");
  }
  const parsed = artifactSchemas[file].safeParse(raw);
  if (!parsed.success) {
    throw new ArtifactError(
      key,
      "invalid",
      parsed.error.issues
        .slice(0, 3)
        .map((i) => `${i.path.join(".")}: ${i.message}`)
        .join("; "),
    );
  }
  return parsed.data as ArtifactData<K>;
}

/**
 * Load (once) and validate an artifact. Concurrent and later calls share
 * the cached promise; failures are evicted so a retry can succeed.
 */
export function loadArtifact<K extends ArtifactKey>(
  key: K,
  fetchFn: FetchFn = (url) => fetch(url),
): Promise<ArtifactData<K>> {
  const hit = cache.get(key);
  if (hit) return hit as Promise<ArtifactData<K>>;
  const pending = fetchAndValidate(key, fetchFn).catch((err: unknown) => {
    cache.delete(key);
    throw err;
  });
  cache.set(key, pending);
  return pending;
}

export const loadManifest = (): Promise<Manifest> => loadArtifact("manifest");
export const loadModel = (): Promise<ModelArtifact> => loadArtifact("model");
export const loadNbModel = (): Promise<ModelArtifact> =>
  loadArtifact("nb_model");
