import { useCallback, useEffect, useState } from "react";
import { loadArtifact, type ArtifactData, type ArtifactKey } from "./loader";

export type ArtifactState<K extends ArtifactKey> =
  | { status: "loading"; data: null; error: null }
  | { status: "ready"; data: ArtifactData<K>; error: null }
  | { status: "error"; data: null; error: Error };

const LOADING = { status: "loading", data: null, error: null } as const;

/**
 * React hook over the cached artifact loader. Error state is explicit:
 * callers must show it and keep prediction disabled (RULES §1).
 */
export function useArtifact<K extends ArtifactKey>(
  key: K,
): ArtifactState<K> & { retry: () => void } {
  const [attempt, setAttempt] = useState(0);
  const [settled, setSettled] = useState<{
    key: K;
    attempt: number;
    state: ArtifactState<K>;
  } | null>(null);

  useEffect(() => {
    let cancelled = false;
    loadArtifact(key).then(
      (data) => {
        if (!cancelled) {
          setSettled({
            key,
            attempt,
            state: { status: "ready", data, error: null },
          });
        }
      },
      (err: unknown) => {
        if (!cancelled) {
          setSettled({
            key,
            attempt,
            state: {
              status: "error",
              data: null,
              error: err instanceof Error ? err : new Error(String(err)),
            },
          });
        }
      },
    );
    return () => {
      cancelled = true;
    };
  }, [key, attempt]);

  const retry = useCallback(() => setAttempt((a) => a + 1), []);
  const state =
    settled && settled.key === key && settled.attempt === attempt
      ? settled.state
      : LOADING;
  return { ...state, retry };
}
