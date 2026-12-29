import type { ReactNode } from "react";
import { Card } from "../ui/card";
import { Skeleton } from "../ui/skeleton";
import { EmptyState, ErrorState } from "./primitives";

/**
 * Loading / error / empty states for data-driven views (CF-10).
 * A missing or invalid artifact is an explicit error with retry —
 * never a silent fallback (RULES §1).
 */
export function ArtifactGate<T>({
  state,
  artifactLabel,
  isEmpty,
  emptyTitle = "Nothing to show yet",
  emptyDescription,
  children,
}: {
  state:
    | { status: "loading"; data: null; error: null; retry: () => void }
    | { status: "ready"; data: T; error: null; retry: () => void }
    | { status: "error"; data: null; error: Error; retry: () => void };
  artifactLabel: string;
  isEmpty?: (data: T) => boolean;
  emptyTitle?: string;
  emptyDescription?: string;
  children: (data: T) => ReactNode;
}) {
  if (state.status === "loading") {
    return (
      <Card className="flex flex-col gap-4 p-6" aria-busy="true">
        <p className="text-[11px] font-medium uppercase tracking-[0.08em] text-faint">
          Loading {artifactLabel}…
        </p>
        <Skeleton className="h-8 w-56" />
        <Skeleton className="h-4 w-full" />
        <Skeleton className="h-4 w-2/3" />
        <Skeleton className="h-40 w-full" />
      </Card>
    );
  }
  if (state.status === "error") {
    return (
      <Card>
        <ErrorState
          title={`Artifacts not found — ${artifactLabel} unavailable`}
          description={`${state.error.message}. Predictions and numbers from this artifact are disabled; there is no fallback.`}
          onRetry={state.retry}
        />
      </Card>
    );
  }
  const data = state.data;
  if (isEmpty?.(data)) {
    return (
      <Card>
        <EmptyState title={emptyTitle} description={emptyDescription} />
      </Card>
    );
  }
  return <>{children(data)}</>;
}
