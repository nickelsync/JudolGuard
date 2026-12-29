import type { ReactNode } from "react";
import { Eyebrow, StatusChip } from "../system/primitives";

/**
 * Phase 4 placeholder shell for pages whose features land in Phase 5.
 * States plainly what will live here and what it will read — no fake data.
 */
export function PagePlaceholder({
  eyebrow,
  title,
  description,
  phase,
  reads,
  children,
}: {
  eyebrow: string;
  title: string;
  description: string;
  phase: string;
  reads: string;
  children?: ReactNode;
}) {
  return (
    <div className="mx-auto max-w-container px-4 py-12 sm:px-6 sm:py-16">
      <Eyebrow>{eyebrow}</Eyebrow>
      <h1 className="mt-4 max-w-3xl text-4xl font-medium leading-[1.05] tracking-[-0.02em] text-text sm:text-5xl">
        {title}
      </h1>
      <p className="mt-4 max-w-2xl text-base text-muted">{description}</p>
      <div className="mt-6 flex flex-wrap items-center gap-3">
        <StatusChip tone="warning">{phase}</StatusChip>
        <span className="font-mono text-xs text-faint">reads {reads}</span>
      </div>
      {children}
    </div>
  );
}
