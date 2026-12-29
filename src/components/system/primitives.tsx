import type { ReactNode } from "react";
import { AlertTriangle, Inbox, RotateCcw } from "lucide-react";
import { cn } from "../../lib/utils";
import { Button } from "../ui/button";

/** Tiny uppercase label with a leading dot (DESIGN §5). */
export function Eyebrow({
  children,
  className,
}: {
  children: ReactNode;
  className?: string;
}) {
  return (
    <p
      className={cn(
        "flex items-center gap-2 text-[11px] font-medium uppercase tracking-[0.08em] text-faint",
        className,
      )}
    >
      <span aria-hidden="true" className="h-1 w-1 rounded-full bg-faint" />
      {children}
    </p>
  );
}

export type ChipTone = "success" | "danger" | "warning" | "neutral";

const CHIP_TONES: Record<ChipTone, string> = {
  success: "bg-success-bg text-success",
  danger: "bg-danger-bg text-danger",
  warning: "bg-warning-bg text-warning",
  neutral: "bg-surface-2 text-muted",
};

/** Tiny uppercase status label; always paired with text, never color alone. */
export function StatusChip({
  tone = "neutral",
  children,
  className,
}: {
  tone?: ChipTone;
  children: ReactNode;
  className?: string;
}) {
  return (
    <span
      className={cn(
        "inline-flex items-center gap-1.5 rounded-[2px] px-2 py-0.5 text-[10px] font-medium uppercase tracking-[0.08em]",
        CHIP_TONES[tone],
        className,
      )}
    >
      {children}
    </span>
  );
}

/** Thin status footer inside a panel (DESIGN §5). */
export function StatusBar({
  left,
  right,
  tone = "success",
}: {
  left: ReactNode;
  right: ReactNode;
  tone?: ChipTone;
}) {
  return (
    <div className="flex flex-wrap items-center justify-between gap-2 border-t border-border px-4 py-2.5 text-[11px] uppercase tracking-[0.08em] text-faint">
      <span>{left}</span>
      <span
        className={cn(
          "font-medium",
          tone === "success" && "text-success",
          tone === "danger" && "text-danger",
          tone === "warning" && "text-warning",
          tone === "neutral" && "text-muted",
        )}
      >
        {right}
      </span>
    </div>
  );
}

export interface Segment {
  value: number;
  /** CSS color (token var) for this segment's ticks. */
  color: string;
  label: string;
}

/**
 * Row of thin ticks showing a distribution (class split, score margin).
 * The accessible name carries the numbers; ticks are decoration.
 */
export function SegmentedBar({
  segments,
  ticks = 48,
  ariaLabel,
}: {
  segments: Segment[];
  ticks?: number;
  ariaLabel: string;
}) {
  const total = segments.reduce((s, x) => s + x.value, 0) || 1;
  const cells: string[] = [];
  let assigned = 0;
  segments.forEach((seg, i) => {
    const count =
      i === segments.length - 1
        ? ticks - assigned
        : Math.round((seg.value / total) * ticks);
    assigned += count;
    for (let j = 0; j < count; j++) cells.push(seg.color);
  });
  return (
    <div role="img" aria-label={ariaLabel} className="flex gap-[3px]">
      {cells.map((color, i) => (
        <span
          key={i}
          aria-hidden="true"
          className="h-4 w-[3px] shrink-0 rounded-[1px]"
          style={{ background: color }}
        />
      ))}
    </div>
  );
}

export function EmptyState({
  title,
  description,
}: {
  title: string;
  description?: string;
}) {
  return (
    <div className="flex flex-col items-center gap-2 px-6 py-12 text-center">
      <Inbox size={20} strokeWidth={1.5} className="text-faint" aria-hidden />
      <p className="text-sm font-medium text-text">{title}</p>
      {description ? (
        <p className="max-w-sm text-sm text-muted">{description}</p>
      ) : null}
    </div>
  );
}

export function ErrorState({
  title,
  description,
  onRetry,
}: {
  title: string;
  description?: string;
  onRetry?: () => void;
}) {
  return (
    <div
      role="alert"
      className="flex flex-col items-center gap-2 px-6 py-12 text-center"
    >
      <AlertTriangle
        size={20}
        strokeWidth={1.5}
        className="text-danger"
        aria-hidden
      />
      <p className="text-sm font-medium text-text">{title}</p>
      {description ? (
        <p className="max-w-md text-sm text-muted">{description}</p>
      ) : null}
      {onRetry ? (
        <Button variant="outline" size="sm" onClick={onRetry} className="mt-2">
          <RotateCcw size={14} strokeWidth={1.5} aria-hidden />
          Retry
        </Button>
      ) : null}
    </div>
  );
}
