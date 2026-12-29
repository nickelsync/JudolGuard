import type { ReactNode } from "react";
import { Card } from "../ui/card";
import { Skeleton } from "../ui/skeleton";
import { StatusChip, type ChipTone } from "./primitives";

/**
 * Big-number stat card (DESIGN §5): icon + uppercase label top-left,
 * optional status chip top-right, hero number, caption, optional footer.
 */
export function StatCard({
  icon,
  label,
  value,
  caption,
  chip,
  chipTone = "neutral",
  footer,
}: {
  icon?: ReactNode;
  label: string;
  value: ReactNode;
  caption?: ReactNode;
  chip?: string;
  chipTone?: ChipTone;
  footer?: ReactNode;
}) {
  return (
    <Card className="flex flex-col gap-3 p-5">
      <div className="flex items-start justify-between gap-3">
        <p className="flex items-center gap-2 text-[11px] font-medium uppercase tracking-[0.08em] text-faint">
          {icon}
          {label}
        </p>
        {chip ? <StatusChip tone={chipTone}>{chip}</StatusChip> : null}
      </div>
      <p className="tabular text-[40px] font-medium leading-none tracking-[-0.02em] text-text">
        {value}
      </p>
      {caption ? <p className="text-sm text-muted">{caption}</p> : null}
      {footer ? <div className="mt-auto pt-1">{footer}</div> : null}
    </Card>
  );
}

export function StatCardSkeleton({ label }: { label: string }) {
  return (
    <Card className="flex flex-col gap-3 p-5" aria-busy="true">
      <p className="text-[11px] font-medium uppercase tracking-[0.08em] text-faint">
        {label}
      </p>
      <Skeleton className="h-10 w-32" />
      <Skeleton className="h-4 w-48" />
    </Card>
  );
}
