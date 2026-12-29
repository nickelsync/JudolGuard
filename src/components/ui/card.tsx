import type { HTMLAttributes } from "react";
import { cn } from "../../lib/utils";

/** Hairline card on --surface (DESIGN §4). No shadows, ever. */
export function Card({ className, ...props }: HTMLAttributes<HTMLDivElement>) {
  return (
    <div
      className={cn("rounded border border-border bg-surface", className)}
      {...props}
    />
  );
}
