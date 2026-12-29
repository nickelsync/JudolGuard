import type { ReactNode } from "react";
import { cn } from "../../lib/utils";

/**
 * Framed panel with blueprint grid and corner brackets (DESIGN §5).
 * Reserved for the main detector panel in Phase 5.
 */
export function CrosshairPanel({
  children,
  className,
}: {
  children: ReactNode;
  className?: string;
}) {
  const corner = "pointer-events-none absolute h-4 w-4 border-border-strong";
  return (
    <div
      className={cn(
        "bg-blueprint relative rounded-frame border-2 border-border-strong bg-surface",
        className,
      )}
    >
      <span
        aria-hidden
        className={cn(corner, "left-2 top-2 border-l-2 border-t-2")}
      />
      <span
        aria-hidden
        className={cn(corner, "right-2 top-2 border-r-2 border-t-2")}
      />
      <span
        aria-hidden
        className={cn(corner, "bottom-2 left-2 border-b-2 border-l-2")}
      />
      <span
        aria-hidden
        className={cn(corner, "bottom-2 right-2 border-b-2 border-r-2")}
      />
      {children}
    </div>
  );
}
