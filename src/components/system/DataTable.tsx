import type { ReactNode } from "react";
import { cn } from "../../lib/utils";

export interface Column<Row> {
  key: string;
  header: string;
  align?: "left" | "right";
  render: (row: Row) => ReactNode;
}

/**
 * Hairline table with uppercase headers and tabular numbers (DESIGN §5).
 * Scrolls horizontally inside its own container on mobile (DESIGN §8).
 */
export function DataTable<Row>({
  columns,
  rows,
  rowKey,
  highlightKey,
  caption,
}: {
  columns: Column<Row>[];
  rows: Row[];
  rowKey: (row: Row) => string;
  /** Row rendered with a white left border (the deployed model). */
  highlightKey?: string;
  caption: string;
}) {
  return (
    <div className="overflow-x-auto">
      <table className="w-full min-w-[560px] border-collapse text-sm">
        <caption className="sr-only">{caption}</caption>
        <thead>
          <tr className="border-b border-border">
            {columns.map((col) => (
              <th
                key={col.key}
                scope="col"
                className={cn(
                  "sticky top-0 bg-surface px-4 py-3 text-[11px] font-medium uppercase tracking-[0.08em] text-faint",
                  col.align === "right" ? "text-right" : "text-left",
                )}
              >
                {col.header}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => {
            const key = rowKey(row);
            const highlighted = key === highlightKey;
            return (
              <tr
                key={key}
                className={cn(
                  "border-b border-border last:border-b-0 hover:bg-surface-2",
                  highlighted && "shadow-[inset_2px_0_0_var(--primary)]",
                )}
              >
                {columns.map((col) => (
                  <td
                    key={col.key}
                    className={cn(
                      "tabular px-4 py-3 text-muted",
                      col.align === "right" && "text-right",
                      highlighted && "text-text",
                    )}
                  >
                    {col.render(row)}
                  </td>
                ))}
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
