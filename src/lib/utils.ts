/** Join class names, skipping falsy parts (shadcn-style cn, no dependency). */
export function cn(...parts: Array<string | false | null | undefined>): string {
  return parts.filter(Boolean).join(" ");
}

/** 9628 -> "9,628" (en-US grouping, matches artifact figures in docs). */
export function formatInt(n: number): string {
  return n.toLocaleString("en-US");
}

export function formatScore(n: number, digits = 4): string {
  return n.toFixed(digits);
}
