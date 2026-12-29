/**
 * Minimal RFC-4180-style CSV parse/serialize for Batch + Experiment export.
 * Parsing happens entirely in the browser (RULES §7.4); export cells are
 * formula-injection-safe. No dependency needed for this size of file
 * (≤5 MB / ≤5,000 rows enforced by the caller).
 */

export interface ParsedCsv {
  headers: string[];
  /** Row objects keyed by header; missing cells become "". */
  rows: Array<Record<string, string>>;
}

/** Parse CSV text with a required header row. Handles BOM, CRLF, quotes. */
export function parseCsv(text: string): ParsedCsv {
  const src = text.replace(/^\uFEFF/, "");
  const table: string[][] = [];
  let row: string[] = [];
  let cell = "";
  let inQuotes = false;
  for (let i = 0; i < src.length; i++) {
    const ch = src[i];
    if (inQuotes) {
      if (ch === '"') {
        if (src[i + 1] === '"') {
          cell += '"';
          i++;
        } else {
          inQuotes = false;
        }
      } else {
        cell += ch;
      }
    } else if (ch === '"' && cell === "") {
      inQuotes = true;
    } else if (ch === ",") {
      row.push(cell);
      cell = "";
    } else if (ch === "\n" || ch === "\r") {
      if (ch === "\r" && src[i + 1] === "\n") i++;
      row.push(cell);
      cell = "";
      table.push(row);
      row = [];
    } else {
      cell += ch;
    }
  }
  if (cell !== "" || row.length > 0) {
    row.push(cell);
    table.push(row);
  }
  const nonEmpty = table.filter((r) => r.some((c) => c.trim() !== ""));
  if (nonEmpty.length === 0) return { headers: [], rows: [] };
  const headers = nonEmpty[0].map((h, i) => h.trim() || `column_${i + 1}`);
  const rows = nonEmpty.slice(1).map((cells) => {
    const obj: Record<string, string> = {};
    headers.forEach((h, i) => {
      obj[h] = cells[i] ?? "";
    });
    return obj;
  });
  return { headers, rows };
}

const FORMULA_START = /^[=+\-@\t\r]/;

/**
 * Escape one cell for export: prefix formula-like cells with a single
 * quote (RULES §7.4) and quote when the value contains , " or newline.
 * Numbers pass through untouched so scores stay numeric in Excel.
 */
export function escapeCsvCell(value: string | number): string {
  if (typeof value === "number") return String(value);
  let v = value;
  if (FORMULA_START.test(v)) v = `'${v}`;
  if (/[",\n\r]/.test(v)) v = `"${v.replace(/"/g, '""')}"`;
  return v;
}

/** Serialize rows (arrays aligned with headers) to CSV text with CRLF. */
export function toCsv(
  headers: string[],
  rows: Array<Array<string | number>>,
): string {
  const lines = [headers, ...rows].map((r) =>
    r.map((c) => escapeCsvCell(c)).join(","),
  );
  // BOM so Excel opens UTF-8 Indonesian text correctly.
  return "\uFEFF" + lines.join("\r\n") + "\r\n";
}

/** Trigger a browser download of generated CSV text. */
export function downloadCsv(filename: string, csvText: string): void {
  const blob = new Blob([csvText], { type: "text/csv;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}
