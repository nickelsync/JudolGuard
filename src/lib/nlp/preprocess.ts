/**
 * P-full preprocessing, exact TypeScript mirror of ml/pipeline/preprocess.py
 * (RULES §3 parity). Pure functions, no runtime dependencies; all maps and
 * the step order come from the exported model.json preprocessing block.
 * Form normalization only — never keyword matching.
 */
import type { PreprocessingConfig } from "../artifacts/schema";

// Python str whitespace set (str.split / \s), which differs slightly from JS \s.
const WS =
  "\\t\\n\\v\\f\\r \\u001c-\\u001f\\u0085\\u00a0\\u1680\\u2000-\\u200a\\u2028\\u2029\\u202f\\u205f\\u3000";
const WORD = "[\\p{L}\\p{N}_]"; // mirrors Python (?u)\w

const HTML_RE = /<[^>]+>/g;
const URL_RE = new RegExp(`https?://[^${WS}]+|www\\.[^${WS}]+`, "gi");
const MENTION_RE = new RegExp(`@${WORD}+`, "gu");
const SEPARATOR_RUN_RE = new RegExp(
  `(?<!${WORD})(?:${WORD}[._-]){2,}${WORD}(?!${WORD})`,
  "gu",
);
const SPACED_RUN_RE = new RegExp(
  `(?<!${WORD})(?:${WORD} ){2,}${WORD}(?!${WORD})`,
  "gu",
);
const TOKEN_RUN_RE = new RegExp(`${WORD}+`, "gu");
const WS_RUN_RE = new RegExp(`[${WS}]+`, "g");
const WS_SPLIT_RE = new RegExp(`[${WS}]+`);
const WS_TRIM_RE = new RegExp(`^[${WS}]+|[${WS}]+$`, "g");
const AMOUNT_RE = /^[\p{Nd}]+(?:[.,][\p{Nd}]+)?(?:rb|ribu|jt|juta|k|m)?$/u;
const TRAILING_DIGITS_RE = /^(.*?)([\p{Nd}]{2,})$/u;
const HAS_DIGIT_RE = /\p{N}/u;
const HAS_ALPHA_RE = /\p{L}/u;

export function splitWhitespace(text: string): string[] {
  return text.split(WS_SPLIT_RE);
}

function mapChars(s: string, map: Record<string, string>): string {
  return [...s].map((c) => map[c] ?? c).join("");
}

function casefold(s: string): string {
  // Python str.casefold() vs JS toLowerCase(): ß -> ss, final sigma ς -> σ.
  return s.toLowerCase().replace(/ß/g, "ss").replace(/ς/g, "σ");
}

function separatorJoin(s: string): string {
  s = s.replace(SEPARATOR_RUN_RE, (m) => m.replace(/[._-]/g, ""));
  return s.replace(SPACED_RUN_RE, (m) => m.replace(/ /g, ""));
}

function leetToken(token: string, leetMap: Record<string, string>): string {
  if (!HAS_DIGIT_RE.test(token) || !HAS_ALPHA_RE.test(token)) return token;
  if (AMOUNT_RE.test(token)) return token;
  const trailing = TRAILING_DIGITS_RE.exec(token);
  if (trailing) {
    // Brand-like trailing digits are kept, head is leet-mapped.
    return mapChars(trailing[1], leetMap) + trailing[2];
  }
  return mapChars(token, leetMap);
}

function stripPunct(w: string): string {
  return w.replace(/^[.,!?;:]+/, "").replace(/[.,!?;:]+$/, "");
}

export function preprocess(text: string, cfg: PreprocessingConfig): string {
  let s = text ?? "";
  const stopwords = new Set(cfg.stopwords);
  for (const step of cfg.steps) {
    switch (step) {
      case "unicode_nfkc":
        s = s.normalize("NFKC");
        break;
      case "homoglyph_map":
        s = mapChars(s, cfg.homoglyph_map);
        break;
      case "strip_html":
        s = s.replace(HTML_RE, " ");
        break;
      case "url_token":
        s = s.replace(URL_RE, ` ${cfg.url_token} `);
        break;
      case "mention_token":
        s = s.replace(MENTION_RE, ` ${cfg.mention_token} `);
        break;
      case "casefold":
        s = casefold(s);
        break;
      case "separator_join":
        s = separatorJoin(s);
        break;
      case "leet_map":
        s = s.replace(TOKEN_RUN_RE, (t) => leetToken(t, cfg.leet_map));
        break;
      case "slang_map":
        if (Object.keys(cfg.normalization_map).length > 0) {
          s = s.replace(TOKEN_RUN_RE, (t) => cfg.normalization_map[t] ?? t);
        }
        break;
      case "stopword_removal":
        s = splitWhitespace(s)
          .filter((w) => w !== "" && !stopwords.has(stripPunct(w)))
          .join(" ");
        break;
      case "collapse_ws":
        s = s.replace(WS_RUN_RE, " ").replace(WS_TRIM_RE, "");
        break;
      default:
        throw new Error(`unknown preprocessing step: ${step}`);
    }
  }
  return s;
}

/** Tokenization lives in tokenize.ts (WF-05); re-exported for compatibility. */
export { tokenize } from "./tokenize";
