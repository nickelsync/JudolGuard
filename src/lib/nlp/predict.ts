/**
 * Compatibility shim: inference moved to classifier.ts in Phase 4 (WF-06).
 * Kept so existing imports (parity test) keep working unchanged.
 */
export { predict, predictNb } from "./classifier";
export type { Contribution, Prediction } from "./classifier";
