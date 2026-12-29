/**
 * Concentric-ring gauge with a sweep line while analyzing (DESIGN §5/§9).
 * Model v2: the center number is the calibrated promotion probability in
 * percent (Platt scaling); the raw SVM margin is shown beside the gauge.
 * Ring color carries meaning only: red promotion, green non-promotion,
 * neutral while idle.
 */
export function RadarGauge({
  score,
  probability = null,
  state,
  size = 180,
}: {
  score: number | null;
  probability?: number | null;
  state: "idle" | "analyzing" | "promotion" | "non-promotion";
  size?: number;
}) {
  const ring =
    state === "promotion"
      ? "var(--danger)"
      : state === "non-promotion"
        ? "var(--success)"
        : "var(--border-strong)";
  const label =
    state === "idle"
      ? "No text analyzed yet"
      : state === "analyzing"
        ? "Analyzing"
        : probability !== null
          ? `Calibrated promotion probability ${(probability * 100).toFixed(0)} percent, ${
              state === "promotion" ? "promotion" : "non-promotion"
            } verdict`
          : `Model score ${score?.toFixed(2)}, ${
              state === "promotion" ? "promotion side" : "non-promotion side"
            }`;
  return (
    <div
      role="img"
      aria-label={label}
      className="relative shrink-0"
      style={{ width: size, height: size }}
    >
      <svg viewBox="0 0 100 100" className="h-full w-full" aria-hidden="true">
        {[46, 36, 26].map((r) => (
          <circle
            key={r}
            cx="50"
            cy="50"
            r={r}
            fill="none"
            stroke={r === 46 ? ring : "var(--grid-line)"}
            strokeWidth={r === 46 ? 1.4 : 1}
          />
        ))}
        <line x1="50" y1="2" x2="50" y2="98" stroke="var(--grid-line)" />
        <line x1="2" y1="50" x2="98" y2="50" stroke="var(--grid-line)" />
        {state === "analyzing" ? (
          <g className="radar-sweep" style={{ transformOrigin: "50px 50px" }}>
            <line
              x1="50"
              y1="50"
              x2="50"
              y2="6"
              stroke="var(--text)"
              strokeWidth="1.2"
            />
          </g>
        ) : null}
      </svg>
      <div className="absolute inset-0 flex flex-col items-center justify-center">
        <span className="tabular text-3xl font-medium tracking-[-0.02em] text-text">
          {score === null
            ? "—"
            : probability !== null
              ? `${(probability * 100).toFixed(probability * 100 >= 99.5 || probability * 100 <= 0.5 ? 1 : 0)}%`
              : score.toFixed(2)}
        </span>
        <span className="text-[10px] font-medium uppercase tracking-[0.08em] text-faint">
          {probability !== null ? "Promotion probability" : "Model score"}
        </span>
      </div>
    </div>
  );
}
