import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { Shield } from "lucide-react";

export function Footer() {
  // Offline behavior (CF-10): artifacts are cached in memory after first
  // load, so prediction keeps working offline in this tab. No service
  // worker in v1 — a deliberate, recorded decision (see Phase 5 report).
  const [online, setOnline] = useState(
    typeof navigator === "undefined" ? true : navigator.onLine,
  );
  useEffect(() => {
    const update = () => setOnline(navigator.onLine);
    window.addEventListener("online", update);
    window.addEventListener("offline", update);
    return () => {
      window.removeEventListener("online", update);
      window.removeEventListener("offline", update);
    };
  }, []);
  return (
    <footer className="border-t border-border">
      <div className="mx-auto grid max-w-container gap-8 px-4 py-10 sm:px-6 md:grid-cols-[1fr_auto]">
        <div className="max-w-xl">
          <p className="flex items-center gap-2 text-sm font-medium text-text">
            <Shield size={16} strokeWidth={1.5} aria-hidden />
            JudolGuard
          </p>
          <p className="mt-3 text-sm text-muted">
            A Data Mining course project. The classifier is trained by the team
            (TF-IDF + Linear SVM) and runs entirely in your browser — no text
            leaves this page during prediction.
          </p>
          <p className="mt-3 text-xs leading-relaxed text-faint">
            Data: Ekaputra (2026),{" "}
            <span className="font-mono">
              0xRafie/indonesian-gambling-multimodal-dataset
            </span>{" "}
            on Hugging Face (dataset-card metadata cc-by-nc-4.0; README text CC
            BY 4.0 — both cited, academic use), combined with the uploaded
            JudolGuardData template-generated obfuscated texts. Results are
            scoped to these datasets and are not legal evidence; human review is
            needed before acting on any prediction.
          </p>
        </div>
        <nav aria-label="Footer" className="flex flex-col gap-2 text-sm">
          {[
            ["/detect", "Detect"],
            ["/preprocessing", "Preprocessing"],
            ["/dataset", "Dataset"],
            ["/experiments", "Experiments"],
            ["/models", "Models"],
            ["/about", "About"],
          ].map(([to, label]) => (
            <Link
              key={to}
              to={to}
              className="inline-flex min-h-[44px] items-center text-muted hover:text-text"
            >
              {label}
            </Link>
          ))}
        </nav>
      </div>
      <div className="border-t border-border">
        <div className="mx-auto flex max-w-container flex-wrap items-center justify-between gap-2 px-4 py-3 text-[11px] uppercase tracking-[0.08em] text-faint sm:px-6">
          <span>Model trained locally · inference in browser</span>
          <span aria-live="polite">
            {online
              ? "Online · artifacts cached in memory"
              : "Offline · cached artifacts still work in this tab"}
          </span>
          <span>Not legal evidence</span>
        </div>
      </div>
    </footer>
  );
}
