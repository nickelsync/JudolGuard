import { lazy, Suspense, useEffect } from "react";
import { Route, Routes, useLocation } from "react-router-dom";
import { ErrorBoundary } from "./components/layout/ErrorBoundary";
import { Footer } from "./components/layout/Footer";
import { TopNav } from "./components/layout/TopNav";
import { Skeleton } from "./components/ui/skeleton";
import { NotFound } from "./routes/placeholders";

// Code-splitting per route (Phase 5): each feature page loads on demand.
const Home = lazy(() =>
  import("./routes/Home").then((m) => ({ default: m.Home })),
);
const Detect = lazy(() =>
  import("./routes/Detect").then((m) => ({ default: m.Detect })),
);
const Preprocessing = lazy(() =>
  import("./routes/Preprocessing").then((m) => ({
    default: m.Preprocessing,
  })),
);
const Dataset = lazy(() =>
  import("./routes/Dataset").then((m) => ({ default: m.Dataset })),
);
const Experiments = lazy(() =>
  import("./routes/Experiments").then((m) => ({ default: m.Experiments })),
);
const Models = lazy(() =>
  import("./routes/Models").then((m) => ({ default: m.Models })),
);
const About = lazy(() =>
  import("./routes/About").then((m) => ({ default: m.About })),
);

// Dev-only gallery: excluded from production builds (WF-03).
const DevComponents = import.meta.env.DEV
  ? lazy(() =>
      import("./routes/DevComponents").then((m) => ({
        default: m.DevComponents,
      })),
    )
  : null;

function ScrollToTop() {
  const { pathname } = useLocation();
  useEffect(() => {
    window.scrollTo({ top: 0 });
  }, [pathname]);
  return null;
}

function RouteFallback() {
  return (
    <div
      className="mx-auto flex max-w-container flex-col gap-4 px-4 py-14 sm:px-6"
      aria-busy="true"
      aria-label="Loading page"
    >
      <Skeleton className="h-4 w-40" />
      <Skeleton className="h-12 w-2/3" />
      <Skeleton className="h-4 w-1/2" />
      <Skeleton className="h-64 w-full" />
    </div>
  );
}

export function App() {
  return (
    <div className="flex min-h-screen flex-col bg-bg">
      <a
        href="#main"
        className="sr-only focus:not-sr-only focus:absolute focus:left-4 focus:top-4 focus:z-50 focus:rounded focus:bg-primary focus:px-4 focus:py-2 focus:text-sm focus:font-medium focus:text-primary-fg"
      >
        Skip to content
      </a>
      <TopNav />
      <main id="main" className="flex-1">
        <ErrorBoundary>
          <ScrollToTop />
          <Suspense fallback={<RouteFallback />}>
            <Routes>
              <Route path="/" element={<Home />} />
              <Route path="/detect" element={<Detect />} />
              <Route path="/preprocessing" element={<Preprocessing />} />
              <Route path="/dataset" element={<Dataset />} />
              <Route path="/experiments" element={<Experiments />} />
              <Route path="/models" element={<Models />} />
              <Route path="/about" element={<About />} />
              {DevComponents ? (
                <Route path="/dev/components" element={<DevComponents />} />
              ) : null}
              <Route path="*" element={<NotFound />} />
            </Routes>
          </Suspense>
        </ErrorBoundary>
      </main>
      <Footer />
    </div>
  );
}
