import { Component, type ErrorInfo, type ReactNode } from "react";
import { ErrorState } from "../system/primitives";

export class ErrorBoundary extends Component<
  { children: ReactNode },
  { error: Error | null }
> {
  state: { error: Error | null } = { error: null };

  static getDerivedStateFromError(error: Error) {
    return { error };
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error("JudolGuard render error", error, info.componentStack);
  }

  render() {
    if (this.state.error) {
      return (
        <div className="mx-auto max-w-container px-4 py-16 sm:px-6">
          <ErrorState
            title="Something broke while rendering this page"
            description="Predictions are disabled until the page reloads cleanly. No fallback classifier is used."
            onRetry={() => window.location.reload()}
          />
        </div>
      );
    }
    return this.props.children;
  }
}
