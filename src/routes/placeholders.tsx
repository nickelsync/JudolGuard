import { Link } from "react-router-dom";
import { PagePlaceholder } from "../components/layout/PagePlaceholder";
import { Button } from "../components/ui/button";

/** 404 page. Feature pages live in their own route modules (Phase 5). */
export function NotFound() {
  return (
    <PagePlaceholder
      eyebrow="404"
      title="This page does not exist"
      description="The route you asked for is not part of JudolGuard. The detector, dataset, experiments, and model pages are one click away."
      phase="Not found"
      reads="—"
    >
      <div className="mt-8">
        <Link to="/">
          <Button variant="primary" className="min-h-[44px]">
            Back to home
          </Button>
        </Link>
      </div>
    </PagePlaceholder>
  );
}
