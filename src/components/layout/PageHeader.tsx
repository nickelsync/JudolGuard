import type { ReactNode } from "react";
import { Eyebrow } from "../system";

/** Eyebrow + H1 + lede used by every feature page (DESIGN §7). */
export function PageHeader({
  eyebrow,
  title,
  description,
  children,
}: {
  eyebrow: string;
  title: string;
  description: string;
  children?: ReactNode;
}) {
  return (
    <header className="py-10 sm:py-14">
      <Eyebrow>{eyebrow}</Eyebrow>
      <h1 className="mt-4 max-w-3xl text-4xl font-medium leading-[1.08] tracking-[-0.02em] text-text sm:text-5xl">
        {title}
      </h1>
      <p className="mt-4 max-w-2xl text-base text-muted">{description}</p>
      {children}
    </header>
  );
}

export function PageShell({ children }: { children: ReactNode }) {
  return (
    <div className="mx-auto max-w-container px-4 pb-16 sm:px-6">{children}</div>
  );
}
