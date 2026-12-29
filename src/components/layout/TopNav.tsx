import { useState } from "react";
import { Link, NavLink } from "react-router-dom";
import { Menu, Shield, X } from "lucide-react";
import { cn } from "../../lib/utils";
import { Button } from "../ui/button";

const LINKS = [
  { to: "/", label: "Home", end: true },
  { to: "/detect", label: "Detect", end: false },
  { to: "/dataset", label: "Dataset", end: false },
  { to: "/experiments", label: "Experiments", end: false },
  { to: "/models", label: "Models", end: false },
  { to: "/about", label: "About", end: false },
];

function Logo() {
  return (
    <Link to="/" className="flex items-center gap-2 text-text">
      <Shield size={18} strokeWidth={1.5} aria-hidden />
      <span className="text-sm font-medium tracking-[-0.01em]">JudolGuard</span>
    </Link>
  );
}

export function TopNav() {
  const [open, setOpen] = useState(false);
  return (
    <header className="sticky top-0 z-40 border-b border-border bg-bg/95">
      <div className="mx-auto flex h-16 max-w-container items-center justify-between gap-4 px-4 sm:px-6">
        <div className="flex items-center gap-8">
          <Logo />
          <nav
            aria-label="Primary"
            className="hidden items-center gap-6 lg:flex"
          >
            {LINKS.map((link) => (
              <NavLink
                key={link.to}
                to={link.to}
                end={link.end}
                className={({ isActive }) =>
                  cn(
                    "text-xs transition-colors duration-150",
                    isActive ? "text-text" : "text-muted hover:text-text",
                  )
                }
              >
                {link.label}
              </NavLink>
            ))}
          </nav>
        </div>
        <div className="hidden items-center gap-3 lg:flex">
          <Link to="/about">
            <Button variant="outline" size="sm">
              Documentation
            </Button>
          </Link>
          <Link to="/detect">
            <Button variant="primary" size="sm">
              Try detector
            </Button>
          </Link>
        </div>
        <button
          type="button"
          className="flex h-11 w-11 items-center justify-center text-text lg:hidden"
          aria-expanded={open}
          aria-label={open ? "Close menu" : "Open menu"}
          onClick={() => setOpen((v) => !v)}
        >
          {open ? (
            <X size={20} strokeWidth={1.5} aria-hidden />
          ) : (
            <Menu size={20} strokeWidth={1.5} aria-hidden />
          )}
        </button>
      </div>

      {open ? (
        <div className="border-t border-border bg-bg lg:hidden">
          <nav
            aria-label="Mobile"
            className="mx-auto max-w-container px-4 py-3 sm:px-6"
          >
            {[
              ...LINKS,
              { to: "/preprocessing", label: "Preprocessing", end: false },
            ].map((link) => (
              <NavLink
                key={link.to}
                to={link.to}
                end={link.end}
                onClick={() => setOpen(false)}
                className={({ isActive }) =>
                  cn(
                    "flex min-h-11 items-center border-b border-border text-sm last:border-b-0",
                    isActive ? "text-text" : "text-muted",
                  )
                }
              >
                {link.label}
              </NavLink>
            ))}
            <div className="flex gap-3 py-4">
              <Link
                to="/about"
                onClick={() => setOpen(false)}
                className="flex-1"
              >
                <Button variant="outline" className="w-full">
                  Documentation
                </Button>
              </Link>
              <Link
                to="/detect"
                onClick={() => setOpen(false)}
                className="flex-1"
              >
                <Button variant="primary" className="w-full">
                  Try detector
                </Button>
              </Link>
            </div>
          </nav>
        </div>
      ) : null}
    </header>
  );
}
