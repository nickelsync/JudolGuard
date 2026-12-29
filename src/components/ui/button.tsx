import { forwardRef, type ButtonHTMLAttributes } from "react";
import { cn } from "../../lib/utils";

/**
 * shadcn/ui-style Button, hand-written to our tokens. The shadcn CLI is
 * interactive and would scaffold its own theme variables over DESIGN.md §2,
 * so primitives live here directly (same API shape: variant + size).
 */
export type ButtonVariant = "primary" | "outline" | "ghost" | "danger";
export type ButtonSize = "sm" | "md" | "lg";

const VARIANTS: Record<ButtonVariant, string> = {
  primary: "bg-primary text-primary-fg hover:bg-chart-2 disabled:opacity-50",
  outline:
    "border border-outline/60 text-text hover:bg-surface-2 disabled:opacity-50",
  ghost: "text-muted hover:bg-surface-2 hover:text-text disabled:opacity-50",
  danger: "bg-danger-bg text-danger hover:bg-danger/20 disabled:opacity-50",
};

const SIZES: Record<ButtonSize, string> = {
  sm: "h-9 px-3 text-xs",
  md: "h-10 px-4 text-sm",
  lg: "h-11 px-5 text-sm",
};

export interface ButtonProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: ButtonVariant;
  size?: ButtonSize;
}

export const Button = forwardRef<HTMLButtonElement, ButtonProps>(
  function Button(
    { variant = "primary", size = "md", className, type = "button", ...props },
    ref,
  ) {
    return (
      <button
        ref={ref}
        type={type}
        className={cn(
          "inline-flex items-center justify-center gap-2 rounded font-medium transition-colors duration-150 disabled:pointer-events-none",
          VARIANTS[variant],
          SIZES[size],
          className,
        )}
        {...props}
      />
    );
  },
);
