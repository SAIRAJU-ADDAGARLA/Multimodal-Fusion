import React from 'react';
import { cn } from '@/lib/utils';

export function Card({
  className,
  children,
}: {
  className?: string;
  children: React.ReactNode;
}) {
  return (
    <div
      className={cn(
        'rounded-2xl border border-border bg-card/90 p-5 shadow-sm backdrop-blur-sm transition-colors',
        className
      )}
    >
      {children}
    </div>
  );
}

export function Badge({
  variant = 'default',
  className,
  children,
}: {
  variant?: 'default' | 'teal' | 'navy' | 'amber' | 'red' | 'muted';
  className?: string;
  children: React.ReactNode;
}) {
  const styles: Record<string, string> = {
    default: 'bg-teal/10 text-teal-dark dark:text-teal-light border-teal/20',
    teal: 'bg-teal/15 text-teal-dark dark:text-teal-light border-teal/30',
    navy: 'bg-navy/10 text-navy dark:bg-sky-900/40 dark:text-sky-200 border-navy/20',
    amber: 'bg-amber-100 text-amber-900 dark:bg-amber-950/60 dark:text-amber-200 border-amber-300/60',
    red: 'bg-red-100 text-red-800 dark:bg-red-950/60 dark:text-red-200 border-red-300/60',
    muted: 'bg-muted text-muted-foreground border-border',
  };
  return (
    <span
      className={cn(
        'inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 text-xs font-medium',
        styles[variant],
        className
      )}
    >
      {children}
    </span>
  );
}

export function Button({
  variant = 'primary',
  size = 'md',
  className,
  ...props
}: React.ButtonHTMLAttributes<HTMLButtonElement> & {
  variant?: 'primary' | 'secondary' | 'outline' | 'danger' | 'ghost';
  size?: 'sm' | 'md' | 'lg';
}) {
  const variants: Record<string, string> = {
    primary: 'bg-navy text-white hover:bg-navy-light dark:bg-teal dark:hover:bg-teal-light',
    secondary: 'bg-teal text-white hover:bg-teal-dark',
    outline: 'border border-border bg-card text-foreground hover:bg-muted',
    danger: 'border border-red-300 bg-red-50 text-red-700 hover:bg-red-100 dark:bg-red-950/40 dark:text-red-300',
    ghost: 'text-muted-foreground hover:bg-muted hover:text-foreground',
  };
  const sizes: Record<string, string> = {
    sm: 'px-3 py-1.5 text-xs',
    md: 'px-4 py-2 text-sm',
    lg: 'px-6 py-2.5 text-sm font-semibold',
  };
  return (
    <button
      className={cn(
        'inline-flex items-center justify-center gap-2 rounded-xl font-medium transition disabled:cursor-not-allowed disabled:opacity-50',
        variants[variant],
        sizes[size],
        className
      )}
      {...props}
    />
  );
}

export function PageHeader({
  badge,
  title,
  description,
  actions,
}: {
  badge?: string;
  title: string;
  description: string;
  actions?: React.ReactNode;
}) {
  return (
    <div className="flex flex-wrap items-start justify-between gap-4">
      <div className="max-w-3xl space-y-1.5">
        {badge && <Badge variant="teal">{badge}</Badge>}
        <h2 className="text-2xl font-semibold tracking-tight text-navy dark:text-white">{title}</h2>
        <p className="text-sm text-muted-foreground">{description}</p>
      </div>
      {actions && <div className="flex items-center gap-2">{actions}</div>}
    </div>
  );
}

export function EmptyState({
  icon,
  title,
  description,
  action,
}: {
  icon: React.ReactNode;
  title: string;
  description: string;
  action?: React.ReactNode;
}) {
  return (
    <Card className="flex flex-col items-center justify-center py-12 text-center">
      <div className="mb-3 flex h-12 w-12 items-center justify-center rounded-2xl bg-muted text-muted-foreground">
        {icon}
      </div>
      <h3 className="text-base font-semibold text-navy dark:text-white">{title}</h3>
      <p className="mt-1 max-w-md text-sm text-muted-foreground">{description}</p>
      {action && <div className="mt-4">{action}</div>}
    </Card>
  );
}

export function StatCard({
  icon,
  label,
  value,
  sublabel,
}: {
  icon: React.ReactNode;
  label: string;
  value: string | number;
  sublabel?: string;
}) {
  return (
    <Card className="p-4">
      <div className="flex items-center justify-between">
        <span className="text-xs font-medium text-muted-foreground">{label}</span>
        <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-teal/10 text-teal">{icon}</div>
      </div>
      <p className="mt-2.5 text-2xl font-semibold tracking-tight text-navy dark:text-white">{value}</p>
      {sublabel && <p className="mt-0.5 text-xs text-muted-foreground">{sublabel}</p>}
    </Card>
  );
}

export function AlertBox({
  tone = 'amber',
  title,
  children,
}: {
  tone?: 'amber' | 'red' | 'teal' | 'navy';
  title?: string;
  children: React.ReactNode;
}) {
  const map: Record<string, string> = {
    amber: 'border-amber-200 bg-amber-50/90 text-amber-900 dark:border-amber-900/60 dark:bg-amber-950/35 dark:text-amber-200',
    red: 'border-red-200 bg-red-50/90 text-red-800 dark:border-red-900/60 dark:bg-red-950/35 dark:text-red-200',
    teal: 'border-teal/30 bg-teal/10 text-navy dark:text-teal-light',
    navy: 'border-navy/20 bg-navy/5 text-navy dark:border-sky-800/50 dark:bg-sky-950/40 dark:text-sky-100',
  };
  return (
    <div className={cn('rounded-xl border p-3.5 text-xs leading-relaxed', map[tone])}>
      {title && <p className="mb-0.5 font-semibold">{title}</p>}
      {children}
    </div>
  );
}
