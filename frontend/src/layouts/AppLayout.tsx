import React, { useState } from 'react';
import {
  Activity,
  AlertTriangle,
  BarChart3,
  BrainCircuit,
  CheckCircle2,
  Eye,
  FileText,
  FlaskConical,
  History,
  Home,
  Layers,
  LayoutDashboard,
  Menu,
  Microscope,
  Moon,
  Settings,
  Sun,
  Upload,
  X,
  XCircle,
} from 'lucide-react';
import { cn } from '@/lib/utils';
import type { HealthResponse, PageId } from '@/types/api';

interface NavItem {
  id: PageId;
  label: string;
  icon: React.ComponentType<{ className?: string }>;
  group: string;
}

const NAV_ITEMS: NavItem[] = [
  { id: 'landing', label: 'Overview', icon: Home, group: 'Platform' },
  { id: 'dashboard', label: 'Dashboard', icon: LayoutDashboard, group: 'Platform' },
  { id: 'upload', label: 'Image Upload', icon: Upload, group: 'Workflow' },
  { id: 'preprocess', label: 'Preprocessing', icon: Layers, group: 'Workflow' },
  { id: 'analyze', label: 'AI Analysis', icon: BrainCircuit, group: 'Workflow' },
  { id: 'grading', label: 'Cancer Grading', icon: Activity, group: 'Results' },
  { id: 'biomarkers', label: 'Biomarkers', icon: FlaskConical, group: 'Results' },
  { id: 'explainability', label: 'Explainable AI', icon: Eye, group: 'Results' },
  { id: 'evaluation', label: 'Model Evaluation', icon: BarChart3, group: 'Research' },
  { id: 'history', label: 'Analysis History', icon: History, group: 'Research' },
  { id: 'report', label: 'PDF Report', icon: FileText, group: 'Research' },
  { id: 'settings', label: 'Models & Settings', icon: Settings, group: 'System' },
];

export function AppLayout({
  activePage,
  onNavigate,
  darkMode,
  onToggleDark,
  health,
  activeAnalysisId,
  children,
}: {
  activePage: PageId;
  onNavigate: (page: PageId) => void;
  darkMode: boolean;
  onToggleDark: () => void;
  health: HealthResponse | null;
  activeAnalysisId: string | null;
  children: React.ReactNode;
}) {
  const [drawerOpen, setDrawerOpen] = useState(false);

  const groups = Array.from(new Set(NAV_ITEMS.map((i) => i.group)));

  const handleNav = (id: PageId) => {
    onNavigate(id);
    setDrawerOpen(false);
  };

  const renderSidebarContent = () => (
    <div className="flex h-full flex-col">
      <div className="flex items-center gap-3 border-b border-border px-5 py-4">
        <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-navy text-white shadow-sm dark:bg-teal">
          <Microscope className="h-5 w-5" />
        </div>
        <div className="min-w-0">
          <p className="truncate text-sm font-semibold text-navy dark:text-white">Histopathology AI</p>
          <p className="truncate text-[11px] text-muted-foreground">H&amp;E + IHC Fusion Suite</p>
        </div>
      </div>

      <nav className="flex-1 space-y-5 overflow-y-auto px-3 py-4">
        {groups.map((group) => (
          <div key={group}>
            <p className="mb-1.5 px-2.5 text-[10px] font-semibold uppercase tracking-wider text-muted-foreground">
              {group}
            </p>
            <div className="space-y-0.5">
              {NAV_ITEMS.filter((i) => i.group === group).map((item) => {
                const Icon = item.icon;
                const active = activePage === item.id;
                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => handleNav(item.id)}
                    className={cn(
                      'flex w-full items-center gap-2.5 rounded-xl px-2.5 py-2 text-left text-xs font-medium transition',
                      active
                        ? 'bg-navy text-white shadow-sm dark:bg-teal'
                        : 'text-muted-foreground hover:bg-muted hover:text-foreground'
                    )}
                  >
                    <Icon className="h-4 w-4 shrink-0" />
                    <span className="truncate">{item.label}</span>
                  </button>
                );
              })}
            </div>
          </div>
        ))}
      </nav>

      <div className="border-t border-border p-3 text-[11px]">
        <div className="rounded-xl bg-muted/60 px-3 py-2">
          <p className="font-medium text-muted-foreground">API Status</p>
          {health ? (
            <p className="mt-0.5 flex items-center gap-1 font-semibold text-teal-dark dark:text-teal-light">
              <CheckCircle2 className="h-3.5 w-3.5" /> Connected ({health.runtime.device.toUpperCase()})
            </p>
          ) : (
            <p className="mt-0.5 flex items-center gap-1 font-semibold text-red-600 dark:text-red-400">
              <XCircle className="h-3.5 w-3.5" /> Backend Offline
            </p>
          )}
        </div>
      </div>
    </div>
  );

  return (
    <div className="flex min-h-screen bg-background text-foreground">
      {/* Desktop Sidebar */}
      <aside className="hidden w-60 shrink-0 border-r border-border bg-card/85 backdrop-blur-md lg:block">
        <div className="sticky top-0 h-screen">{renderSidebarContent()}</div>
      </aside>

      {/* Mobile Drawer */}
      {drawerOpen && (
        <div className="fixed inset-0 z-50 flex lg:hidden">
          <div className="fixed inset-0 bg-black/40" onClick={() => setDrawerOpen(false)} />
          <aside className="relative z-10 h-full w-64 border-r border-border bg-card shadow-xl">
            <button
              type="button"
              onClick={() => setDrawerOpen(false)}
              className="absolute right-3 top-4 rounded-lg p-1 hover:bg-muted"
              aria-label="Close navigation"
            >
              <X className="h-4 w-4" />
            </button>
            {renderSidebarContent()}
          </aside>
        </div>
      )}

      {/* Main Content */}
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-20 flex items-center justify-between border-b border-border bg-card/80 px-4 py-3 backdrop-blur-md lg:px-8">
          <div className="flex items-center gap-3">
            <button
              type="button"
              onClick={() => setDrawerOpen(true)}
              className="rounded-lg border border-border p-1.5 hover:bg-muted lg:hidden"
              aria-label="Open navigation"
            >
              <Menu className="h-4 w-4" />
            </button>
            {activeAnalysisId ? (
              <span className="inline-flex items-center gap-1.5 rounded-full border border-teal/30 bg-teal/10 px-3 py-1 text-xs font-medium text-teal-dark dark:text-teal-light">
                Active Case: <code className="font-mono">{activeAnalysisId}</code>
              </span>
            ) : (
              <span className="text-xs text-muted-foreground">No active analysis selected</span>
            )}
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={onToggleDark}
              className="inline-flex h-8 w-8 items-center justify-center rounded-lg border border-border bg-card transition hover:bg-muted"
              aria-label="Toggle theme"
            >
              {darkMode ? <Sun className="h-4 w-4 text-teal-light" /> : <Moon className="h-4 w-4 text-navy" />}
            </button>
          </div>
        </header>

        <main className="mx-auto w-full max-w-6xl flex-1 space-y-6 px-4 py-6 lg:px-8">{children}</main>

        <footer className="border-t border-border bg-card/60 px-4 py-3 lg:px-8">
          <div className="mx-auto flex max-w-6xl items-center gap-2 text-[11px] text-muted-foreground">
            <AlertTriangle className="h-3.5 w-3.5 shrink-0 text-amber-600 dark:text-amber-400" />
            <span>
              <strong>Research Prototype Disclaimer:</strong> Predictions and visualizations are strictly for academic
              research and are not clinically validated diagnoses.
            </span>
          </div>
        </footer>
      </div>
    </div>
  );
}
