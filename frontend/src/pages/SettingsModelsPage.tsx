import { useEffect, useState } from 'react';
import { CheckCircle2, Cpu, Database, ExternalLink, XCircle } from 'lucide-react';
import { AlertBox, Badge, Card, PageHeader } from '@/components/ui';
import { fetchModels } from '@/services/api';
import type { ModelsResponse } from '@/types/api';

export function SettingsModelsPage() {
  const [info, setInfo] = useState<ModelsResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    fetchModels()
      .then(setInfo)
      .catch((err: Error) => setError(err.message));
  }, []);

  return (
    <div className="space-y-6">
      <PageHeader
        badge="System Diagnostics & Datasets"
        title="Settings & Model Information"
        description="Inspect runtime libraries, discovered PyTorch checkpoints, enabled capabilities, and verified public H&E/IHC datasets with licenses."
      />

      {error && <AlertBox tone="red" title="Failed to query backend">{error}</AlertBox>}

      {info && (
        <>
          <div className="grid gap-4 md:grid-cols-2">
            <Card className="space-y-3">
              <div className="flex items-center gap-2">
                <Cpu className="h-4 w-4 text-teal" />
                <h3 className="text-sm font-semibold text-navy dark:text-white">Runtime Environment</h3>
              </div>
              <div className="grid grid-cols-2 gap-2 text-xs">
                {[
                  ['Python', info.runtime.python_version],
                  ['Device', info.runtime.device.toUpperCase()],
                  ['PyTorch Installed', info.runtime.torch_installed ? 'Yes' : 'No'],
                  ['CUDA GPU', info.runtime.cuda_available ? 'Yes' : 'No (CPU-only)'],
                  ['OpenSlide (WSI)', info.runtime.openslide_available ? 'Installed' : 'Optional / Not installed'],
                  ['TIAToolbox', info.runtime.tiatoolbox_available ? 'Installed' : 'Optional / Not installed'],
                  ['SHAP Library', info.runtime.shap_installed ? 'Installed' : 'Gradient×Input fallback'],
                ].map(([k, v]) => (
                  <div key={k} className="rounded-lg bg-muted/50 px-3 py-2">
                    <p className="text-[10px] text-muted-foreground">{k}</p>
                    <p className="font-semibold text-navy dark:text-white">{v}</p>
                  </div>
                ))}
              </div>
            </Card>

            <Card className="space-y-3">
              <h3 className="text-sm font-semibold text-navy dark:text-white">Platform Capabilities</h3>
              <div className="space-y-1.5 text-xs">
                {Object.entries(info.capabilities).map(([key, enabled]) => (
                  <div key={key} className="flex items-center justify-between rounded-lg bg-muted/40 px-3 py-1.5">
                    <span className="capitalize">{key.replace(/_/g, ' ')}</span>
                    {enabled ? (
                      <span className="inline-flex items-center gap-1 font-medium text-teal-dark dark:text-teal-light">
                        <CheckCircle2 className="h-3.5 w-3.5" /> Ready
                      </span>
                    ) : (
                      <span className="inline-flex items-center gap-1 text-amber-700 dark:text-amber-300">
                        <XCircle className="h-3.5 w-3.5" /> Needs Checkpoint
                      </span>
                    )}
                  </div>
                ))}
              </div>
            </Card>
          </div>

          <Card className="space-y-3">
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-semibold text-navy dark:text-white">Saved Model Checkpoints</h3>
              <code className="rounded bg-muted px-2 py-0.5 text-[11px]">{info.models_dir}</code>
            </div>
            {info.checkpoints.length === 0 ? (
              <AlertBox tone="amber" title="No checkpoints found yet">
                Train models on Google Colab using <code className="font-mono">notebooks/02_colab_training.ipynb</code>{' '}
                and place the resulting <code className="font-mono">.pt</code> files inside <code className="font-mono">models/</code>.
              </AlertBox>
            ) : (
              <div className="space-y-2 text-xs">
                {info.checkpoints.map((c) => (
                  <div key={c.filename} className="flex flex-wrap items-center justify-between rounded-xl border border-border px-3 py-2">
                    <div>
                      <p className="font-mono font-semibold">{c.filename}</p>
                      <p className="text-muted-foreground">
                        {c.model_name ?? 'Unknown'} • {c.model_version ?? '—'} • {c.size_mb} MB
                      </p>
                    </div>
                    <Badge variant={c.is_trained ? 'teal' : 'amber'}>
                      {c.is_trained ? 'Trained' : 'Untrained'}
                    </Badge>
                  </div>
                ))}
              </div>
            )}
          </Card>

          <Card className="space-y-4">
            <div className="flex items-center gap-2">
              <Database className="h-4 w-4 text-teal" />
              <h3 className="text-sm font-semibold text-navy dark:text-white">
                Verified Public Histopathology Dataset Catalog
              </h3>
            </div>
            <div className="grid gap-3 md:grid-cols-2">
              {info.datasets.map((ds) => (
                <div key={ds.id} className="space-y-2 rounded-xl border border-border bg-muted/30 p-3.5 text-xs">
                  <div className="flex items-start justify-between gap-2">
                    <div>
                      <p className="font-semibold text-navy dark:text-white">{ds.name}</p>
                      <p className="text-[11px] text-muted-foreground">{ds.cancer_type} • {ds.scale}</p>
                    </div>
                    <Badge variant={ds.paired_he_ihc ? 'teal' : 'muted'}>
                      {ds.paired_he_ihc ? 'Paired' : 'H&E Primary'}
                    </Badge>
                  </div>
                  <p><strong>License:</strong> {ds.license}</p>
                  <p><strong>Labels present:</strong> {ds.labels_available.join(', ')}</p>
                  <p className="text-muted-foreground"><strong>Missing:</strong> {ds.labels_missing.join(', ')}</p>
                  <a
                    href={ds.url}
                    target="_blank"
                    rel="noreferrer"
                    className="inline-flex items-center gap-1 font-medium text-teal hover:underline"
                  >
                    Official portal <ExternalLink className="h-3 w-3" />
                  </a>
                </div>
              ))}
            </div>
          </Card>
        </>
      )}
    </div>
  );
}
