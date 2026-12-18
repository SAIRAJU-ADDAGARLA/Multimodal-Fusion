import { useEffect, useState } from 'react';
import { FlaskConical, ShieldAlert } from 'lucide-react';
import { AlertBox, Badge, Button, Card, EmptyState, PageHeader } from '@/components/ui';
import { fetchResults } from '@/services/api';
import type { AnalysisResultResponse, PageId } from '@/types/api';

const BIOMARKER_META = [
  {
    key: 'her2',
    title: 'HER2',
    full: 'Human Epidermal Growth Factor Receptor 2',
    datasetNote: 'Supported via paired H&E/IHC datasets such as IHC4BC, BCI (0/1+/2+/3+), and MIST.',
  },
  {
    key: 'ki67',
    title: 'Ki-67',
    full: 'Cellular Proliferation Marker',
    datasetNote:
      'Supported via IHC4BC / MIST. Quantitative proliferation percentage is reported only if trained & validated for regression.',
  },
  {
    key: 'pdl1',
    title: 'PD-L1',
    full: 'Programmed Death-Ligand 1',
    datasetNote:
      'Absent from routine legacy TCGA-BRCA tables; supported via dedicated NSCLC H&E/PD-L1 cohorts such as IGNITE.',
  },
] as const;

export function BiomarkersPage({
  analysisId,
  onNavigate,
}: {
  analysisId: string | null;
  onNavigate: (page: PageId) => void;
}) {
  const [result, setResult] = useState<AnalysisResultResponse | null>(null);

  useEffect(() => {
    if (!analysisId) return;
    fetchResults(analysisId).then(setResult).catch(() => {});
  }, [analysisId]);

  if (!analysisId || !result?.prediction) {
    return (
      <EmptyState
        icon={<FlaskConical className="h-6 w-6" />}
        title="No biomarker results yet"
        description="Run the AI Analysis pipeline to view HER2, Ki-67, and PD-L1 prediction heads and availability status."
        action={<Button onClick={() => onNavigate('analyze')}>Go to AI Analysis</Button>}
      />
    );
  }

  const pred = result.prediction;
  const rows = [
    { ...BIOMARKER_META[0], value: pred.her2_status, conf: pred.her2_confidence, avail: Boolean(pred.availability?.her2) },
    { ...BIOMARKER_META[1], value: pred.ki67_status, conf: pred.ki67_confidence, avail: Boolean(pred.availability?.ki67) },
    { ...BIOMARKER_META[2], value: pred.pdl1_status, conf: pred.pdl1_confidence, avail: Boolean(pred.availability?.pdl1) },
  ];

  return (
    <div className="space-y-6">
      <PageHeader
        badge={`Model: ${pred.model_version}`}
        title="Biomarker Prediction Results"
        description="Individual research prediction sections for HER2, Ki-67, and PD-L1 with explicit dataset-availability transparency."
      />

      {rows.every((r) => !r.avail) && (
        <AlertBox tone="amber" title="Biomarker Heads Untrained — Predictions Withheld">
          <div className="flex items-start gap-2">
            <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0" />
            <span>
              PyTorch classification heads for HER2, Ki-67, and PD-L1 are implemented and ready for training. No trained
              checkpoint exists in <code className="font-mono">models/</code> yet, so values are honestly marked unavailable.
            </span>
          </div>
        </AlertBox>
      )}

      <div className="grid gap-5 md:grid-cols-3">
        {rows.map((r) => (
          <Card key={r.key} className="flex flex-col justify-between space-y-4">
            <div className="space-y-2">
              <div className="flex items-center justify-between">
                <span className="text-lg font-semibold text-navy dark:text-white">{r.title}</span>
                <Badge variant={r.avail ? 'teal' : 'amber'}>{r.avail ? 'Available' : 'Unavailable'}</Badge>
              </div>
              <p className="text-xs font-medium text-muted-foreground">{r.full}</p>
              <div className="rounded-xl border border-border bg-muted/40 p-3">
                <p className="text-[11px] text-muted-foreground">Predicted Status</p>
                <p className="mt-0.5 text-base font-semibold text-navy dark:text-white">
                  {r.value ?? 'Model not trained'}
                </p>
              </div>
              <div className="space-y-1">
                <div className="flex justify-between text-[11px] text-muted-foreground">
                  <span>Confidence Score</span>
                  <span>{r.conf !== null ? `${(r.conf * 100).toFixed(1)}%` : '—'}</span>
                </div>
                <div className="h-2 overflow-hidden rounded-full bg-muted">
                  <div
                    className="h-full bg-teal transition-all"
                    style={{ width: `${r.conf !== null ? Math.round(r.conf * 100) : 0}%` }}
                  />
                </div>
              </div>
            </div>
            <p className="border-t border-border pt-3 text-[11px] text-muted-foreground">{r.datasetNote}</p>
          </Card>
        ))}
      </div>
    </div>
  );
}
