import { useEffect, useState } from 'react';
import { Download, FileText } from 'lucide-react';
import { AlertBox, Badge, Button, Card, EmptyState, PageHeader } from '@/components/ui';
import { fetchResults, getReportUrl } from '@/services/api';
import type { AnalysisResultResponse, PageId } from '@/types/api';

export function ReportPage({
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

  if (!analysisId || !result) {
    return (
      <EmptyState
        icon={<FileText className="h-6 w-6" />}
        title="No analysis selected for report"
        description="Select or upload an analysis case to generate a downloadable PDF research report."
        action={<Button onClick={() => onNavigate('history')}>Open Analysis History</Button>}
      />
    );
  }

  return (
    <div className="space-y-6">
      <PageHeader
        badge="ReportLab PDF Export"
        title="Research Report Generator"
        description="Exports a structured PDF containing metadata, image details, preprocessing summary, model outputs, explainability images, and disclaimer."
        actions={
          <a
            href={getReportUrl(analysisId)}
            target="_blank"
            rel="noreferrer"
            className="inline-flex items-center gap-2 rounded-xl bg-teal px-5 py-2.5 text-sm font-semibold text-white transition hover:bg-teal-dark"
          >
            <Download className="h-4 w-4" /> Download PDF Report
          </a>
        }
      />

      <Card className="space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-border pb-3">
          <div>
            <h3 className="text-base font-semibold text-navy dark:text-white">Report Contents Preview</h3>
            <p className="text-xs text-muted-foreground">Analysis ID: {result.analysis_id}</p>
          </div>
          <Badge variant={result.status === 'completed' ? 'teal' : 'amber'}>{result.status}</Badge>
        </div>

        <div className="grid gap-3 text-xs sm:grid-cols-2">
          <div className="rounded-xl bg-muted/40 p-3">
            <p className="font-semibold text-navy dark:text-white">Metadata &amp; Images</p>
            <p className="mt-1 text-muted-foreground">
              Sample: {result.sample_id ?? 'Not provided'} • Patient: {result.patient_id ?? 'Not provided'} •{' '}
              {result.images.length} uploaded file(s)
            </p>
          </div>
          <div className="rounded-xl bg-muted/40 p-3">
            <p className="font-semibold text-navy dark:text-white">Preprocessing Summary</p>
            <p className="mt-1 text-muted-foreground">
              {result.preprocessing
                ? `Patch ${result.preprocessing.patch_size}px • H&E: ${result.preprocessing.he_patch_count}, IHC: ${result.preprocessing.ihc_patch_count}`
                : 'Not executed yet'}
            </p>
          </div>
          <div className="rounded-xl bg-muted/40 p-3">
            <p className="font-semibold text-navy dark:text-white">Model Predictions</p>
            <p className="mt-1 text-muted-foreground">
              Grade: {result.prediction?.cancer_grade ?? 'Unavailable'} • HER2:{' '}
              {result.prediction?.her2_status ?? 'Unavailable'} • Model: {result.model_version}
            </p>
          </div>
          <div className="rounded-xl bg-muted/40 p-3">
            <p className="font-semibold text-navy dark:text-white">Visual Evidence</p>
            <p className="mt-1 text-muted-foreground">
              Embeds processed images, patch montages, Grad-CAM++ overlays, and Cross-Attention maps when present.
            </p>
          </div>
        </div>

        <AlertBox tone="amber" title="Research Disclaimer Included">
          {result.disclaimer}
        </AlertBox>
      </Card>
    </div>
  );
}
