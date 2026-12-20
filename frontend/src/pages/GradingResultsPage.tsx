import { useEffect, useState } from 'react';
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { Activity, ShieldAlert } from 'lucide-react';
import { AlertBox, Badge, Button, Card, EmptyState, PageHeader } from '@/components/ui';
import { fetchResults } from '@/services/api';
import type { AnalysisResultResponse, PageId } from '@/types/api';

export function GradingResultsPage({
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
        icon={<Activity className="h-6 w-6" />}
        title="No cancer grading result yet"
        description="Run the AI Analysis pipeline on an uploaded case to inspect H&E-only vs Multimodal predictions."
        action={<Button onClick={() => onNavigate('analyze')}>Go to AI Analysis</Button>}
      />
    );
  }

  const pred = result.prediction;
  const available = Boolean(pred.availability?.cancer_grade);
  const probData = pred.grade_probabilities
    ? Object.entries(pred.grade_probabilities).map(([grade, prob]) => ({
        grade,
        multimodal: Number((prob * 100).toFixed(1)),
        he_only: pred.he_only_probabilities?.[grade] !== undefined
          ? Number((pred.he_only_probabilities[grade] * 100).toFixed(1))
          : undefined,
      }))
    : [];

  return (
    <div className="space-y-6">
      <PageHeader
        badge={`Model: ${pred.model_version}`}
        title="Cancer Grading Results"
        description="Side-by-side comparison of the H&E-only baseline model and the Multimodal H&E + IHC Cross-Attention Transformer."
      />

      {!available && (
        <AlertBox tone="amber" title="Model Not Trained — Prediction Unavailable">
          <div className="flex items-start gap-2">
            <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0" />
            <span>
              {String(
                pred.availability?.reason ??
                  'No trained checkpoint is currently loaded in models/. Train on a labeled cohort (e.g., TCGA-BRCA / CPTAC-BRCA / IHC4BC) to unlock real grading predictions.'
              )}
            </span>
          </div>
        </AlertBox>
      )}

      <div className="grid gap-4 md:grid-cols-2">
        <Card className="space-y-2">
          <Badge variant="navy">H&amp;E-Only Baseline</Badge>
          <p className="pt-2 text-2xl font-semibold text-navy dark:text-white">
            {pred.he_only_grade ?? 'Unavailable (Model not trained)'}
          </p>
          <p className="text-xs text-muted-foreground">
            Single-modality ResNet50 encoder with attention MIL pooling.
          </p>
        </Card>

        <Card className="space-y-2 border-teal/40">
          <Badge variant="teal">Multimodal H&amp;E + IHC Fusion</Badge>
          <p className="pt-2 text-2xl font-semibold text-teal-dark dark:text-teal-light">
            {pred.cancer_grade ?? 'Unavailable (Model not trained)'}
          </p>
          <p className="text-xs text-muted-foreground">
            Confidence:{' '}
            <strong>{pred.overall_confidence !== null ? `${(pred.overall_confidence * 100).toFixed(1)}%` : 'Unavailable'}</strong>
            {' • '}Cosine similarity:{' '}
            <strong>{pred.fusion_cosine_similarity !== null ? pred.fusion_cosine_similarity.toFixed(3) : 'Unavailable'}</strong>
          </p>
        </Card>
      </div>

      {probData.length > 0 ? (
        <Card className="space-y-3">
          <h3 className="text-sm font-semibold text-navy dark:text-white">Classification Probabilities (%)</h3>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={probData}>
                <CartesianGrid strokeDasharray="3 3" opacity={0.25} />
                <XAxis dataKey="grade" tick={{ fontSize: 12 }} />
                <YAxis domain={[0, 100]} tick={{ fontSize: 12 }} />
                <Tooltip />
                <Legend />
                {probData.some((d) => d.he_only !== undefined) && (
                  <Bar dataKey="he_only" name="H&E-Only (%)" fill="#0f2942" radius={[8, 8, 0, 0]} />
                )}
                <Bar dataKey="multimodal" name="Multimodal (%)" fill="#0d9488" radius={[8, 8, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>
      ) : (
        <Card className="text-xs text-muted-foreground">
          Class probability distributions will render here once a trained checkpoint generates real softmax outputs.
          Label categories are configurable per dataset (e.g., Nottingham Grade 1/2/3 for breast cancer).
        </Card>
      )}
    </div>
  );
}
