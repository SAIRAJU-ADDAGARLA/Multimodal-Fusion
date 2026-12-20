import { useEffect, useState } from 'react';
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { BarChart3 } from 'lucide-react';
import { AlertBox, Badge, Card, EmptyState, PageHeader } from '@/components/ui';
import { fetchMetrics } from '@/services/api';
import type { MetricsResponse } from '@/types/api';

export function EvaluationPage() {
  const [data, setData] = useState<MetricsResponse | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    fetchMetrics()
      .then(setData)
      .catch(() => {})
      .finally(() => setLoading(false));
  }, []);

  return (
    <div className="space-y-6">
      <PageHeader
        badge="Held-Out Patient-Level Evaluation"
        title="Model Evaluation & Metrics"
        description="Displays Balanced Accuracy, Precision, Recall, F1-score, ROC-AUC, Cohen's Kappa, embedding R², and cosine similarity exclusively from real held-out evaluation runs."
      />

      {data && !data.has_verified_metrics && (
        <AlertBox tone="navy" title="No Verified Held-Out Evaluation Runs Recorded Yet">
          {data.note}
        </AlertBox>
      )}

      {loading ? (
        <Card className="text-sm text-muted-foreground">Loading metrics...</Card>
      ) : !data || data.metrics.length === 0 ? (
        <EmptyState
          icon={<BarChart3 className="h-6 w-6" />}
          title="Evaluation Dashboard Awaiting Real Checkpoints"
          description="Run scripts/train_local_or_colab.py on a paired public dataset (IHC4BC / BCI / MIST / IGNITE), then run scripts/evaluate_and_register.py to populate genuine metrics, ROC curves, loss curves, and confusion matrices."
        />
      ) : (
        <div className="space-y-6">
          {data.comparison && (
            <Card className="space-y-2 border-teal/40">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h3 className="text-sm font-semibold text-navy dark:text-white">
                  H&amp;E-Only Baseline vs Multimodal Comparison ({data.comparison.metric})
                </h3>
                <Badge variant={data.comparison.target_10pct_relative_met ? 'teal' : 'amber'}>
                  {data.comparison.target_10pct_relative_met ? '≥10% relative target met' : 'Below 10% target'}
                </Badge>
              </div>
              <p className="text-xs text-muted-foreground">
                Baseline: <strong>{data.comparison.baseline_score}</strong> → Multimodal:{' '}
                <strong>{data.comparison.multimodal_score}</strong> ({data.comparison.improvement_percentage_points} pp /{' '}
                {data.comparison.improvement_relative_percent}% relative)
              </p>
            </Card>
          )}

          {data.metrics.map((m) => (
            <Card key={m.model_id} className="space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h3 className="text-sm font-semibold text-navy dark:text-white">
                    {m.model_name} ({m.model_version}) — {m.task}
                  </h3>
                  <p className="text-xs text-muted-foreground">
                    Dataset: {m.dataset_name} • Split: {m.split}
                  </p>
                </div>
                <Badge variant={m.is_verified_real ? 'teal' : 'amber'}>
                  {m.is_verified_real ? 'Verified Real Eval' : 'Unverified'}
                </Badge>
              </div>

              <div className="grid grid-cols-2 gap-3 sm:grid-cols-4 lg:grid-cols-8">
                {[
                  ['Balanced Acc', m.balanced_accuracy],
                  ['Precision', m.precision_score],
                  ['Recall', m.recall_score],
                  ['F1-Score', m.f1_score],
                  ['ROC-AUC', m.roc_auc],
                  ["Cohen's Kappa", m.cohens_kappa],
                  ['Fusion R²', m.fusion_r2],
                  ['Cosine Sim', m.cosine_similarity],
                ].map(([label, val]) => (
                  <div key={String(label)} className="rounded-xl bg-muted/50 p-2.5 text-center">
                    <p className="text-[10px] text-muted-foreground">{label}</p>
                    <p className="mt-0.5 text-sm font-semibold text-navy dark:text-white">
                      {typeof val === 'number' ? val.toFixed(3) : '—'}
                    </p>
                  </div>
                ))}
              </div>

              {m.training_history && m.training_history.length > 0 && (
                <div className="grid gap-4 lg:grid-cols-2">
                  <div className="h-56">
                    <p className="mb-1 text-xs font-medium text-muted-foreground">Training vs Validation Loss</p>
                    <ResponsiveContainer width="100%" height="90%">
                      <LineChart data={m.training_history}>
                        <CartesianGrid strokeDasharray="3 3" opacity={0.25} />
                        <XAxis dataKey="epoch" tick={{ fontSize: 11 }} />
                        <YAxis tick={{ fontSize: 11 }} />
                        <Tooltip />
                        <Legend />
                        <Line type="monotone" dataKey="train_loss" stroke="#0f2942" strokeWidth={2} />
                        <Line type="monotone" dataKey="val_loss" stroke="#0d9488" strokeWidth={2} />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                  {m.training_history.some((ep) => typeof ep.val_balanced_accuracy === 'number') && (
                    <div className="h-56">
                      <p className="mb-1 text-xs font-medium text-muted-foreground">Validation Balanced Accuracy</p>
                      <ResponsiveContainer width="100%" height="90%">
                        <LineChart data={m.training_history}>
                          <CartesianGrid strokeDasharray="3 3" opacity={0.25} />
                          <XAxis dataKey="epoch" tick={{ fontSize: 11 }} />
                          <YAxis domain={[0, 1]} tick={{ fontSize: 11 }} />
                          <Tooltip />
                          <Legend />
                          <Line type="monotone" dataKey="val_balanced_accuracy" name="Val Balanced Acc" stroke="#0d9488" strokeWidth={2} />
                        </LineChart>
                      </ResponsiveContainer>
                    </div>
                  )}
                </div>
              )}

              {m.roc_curves && m.roc_curves.length > 0 && (
                <div className="space-y-1.5">
                  <p className="text-xs font-medium text-muted-foreground">ROC Curves (One-vs-Rest / Binary)</p>
                  <div className="grid gap-3 md:grid-cols-2">
                    {m.roc_curves.map((curve) => (
                      <div key={curve.class_name} className="h-48 rounded-xl border border-border bg-muted/20 p-2">
                        <p className="mb-1 text-[11px] font-semibold text-navy dark:text-white">{curve.class_name}</p>
                        <ResponsiveContainer width="100%" height="88%">
                          <LineChart data={curve.points}>
                            <CartesianGrid strokeDasharray="3 3" opacity={0.25} />
                            <XAxis dataKey="fpr" type="number" domain={[0, 1]} tick={{ fontSize: 10 }} />
                            <YAxis dataKey="tpr" type="number" domain={[0, 1]} tick={{ fontSize: 10 }} />
                            <Tooltip />
                            <Line type="monotone" dataKey="tpr" stroke="#0d9488" strokeWidth={2} dot={false} />
                          </LineChart>
                        </ResponsiveContainer>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {m.confusion_matrix && (
                <div>
                  <p className="mb-1.5 text-xs font-medium text-muted-foreground">Confusion Matrix</p>
                  <div className="inline-grid gap-1" style={{ gridTemplateColumns: `repeat(${m.confusion_matrix.length}, minmax(48px, 1fr))` }}>
                    {m.confusion_matrix.flatMap((row, r) =>
                      row.map((cell, c) => (
                        <div
                          key={`${r}-${c}`}
                          className={`rounded-lg border border-border px-3 py-2 text-center text-xs font-semibold ${
                            r === c ? 'bg-teal/20 text-navy dark:text-white' : 'bg-muted/40 text-muted-foreground'
                          }`}
                        >
                          {cell}
                        </div>
                      ))
                    )}
                  </div>
                </div>
              )}
            </Card>
          ))}
        </div>
      )}
    </div>
  );
}
