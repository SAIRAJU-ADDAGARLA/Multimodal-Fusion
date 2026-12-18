import { useEffect, useState } from 'react';
import { ArrowRight, BrainCircuit, CheckCircle2, Loader2, Play, XCircle } from 'lucide-react';
import { AlertBox, Badge, Button, Card, EmptyState, PageHeader } from '@/components/ui';
import { fetchModels, fetchResults, startAnalysis } from '@/services/api';
import type { AnalysisResultResponse, ModelsResponse, PageId } from '@/types/api';

const STEPS = [
  'Load H&E and IHC images',
  'Extract informative tissue patches',
  'Extract H&E feature embeddings (ResNet50)',
  'Extract IHC feature embeddings (ResNet50)',
  'Cross-Attention Transformer multimodal fusion',
  'Generate cancer grade prediction',
  'Generate HER2, Ki-67, and PD-L1 predictions',
  'Calculate confidence scores',
  'Generate Grad-CAM++, SHAP & attention visualizations',
];

export function AnalysisPage({
  analysisId,
  onNavigate,
}: {
  analysisId: string | null;
  onNavigate: (page: PageId) => void;
}) {
  const [modelsInfo, setModelsInfo] = useState<ModelsResponse | null>(null);
  const [result, setResult] = useState<AnalysisResultResponse | null>(null);
  const [running, setRunning] = useState(false);
  const [allowDemo, setAllowDemo] = useState(false);
  const [genXai, setGenXai] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    fetchModels().then(setModelsInfo).catch(() => {});
  }, []);

  useEffect(() => {
    if (!analysisId) return;
    fetchResults(analysisId).then(setResult).catch(() => {});
  }, [analysisId]);

  if (!analysisId) {
    return (
      <EmptyState
        icon={<BrainCircuit className="h-6 w-6" />}
        title="No active analysis case"
        description="Upload histopathology images first before starting the AI inference pipeline."
        action={<Button onClick={() => onNavigate('upload')}>Upload Images</Button>}
      />
    );
  }

  const handleAnalyze = async () => {
    setRunning(true);
    setError(null);
    try {
      await startAnalysis({
        analysis_id: analysisId,
        run_sync: true,
        allow_demo_simulation: allowDemo,
        generate_explainability: genXai,
        backbone: 'resnet50',
      });
      const updated = await fetchResults(analysisId);
      setResult(updated);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Analysis failed.');
    } finally {
      setRunning(false);
    }
  };

  const hasTrained = modelsInfo?.has_trained_checkpoint ?? false;
  const done = result?.status === 'completed' || result?.status === 'completed_untrained';

  return (
    <div className="space-y-6">
      <PageHeader
        badge="Step 3 of 4"
        title="AI Analysis Pipeline"
        description="Executes the PyTorch H&E + IHC Cross-Attention inference pipeline, generates explainability overlays, and stores results in SQLite."
      />

      {!hasTrained && (
        <AlertBox tone="amber" title="No Trained Model Checkpoint Detected in models/">
          The backend checks <code className="font-mono">models/*.pt</code> honestly before predicting. Because no
          trained checkpoint exists yet, running analysis executes real preprocessing, PyTorch ResNet50 + Cross-Attention
          architecture verification, and optional untrained Grad-CAM++ / attention preview — and clearly reports{' '}
          <strong>&ldquo;Model not trained — prediction unavailable&rdquo;</strong> without fabricating scores.
        </AlertBox>
      )}

      <Card className="space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="space-y-2 text-xs">
            <label className="flex items-center gap-2">
              <input
                type="checkbox"
                checked={genXai}
                onChange={(e) => setGenXai(e.target.checked)}
                className="rounded accent-teal"
              />
              Generate Grad-CAM++, Cross-Attention &amp; SHAP-compatible explanations
            </label>
            {!hasTrained && (
              <label className="flex items-center gap-2 text-muted-foreground">
                <input
                  type="checkbox"
                  checked={allowDemo}
                  onChange={(e) => setAllowDemo(e.target.checked)}
                  className="rounded accent-teal"
                />
                Tag run explicitly as Demonstration Mode (never fabricates numeric predictions)
              </label>
            )}
          </div>
          <Button size="lg" variant="secondary" onClick={() => void handleAnalyze()} disabled={running}>
            {running ? <Loader2 className="h-4 w-4 animate-spin" /> : <Play className="h-4 w-4" />}
            {running ? 'Running Pipeline...' : 'Run AI Analysis'}
          </Button>
        </div>

        <div className="grid gap-2 border-t border-border pt-4 sm:grid-cols-3">
          {STEPS.map((label, idx) => (
            <div key={label} className="flex items-start gap-2 rounded-xl bg-muted/40 p-2.5 text-xs">
              <span className="mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-navy/10 text-[10px] font-semibold text-navy dark:bg-teal/20 dark:text-teal-light">
                {done ? <CheckCircle2 className="h-3.5 w-3.5 text-teal" /> : idx + 1}
              </span>
              <span className="text-muted-foreground">{label}</span>
            </div>
          ))}
        </div>
      </Card>

      {error && (
        <AlertBox tone="red" title="Analysis Error">
          <div className="flex items-center gap-1.5">
            <XCircle className="h-4 w-4 shrink-0" /> {error}
          </div>
        </AlertBox>
      )}

      {result && result.prediction && (
        <Card className="space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-sm font-semibold text-navy dark:text-white">Execution Status</h3>
              <p className="text-xs text-muted-foreground">{result.current_step}</p>
            </div>
            <Badge variant={result.status === 'completed' ? 'teal' : 'amber'}>{result.status}</Badge>
          </div>
          <p className="text-xs text-muted-foreground">{result.prediction.notes}</p>
          <div className="flex flex-wrap gap-2">
            <Button variant="primary" size="sm" onClick={() => onNavigate('grading')}>
              Cancer Grading Results <ArrowRight className="h-3.5 w-3.5" />
            </Button>
            <Button variant="outline" size="sm" onClick={() => onNavigate('biomarkers')}>
              Biomarker Results
            </Button>
            <Button variant="outline" size="sm" onClick={() => onNavigate('explainability')}>
              Explainable AI
            </Button>
            <Button variant="outline" size="sm" onClick={() => onNavigate('report')}>
              Download PDF Report
            </Button>
          </div>
        </Card>
      )}
    </div>
  );
}
