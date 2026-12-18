import { useEffect, useState } from 'react';
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { Eye, Maximize2, ShieldAlert, X } from 'lucide-react';
import { AlertBox, Badge, Button, Card, EmptyState, PageHeader } from '@/components/ui';
import { fetchResults, resolveAssetUrl } from '@/services/api';
import type { AnalysisResultResponse, PageId } from '@/types/api';

export function ExplainabilityPage({
  analysisId,
  onNavigate,
}: {
  analysisId: string | null;
  onNavigate: (page: PageId) => void;
}) {
  const [result, setResult] = useState<AnalysisResultResponse | null>(null);
  const [zoomImg, setZoomImg] = useState<{ title: string; url: string } | null>(null);

  useEffect(() => {
    if (!analysisId) return;
    fetchResults(analysisId).then(setResult).catch(() => {});
  }, [analysisId]);

  if (!analysisId || !result) {
    return (
      <EmptyState
        icon={<Eye className="h-6 w-6" />}
        title="No explainability artifacts yet"
        description="Upload images and run AI Analysis to inspect Grad-CAM++, Cross-Attention maps, and SHAP-compatible attributions."
        action={<Button onClick={() => onNavigate('analyze')}>Go to AI Analysis</Button>}
      />
    );
  }

  const artifacts = result.prediction?.explainability?.artifacts ?? {};
  const previews = result.preprocessing?.previews ?? {};
  const patchImp = result.prediction?.explainability?.patch_importance ?? [];
  const shap = result.prediction?.explainability?.shap ?? null;
  const isTrainedExpl = Boolean(result.prediction?.explainability?.is_trained_model_explanation);

  const panels = [
    { key: 'he_orig', title: 'Original H&E Image', url: previews.he_original ?? result.images.find((i) => i.modality === 'HE')?.url },
    { key: 'ihc_orig', title: 'Original IHC Image', url: previews.ihc_original ?? result.images.find((i) => i.modality === 'IHC')?.url },
    { key: 'he_cam', title: isTrainedExpl ? 'H&E Grad-CAM++ Overlay' : 'H&E Grad-CAM++ (Untrained Preview)', url: artifacts.he_gradcam },
    { key: 'ihc_cam', title: isTrainedExpl ? 'IHC Grad-CAM++ Overlay' : 'IHC Grad-CAM++ (Untrained Preview)', url: artifacts.ihc_gradcam },
    { key: 'attn', title: isTrainedExpl ? 'Cross-Attention Matrix (H&E → IHC)' : 'Cross-Attention Matrix (Untrained Preview)', url: artifacts.attention_map },
    { key: 'shap', title: 'Feature Attribution Summary (SHAP / Grad×Input)', url: artifacts.shap_chart },
  ].filter((p) => Boolean(p.url));

  return (
    <div className="space-y-6">
      <PageHeader
        badge={isTrainedExpl ? 'Trained Model Explanation' : 'Untrained Architectural Preview'}
        title="Explainable AI Visualization"
        description="Side-by-side inspection of original pathology images, Grad-CAM++ heatmaps, Cross-Attention transformer weights, and patch-level importance."
      />

      <AlertBox tone={isTrainedExpl ? 'navy' : 'amber'} title="Interpretation Notice">
        <div className="flex items-start gap-2">
          <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0" />
          <span>
            {result.prediction?.explainability?.disclaimer ??
              'Attention maps and Grad-CAM++ heatmaps illustrate internal model sensitivity only; they do not represent validated biological explanations.'}
          </span>
        </div>
      </AlertBox>

      {panels.length > 0 ? (
        <div className="grid gap-4 md:grid-cols-2">
          {panels.map((p) => (
            <Card key={p.key} className="space-y-2">
              <div className="flex items-center justify-between gap-2">
                <span className="text-xs font-semibold text-navy dark:text-white">{p.title}</span>
                <button
                  type="button"
                  onClick={() => setZoomImg({ title: p.title, url: resolveAssetUrl(p.url) })}
                  className="inline-flex items-center gap-1 rounded-lg border border-border px-2 py-1 text-[11px] hover:bg-muted"
                >
                  <Maximize2 className="h-3 w-3" /> Zoom
                </button>
              </div>
              <img
                src={resolveAssetUrl(p.url)}
                alt={p.title}
                onClick={() => setZoomImg({ title: p.title, url: resolveAssetUrl(p.url) })}
                className="max-h-72 w-full cursor-zoom-in rounded-xl border border-border bg-muted/30 object-contain"
              />
            </Card>
          ))}
        </div>
      ) : (
        <EmptyState
          icon={<Eye className="h-6 w-6" />}
          title="No heatmaps generated yet"
          description="Enable explainability and run the AI Analysis pipeline to generate Grad-CAM++ and Cross-Attention visuals."
          action={<Button onClick={() => onNavigate('analyze')}>Run AI Analysis</Button>}
        />
      )}

      {patchImp.length > 0 && (
        <Card className="space-y-3">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-semibold text-navy dark:text-white">Patch-Level Cross-Attention Importance</h3>
            <Badge variant={isTrainedExpl ? 'teal' : 'amber'}>
              {isTrainedExpl ? 'Trained weights' : 'Untrained preview'}
            </Badge>
          </div>
          <div className="h-56">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={patchImp.map((p) => ({ name: `Patch ${p.patch_index}`, importance: p.importance }))}>
                <CartesianGrid strokeDasharray="3 3" opacity={0.25} />
                <XAxis dataKey="name" tick={{ fontSize: 11 }} />
                <YAxis tick={{ fontSize: 11 }} />
                <Tooltip />
                <Bar dataKey="importance" fill="#0d9488" radius={[6, 6, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>
      )}

      {shap && (
        <Card className="space-y-2">
          <h3 className="text-sm font-semibold text-navy dark:text-white">Feature Attribution ({shap.method})</h3>
          <p className="text-xs text-muted-foreground">{shap.note}</p>
        </Card>
      )}

      {zoomImg && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4"
          onClick={() => setZoomImg(null)}
        >
          <div
            className="max-h-[90vh] max-w-4xl overflow-auto rounded-2xl bg-card p-4 shadow-2xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="mb-3 flex items-center justify-between">
              <h4 className="text-sm font-semibold">{zoomImg.title}</h4>
              <button
                type="button"
                onClick={() => setZoomImg(null)}
                className="rounded-lg p-1 hover:bg-muted"
                aria-label="Close zoom modal"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
            <img src={zoomImg.url} alt={zoomImg.title} className="max-h-[78vh] w-auto rounded-xl object-contain" />
          </div>
        </div>
      )}
    </div>
  );
}
