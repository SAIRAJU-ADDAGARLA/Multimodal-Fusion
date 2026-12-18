import { useEffect, useState } from 'react';
import { ArrowRight, CheckCircle2, Layers, Loader2, ShieldAlert } from 'lucide-react';
import { AlertBox, Badge, Button, Card, EmptyState, PageHeader } from '@/components/ui';
import { fetchResults, resolveAssetUrl, runPreprocessing } from '@/services/api';
import type { PageId, PreprocessingSummary } from '@/types/api';

export function PreprocessingPage({
  analysisId,
  onNavigate,
}: {
  analysisId: string | null;
  onNavigate: (page: PageId) => void;
}) {
  const [patchSize, setPatchSize] = useState(256);
  const [stride, setStride] = useState(256);
  const [stainNorm, setStainNorm] = useState('reinhard');
  const [tissueThreshold, setTissueThreshold] = useState(0.15);
  const [alignIhc, setAlignIhc] = useState(false);

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [summary, setSummary] = useState<PreprocessingSummary | null>(null);

  useEffect(() => {
    if (!analysisId) return;
    fetchResults(analysisId)
      .then((res) => {
        if (res.preprocessing) setSummary(res.preprocessing);
      })
      .catch(() => {
        // leave empty
      });
  }, [analysisId]);

  if (!analysisId) {
    return (
      <EmptyState
        icon={<Layers className="h-6 w-6" />}
        title="No active analysis case"
        description="Upload H&E and IHC histopathology images first to run quality control, stain normalization, alignment checks, and patch extraction."
        action={<Button onClick={() => onNavigate('upload')}>Go to Image Upload</Button>}
      />
    );
  }

  const handleRun = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await runPreprocessing({
        analysis_id: analysisId,
        patch_size: patchSize,
        stride,
        stain_normalization: stainNorm,
        tissue_threshold: tissueThreshold,
        max_patches: 36,
        align_ihc: alignIhc,
      });
      setSummary(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Preprocessing failed.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      <PageHeader
        badge="Step 2 of 4"
        title="Image Preprocessing & Patch Extraction"
        description="Performs image quality checks, Reinhard/Macenko stain normalization, ORB+RANSAC H&E/IHC alignment verification, and tissue-filtered patching."
        actions={
          summary ? (
            <Button variant="secondary" onClick={() => onNavigate('analyze')}>
              Proceed to AI Analysis <ArrowRight className="h-4 w-4" />
            </Button>
          ) : undefined
        }
      />

      <Card className="space-y-4">
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <label className="space-y-1 text-xs">
            <span className="font-medium text-muted-foreground">Patch Size (px)</span>
            <select
              value={patchSize}
              onChange={(e) => {
                const v = Number(e.target.value);
                setPatchSize(v);
                setStride(v);
              }}
              className="w-full rounded-lg border border-border bg-background px-3 py-2 text-xs"
            >
              <option value={128}>128 × 128</option>
              <option value={224}>224 × 224</option>
              <option value={256}>256 × 256 (Default)</option>
              <option value={512}>512 × 512</option>
            </select>
          </label>
          <label className="space-y-1 text-xs">
            <span className="font-medium text-muted-foreground">Stride (px)</span>
            <input
              type="number"
              min={64}
              max={1024}
              step={32}
              value={stride}
              onChange={(e) => setStride(Number(e.target.value))}
              className="w-full rounded-lg border border-border bg-background px-3 py-2 text-xs"
            />
          </label>
          <label className="space-y-1 text-xs">
            <span className="font-medium text-muted-foreground">Stain Normalization (H&amp;E)</span>
            <select
              value={stainNorm}
              onChange={(e) => setStainNorm(e.target.value)}
              className="w-full rounded-lg border border-border bg-background px-3 py-2 text-xs"
            >
              <option value="reinhard">Reinhard (LAB)</option>
              <option value="macenko">Macenko (OD SVD)</option>
              <option value="none">None (Keep Original)</option>
            </select>
          </label>
          <label className="space-y-1 text-xs">
            <span className="font-medium text-muted-foreground">Tissue Threshold ({Math.round(tissueThreshold * 100)}%)</span>
            <input
              type="range"
              min={0.05}
              max={0.6}
              step={0.05}
              value={tissueThreshold}
              onChange={(e) => setTissueThreshold(Number(e.target.value))}
              className="mt-2 w-full accent-teal"
            />
          </label>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-3 border-t border-border pt-3">
          <label className="flex items-center gap-2 text-xs">
            <input
              type="checkbox"
              checked={alignIhc}
              onChange={(e) => setAlignIhc(e.target.checked)}
              className="rounded accent-teal"
            />
            Attempt affine registration of IHC to H&amp;E when sufficient ORB inliers are found
          </label>
          <Button onClick={() => void handleRun()} disabled={loading}>
            {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : <Layers className="h-4 w-4" />}
            {loading ? 'Processing...' : summary ? 'Re-run Preprocessing' : 'Run Preprocessing Pipeline'}
          </Button>
        </div>
      </Card>

      {error && <AlertBox tone="red" title="Preprocessing Error">{error}</AlertBox>}

      {summary && (
        <div className="space-y-5">
          <div className="grid gap-4 sm:grid-cols-3">
            <Card>
              <p className="text-xs text-muted-foreground">H&amp;E Patches Extracted</p>
              <p className="mt-1 text-2xl font-semibold text-navy dark:text-white">{summary.he_patch_count}</p>
            </Card>
            <Card>
              <p className="text-xs text-muted-foreground">IHC Patches Extracted</p>
              <p className="mt-1 text-2xl font-semibold text-navy dark:text-white">{summary.ihc_patch_count}</p>
            </Card>
            <Card>
              <p className="text-xs text-muted-foreground">Paired Patch Count</p>
              <p className="mt-1 text-2xl font-semibold text-teal">{summary.paired_patch_count}</p>
            </Card>
          </div>

          <div className="grid gap-4 md:grid-cols-2">
            {summary.he_quality && <QualityCard title="H&E Quality Check" q={summary.he_quality} />}
            {summary.ihc_quality && <QualityCard title="IHC Quality Check" q={summary.ihc_quality} />}
          </div>

          {summary.alignment && (
            <AlertBox
              tone={summary.alignment.is_likely_aligned ? 'teal' : 'amber'}
              title={`H&E ↔ IHC Alignment Check (${summary.alignment.is_likely_aligned ? 'Consistent' : 'Review Recommended'})`}
            >
              <div className="flex flex-wrap gap-4 text-xs">
                <span>Edge similarity: <strong>{summary.alignment.edge_structural_similarity}</strong></span>
                <span>ORB matches: <strong>{summary.alignment.orb_good_matches}</strong></span>
                <span>RANSAC inlier ratio: <strong>{summary.alignment.ransac_inlier_ratio}</strong></span>
                <span>Est. rotation: <strong>{summary.alignment.estimated_rotation_deg}°</strong></span>
                <span>Confidence: <strong>{summary.alignment.alignment_confidence}</strong></span>
              </div>
              <p className="mt-1.5 flex items-start gap-1.5">
                {summary.alignment.is_likely_aligned ? (
                  <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                ) : (
                  <ShieldAlert className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                )}
                <span>{summary.alignment.recommendation}</span>
              </p>
            </AlertBox>
          )}

          <div className="grid gap-4 md:grid-cols-2">
            {Object.entries(summary.previews).map(([key, url]) => (
              <Card key={key} className="space-y-2">
                <p className="text-xs font-semibold capitalize text-navy dark:text-white">
                  {key.replace(/_/g, ' ')}
                </p>
                <img
                  src={resolveAssetUrl(url)}
                  alt={key}
                  className="max-h-72 w-full rounded-xl border border-border bg-muted/30 object-contain"
                />
              </Card>
            ))}
          </div>

          {summary.he_patches.length > 0 && (
            <Card className="space-y-3">
              <h3 className="text-sm font-semibold text-navy dark:text-white">
                Extracted H&amp;E Patches ({summary.he_patches.length} shown)
              </h3>
              <div className="grid grid-cols-3 gap-2 sm:grid-cols-4 md:grid-cols-6">
                {summary.he_patches.slice(0, 12).map((p) => (
                  <div key={p.patch_id} className="overflow-hidden rounded-lg border border-border">
                    <img src={resolveAssetUrl(p.url)} alt={p.patch_id} className="aspect-square w-full object-cover" />
                    <p className="truncate bg-muted/60 px-1.5 py-0.5 text-[10px] text-muted-foreground">
                      ({p.x},{p.y}) • {Math.round(p.tissue_ratio * 100)}%
                    </p>
                  </div>
                ))}
              </div>
            </Card>
          )}
        </div>
      )}
    </div>
  );
}

function QualityCard({ title, q }: { title: string; q: NonNullable<PreprocessingSummary['he_quality']> }) {
  return (
    <Card className="space-y-2">
      <div className="flex items-center justify-between">
        <h3 className="text-sm font-semibold text-navy dark:text-white">{title}</h3>
        <Badge variant={q.status === 'pass' ? 'teal' : q.status === 'warn' ? 'amber' : 'red'}>
          {q.status.toUpperCase()}
        </Badge>
      </div>
      <div className="grid grid-cols-2 gap-2 text-xs text-muted-foreground">
        <span>Tissue coverage: <strong className="text-foreground">{(q.tissue_coverage * 100).toFixed(1)}%</strong></span>
        <span>Sharpness: <strong className="text-foreground">{q.sharpness_laplacian}</strong></span>
        <span>Brightness: <strong className="text-foreground">{q.mean_brightness}</strong></span>
        <span>Contrast σ: <strong className="text-foreground">{q.contrast_std}</strong></span>
      </div>
      {q.warnings.length > 0 && (
        <ul className="list-disc pl-4 text-[11px] text-amber-700 dark:text-amber-300">
          {q.warnings.map((w) => (
            <li key={w}>{w}</li>
          ))}
        </ul>
      )}
    </Card>
  );
}
