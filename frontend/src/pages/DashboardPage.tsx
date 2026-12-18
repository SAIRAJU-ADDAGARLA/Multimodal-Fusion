import { useEffect, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { Activity, ArrowRight, CheckCircle2, Database, FlaskConical, Image as ImageIcon, Layers } from 'lucide-react';
import { Badge, Button, Card, EmptyState, PageHeader, StatCard } from '@/components/ui';
import { fetchHistory, fetchMetrics } from '@/services/api';
import type { HistoryResponse, MetricsResponse, PageId } from '@/types/api';

export function DashboardPage({
  onNavigate,
  onSelectAnalysis,
}: {
  onNavigate: (page: PageId) => void;
  onSelectAnalysis: (id: string) => void;
}) {
  const [history, setHistory] = useState<HistoryResponse | null>(null);
  const [metrics, setMetrics] = useState<MetricsResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    setLoading(true);
    Promise.all([fetchHistory(), fetchMetrics()])
      .then(([h, m]) => {
        if (!active) return;
        setHistory(h);
        setMetrics(m);
      })
      .catch((err: Error) => {
        if (active) setError(err.message);
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  const stats = history?.stats;
  const gradeData = stats
    ? Object.entries(stats.grade_distribution).map(([name, count]) => ({ name, count }))
    : [];
  const bioCounts = stats
    ? Object.entries(stats.biomarker_distribution).map(([name, map]) => ({
        name,
        predictions: Object.values(map).reduce((a, b) => a + b, 0),
      }))
    : [];

  return (
    <div className="space-y-6">
      <PageHeader
        badge="Real-Time SQLite Telemetry"
        title="Research Dashboard"
        description="Live statistics derived strictly from stored database records and verified held-out evaluation runs. No fabricated metrics are displayed."
        actions={
          <Button variant="secondary" onClick={() => onNavigate('upload')}>
            New Analysis <ArrowRight className="h-4 w-4" />
          </Button>
        }
      />

      {error && (
        <Card className="border-red-300 bg-red-50 text-xs text-red-700 dark:bg-red-950/30 dark:text-red-300">
          Failed to load dashboard data: {error}
        </Card>
      )}

      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <StatCard
          icon={<Database className="h-4 w-4" />}
          label="Total Analyses"
          value={loading ? '—' : stats?.total_analyses ?? 0}
          sublabel={`${stats?.completed_analyses ?? 0} completed workflows`}
        />
        <StatCard
          icon={<ImageIcon className="h-4 w-4" />}
          label="H&E Images Processed"
          value={loading ? '—' : stats?.he_images_processed ?? 0}
          sublabel="Stored in SQLite"
        />
        <StatCard
          icon={<Layers className="h-4 w-4" />}
          label="IHC Images Processed"
          value={loading ? '—' : stats?.ihc_images_processed ?? 0}
          sublabel="Paired modality slides"
        />
        <StatCard
          icon={<CheckCircle2 className="h-4 w-4" />}
          label="Trained Checkpoints"
          value={loading ? '—' : stats?.trained_models_count ?? 0}
          sublabel="Verified in models/"
        />
      </div>

      <div className="grid gap-4 lg:grid-cols-2">
        <Card className="space-y-3">
          <div className="flex items-center gap-2">
            <Activity className="h-4 w-4 text-teal" />
            <h3 className="text-sm font-semibold text-navy dark:text-white">Cancer Grade Distribution</h3>
          </div>
          {gradeData.length > 0 ? (
            <div className="h-56">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={gradeData}>
                  <CartesianGrid strokeDasharray="3 3" opacity={0.25} />
                  <XAxis dataKey="name" tick={{ fontSize: 11 }} />
                  <YAxis allowDecimals={false} tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Bar dataKey="count" fill="#0d9488" radius={[6, 6, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <EmptyState
              icon={<Activity className="h-5 w-5" />}
              title="No cancer grade predictions yet"
              description="Grade counts appear once a trained model executes real inference on uploaded cases."
            />
          )}
        </Card>

        <Card className="space-y-3">
          <div className="flex items-center gap-2">
            <FlaskConical className="h-4 w-4 text-teal" />
            <h3 className="text-sm font-semibold text-navy dark:text-white">Biomarker Prediction Coverage</h3>
          </div>
          {bioCounts.some((b) => b.predictions > 0) ? (
            <div className="h-56">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={bioCounts}>
                  <CartesianGrid strokeDasharray="3 3" opacity={0.25} />
                  <XAxis dataKey="name" tick={{ fontSize: 11 }} />
                  <YAxis allowDecimals={false} tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Bar dataKey="predictions" fill="#0f2942" radius={[6, 6, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <EmptyState
              icon={<FlaskConical className="h-5 w-5" />}
              title="No biomarker predictions recorded"
              description="HER2, Ki-67, and PD-L1 statistics populate strictly after trained model inference."
            />
          )}
        </Card>
      </div>

      <Card className="space-y-3">
        <div className="flex items-center justify-between">
          <h3 className="text-sm font-semibold text-navy dark:text-white">Recent Analysis History</h3>
          <Button variant="ghost" size="sm" onClick={() => onNavigate('history')}>
            View all
          </Button>
        </div>
        {history && history.items.length > 0 ? (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-border text-muted-foreground">
                  <th className="py-2 pr-3 font-medium">Analysis ID</th>
                  <th className="py-2 pr-3 font-medium">Sample</th>
                  <th className="py-2 pr-3 font-medium">Mode</th>
                  <th className="py-2 pr-3 font-medium">Status</th>
                  <th className="py-2 font-medium">Action</th>
                </tr>
              </thead>
              <tbody>
                {history.items.slice(0, 5).map((item) => (
                  <tr key={item.analysis_id} className="border-b border-border/50">
                    <td className="py-2.5 pr-3 font-mono">{item.analysis_id}</td>
                    <td className="py-2.5 pr-3">{item.sample_id ?? '—'}</td>
                    <td className="py-2.5 pr-3">
                      <Badge variant="navy">{item.modality_mode}</Badge>
                    </td>
                    <td className="py-2.5 pr-3">
                      <Badge variant={item.status === 'completed' ? 'teal' : item.status === 'failed' ? 'red' : 'amber'}>
                        {item.status}
                      </Badge>
                    </td>
                    <td className="py-2.5">
                      <Button
                        variant="outline"
                        size="sm"
                        onClick={() => {
                          onSelectAnalysis(item.analysis_id);
                          onNavigate('preprocess');
                        }}
                      >
                        Open
                      </Button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <EmptyState
            icon={<Database className="h-5 w-5" />}
            title="No analyses yet"
            description="Upload your first H&E and IHC histopathology image pair to begin."
            action={<Button onClick={() => onNavigate('upload')}>Upload Images</Button>}
          />
        )}
      </Card>

      <Card className="space-y-2">
        <div className="flex items-center justify-between">
          <h3 className="text-sm font-semibold text-navy dark:text-white">Model Performance Overview</h3>
          <Button variant="ghost" size="sm" onClick={() => onNavigate('evaluation')}>
            Full evaluation
          </Button>
        </div>
        <p className="text-xs text-muted-foreground">
          {metrics?.has_verified_metrics
            ? `Verified evaluation metrics available for ${metrics.metrics.length} model task(s).`
            : metrics?.note ?? 'No verified held-out evaluation runs recorded yet.'}
        </p>
      </Card>
    </div>
  );
}
