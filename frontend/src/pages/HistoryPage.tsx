import { useEffect, useState } from 'react';
import { Download, FolderOpen, History, Trash2 } from 'lucide-react';
import { Badge, Button, Card, EmptyState, PageHeader } from '@/components/ui';
import { deleteAnalysis, fetchHistory, getReportUrl } from '@/services/api';
import type { HistoryItem, PageId } from '@/types/api';

export function HistoryPage({
  onSelectAnalysis,
  onNavigate,
}: {
  onSelectAnalysis: (id: string) => void;
  onNavigate: (page: PageId) => void;
}) {
  const [items, setItems] = useState<HistoryItem[]>([]);
  const [query, setQuery] = useState('');
  const [loading, setLoading] = useState(true);

  const load = () => {
    setLoading(true);
    fetchHistory()
      .then((res) => setItems(res.items))
      .catch(() => {})
      .finally(() => setLoading(false));
  };

  useEffect(load, []);

  const filtered = items.filter((item) => {
    const q = query.trim().toLowerCase();
    if (!q) return true;
    return (
      item.analysis_id.toLowerCase().includes(q) ||
      (item.sample_id ?? '').toLowerCase().includes(q) ||
      (item.patient_id ?? '').toLowerCase().includes(q) ||
      item.status.toLowerCase().includes(q)
    );
  });

  const handleDelete = async (id: string) => {
    if (!window.confirm(`Delete analysis ${id} and its stored files?`)) return;
    await deleteAnalysis(id);
    load();
  };

  return (
    <div className="space-y-6">
      <PageHeader
        badge="SQLite Archive"
        title="Analysis History"
        description="Browse, reopen, export PDF research reports, or delete previous histopathology analyses."
        actions={
          <input
            type="search"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Filter by ID, sample, status..."
            className="w-56 rounded-xl border border-border bg-card px-3 py-2 text-xs focus:border-teal focus:outline-none"
          />
        }
      />

      {loading ? (
        <Card className="text-sm text-muted-foreground">Loading history...</Card>
      ) : filtered.length === 0 ? (
        <EmptyState
          icon={<History className="h-6 w-6" />}
          title="No matching analyses"
          description="Uploaded analyses are automatically stored in SQLite and appear here."
          action={<Button onClick={() => onNavigate('upload')}>Upload Images</Button>}
        />
      ) : (
        <Card className="overflow-x-auto p-0">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-border bg-muted/40 text-muted-foreground">
                <th className="px-4 py-3 font-medium">Analysis ID</th>
                <th className="px-4 py-3 font-medium">Sample / Patient</th>
                <th className="px-4 py-3 font-medium">Modalities</th>
                <th className="px-4 py-3 font-medium">Grade</th>
                <th className="px-4 py-3 font-medium">Model</th>
                <th className="px-4 py-3 font-medium">Status</th>
                <th className="px-4 py-3 font-medium">Date</th>
                <th className="px-4 py-3 font-medium">Actions</th>
              </tr>
            </thead>
            <tbody>
              {filtered.map((item) => (
                <tr key={item.analysis_id} className="border-b border-border/50 hover:bg-muted/20">
                  <td className="px-4 py-3 font-mono">{item.analysis_id}</td>
                  <td className="px-4 py-3">
                    <div>{item.sample_id ?? '—'}</div>
                    <div className="text-[10px] text-muted-foreground">{item.patient_id ?? ''}</div>
                  </td>
                  <td className="px-4 py-3">
                    H&amp;E: {item.he_count} / IHC: {item.ihc_count}
                  </td>
                  <td className="px-4 py-3">{item.cancer_grade ?? 'Unavailable'}</td>
                  <td className="px-4 py-3 font-mono text-[11px]">{item.model_version}</td>
                  <td className="px-4 py-3">
                    <Badge variant={item.status === 'completed' ? 'teal' : item.status === 'failed' ? 'red' : 'amber'}>
                      {item.status}
                    </Badge>
                  </td>
                  <td className="px-4 py-3 text-[11px] text-muted-foreground">
                    {new Date(item.created_at).toLocaleString()}
                  </td>
                  <td className="px-4 py-3">
                    <div className="flex items-center gap-1.5">
                      <Button
                        variant="outline"
                        size="sm"
                        onClick={() => {
                          onSelectAnalysis(item.analysis_id);
                          onNavigate('grading');
                        }}
                      >
                        <FolderOpen className="h-3.5 w-3.5" /> Open
                      </Button>
                      <a
                        href={getReportUrl(item.analysis_id)}
                        target="_blank"
                        rel="noreferrer"
                        className="inline-flex items-center gap-1 rounded-lg border border-border px-2.5 py-1.5 text-xs hover:bg-muted"
                        title="Download PDF"
                      >
                        <Download className="h-3.5 w-3.5" />
                      </a>
                      <button
                        type="button"
                        onClick={() => void handleDelete(item.analysis_id)}
                        className="rounded-lg border border-border p-1.5 text-muted-foreground hover:bg-red-50 hover:text-red-600"
                        title="Delete"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </Card>
      )}
    </div>
  );
}
