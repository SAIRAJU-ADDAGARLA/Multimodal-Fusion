import type {
  AnalysisResultResponse,
  HealthResponse,
  HistoryResponse,
  MetricsResponse,
  ModelsResponse,
  PreprocessingSummary,
  UploadResponse,
} from '@/types/api';

const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL ?? 'http://127.0.0.1:8000').replace(/\/$/, '');

export function resolveAssetUrl(path: string | null | undefined): string {
  if (!path) return '';
  if (path.startsWith('http://') || path.startsWith('https://')) return path;
  return `${API_BASE_URL}${path.startsWith('/') ? '' : '/'}${path}`;
}

export function getReportUrl(analysisId: string): string {
  return `${API_BASE_URL}/api/report/${encodeURIComponent(analysisId)}`;
}

async function parseJsonOrThrow<T>(response: Response): Promise<T> {
  if (!response.ok) {
    let detail = `HTTP ${response.status}`;
    try {
      const err = (await response.json()) as { detail?: string };
      if (err.detail) detail = err.detail;
    } catch {
      // ignore parse failure
    }
    throw new Error(detail);
  }
  return response.json() as Promise<T>;
}

export async function fetchHealth(): Promise<HealthResponse> {
  const res = await fetch(`${API_BASE_URL}/api/health`, { headers: { Accept: 'application/json' } });
  return parseJsonOrThrow<HealthResponse>(res);
}

export async function uploadImages(
  params: {
    heFile: File | null;
    ihcFile: File | null;
    sampleId?: string;
    patientId?: string;
    cancerType?: string;
    existingAnalysisId?: string | null;
  },
  onProgress?: (pct: number) => void
): Promise<UploadResponse> {
  const form = new FormData();
  if (params.heFile) form.append('he_file', params.heFile);
  if (params.ihcFile) form.append('ihc_file', params.ihcFile);
  if (params.sampleId) form.append('sample_id', params.sampleId);
  if (params.patientId) form.append('patient_id', params.patientId);
  if (params.cancerType) form.append('cancer_type', params.cancerType);
  if (params.existingAnalysisId) form.append('existing_analysis_id', params.existingAnalysisId);

  return new Promise<UploadResponse>((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open('POST', `${API_BASE_URL}/api/upload`);
    xhr.upload.onprogress = (ev) => {
      if (ev.lengthComputable && onProgress) {
        onProgress(Math.round((ev.loaded / ev.total) * 100));
      }
    };
    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) {
        try {
          resolve(JSON.parse(xhr.responseText) as UploadResponse);
        } catch {
          reject(new Error('Invalid JSON response from upload endpoint.'));
        }
      } else {
        try {
          const parsed = JSON.parse(xhr.responseText) as { detail?: string };
          reject(new Error(parsed.detail ?? `Upload failed (HTTP ${xhr.status})`));
        } catch {
          reject(new Error(`Upload failed (HTTP ${xhr.status})`));
        }
      }
    };
    xhr.onerror = () => reject(new Error('Network error during upload. Ensure backend is running.'));
    xhr.send(form);
  });
}

export async function runPreprocessing(payload: {
  analysis_id: string;
  patch_size: number;
  stride: number;
  stain_normalization: string;
  tissue_threshold: number;
  max_patches: number;
  align_ihc: boolean;
}): Promise<PreprocessingSummary> {
  const res = await fetch(`${API_BASE_URL}/api/preprocess`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  return parseJsonOrThrow<PreprocessingSummary>(res);
}

export async function startAnalysis(payload: {
  analysis_id: string;
  run_sync?: boolean;
  allow_demo_simulation?: boolean;
  generate_explainability?: boolean;
  backbone?: string;
}): Promise<{ analysis_id: string; status: string; progress: number; current_step: string }> {
  const res = await fetch(`${API_BASE_URL}/api/analyze`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  return parseJsonOrThrow(res);
}

export async function fetchResults(analysisId: string): Promise<AnalysisResultResponse> {
  const res = await fetch(`${API_BASE_URL}/api/results/${encodeURIComponent(analysisId)}`);
  return parseJsonOrThrow<AnalysisResultResponse>(res);
}

export async function fetchHistory(): Promise<HistoryResponse> {
  const res = await fetch(`${API_BASE_URL}/api/history`);
  return parseJsonOrThrow<HistoryResponse>(res);
}

export async function deleteAnalysis(analysisId: string): Promise<void> {
  const res = await fetch(`${API_BASE_URL}/api/analysis/${encodeURIComponent(analysisId)}`, {
    method: 'DELETE',
  });
  if (!res.ok) throw new Error(`Failed to delete analysis (HTTP ${res.status})`);
}

export async function fetchMetrics(): Promise<MetricsResponse> {
  const res = await fetch(`${API_BASE_URL}/api/metrics`);
  return parseJsonOrThrow<MetricsResponse>(res);
}

export async function fetchModels(): Promise<ModelsResponse> {
  const res = await fetch(`${API_BASE_URL}/api/models`);
  return parseJsonOrThrow<ModelsResponse>(res);
}
