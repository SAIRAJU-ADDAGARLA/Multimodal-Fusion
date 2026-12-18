export interface StorageStatus {
  data_dir_ready: boolean;
  models_dir_ready: boolean;
  reports_dir_ready: boolean;
}

export interface RuntimeStatus {
  python_version: string;
  torch_installed: boolean;
  cuda_available: boolean;
  device: string;
}

export interface HealthResponse {
  status: 'ok' | 'degraded';
  app_name: string;
  version: string;
  environment: string;
  phase: string;
  database_connected: boolean;
  storage: StorageStatus;
  runtime: RuntimeStatus;
  disclaimer: string;
}

export interface ImageInfo {
  image_id: string;
  modality: 'HE' | 'IHC' | string;
  original_filename: string;
  file_size_bytes: number;
  width: number | null;
  height: number | null;
  channels: number | null;
  image_format: string | null;
  sha256_hash: string | null;
  url: string | null;
}

export interface UploadResponse {
  analysis_id: string;
  sample_id: string | null;
  patient_id: string | null;
  cancer_type: string;
  modality_mode: string;
  status: string;
  images: ImageInfo[];
  warnings: string[];
}

export interface PatchItem {
  patch_id: string;
  modality: string;
  index: number;
  x: number;
  y: number;
  width: number;
  height: number;
  tissue_ratio: number;
  intensity_std: number;
  filename: string;
  url: string;
}

export interface QualityReport {
  modality: string;
  status: 'pass' | 'warn' | 'fail';
  resolution: [number, number];
  tissue_coverage: number;
  sharpness_laplacian: number;
  mean_brightness: number;
  contrast_std: number;
  mean_saturation: number;
  warnings: string[];
}

export interface AlignmentReport {
  method: string;
  he_dimensions: [number, number];
  ihc_dimensions: [number, number];
  same_dimensions: boolean;
  aspect_ratio_diff: number;
  phase_shift_px_norm: [number, number];
  phase_response: number;
  orb_good_matches: number;
  ransac_inlier_ratio: number;
  estimated_rotation_deg: number;
  edge_structural_similarity: number;
  alignment_confidence: number;
  is_likely_aligned: boolean;
  registration_applied: boolean;
  recommendation: string;
}

export interface PreprocessingSummary {
  analysis_id?: string;
  status?: string;
  patch_size: number;
  stride: number;
  stain_normalization: string;
  tissue_threshold: number;
  he_patch_count: number;
  ihc_patch_count: number;
  paired_patch_count: number;
  he_quality: QualityReport | null;
  ihc_quality: QualityReport | null;
  alignment: AlignmentReport | null;
  he_normalization_info?: { method: string; applied: boolean; note: string } | null;
  ihc_normalization_info?: { method: string; applied: boolean; note: string } | null;
  previews: Record<string, string>;
  he_patches: PatchItem[];
  ihc_patches: PatchItem[];
}

export interface PredictionInfo {
  prediction_id: string;
  model_name: string;
  model_version: string;
  is_simulated: boolean;
  cancer_grade: string | null;
  grade_probabilities: Record<string, number> | null;
  he_only_grade: string | null;
  he_only_probabilities: Record<string, number> | null;
  her2_status: string | null;
  her2_confidence: number | null;
  ki67_status: string | null;
  ki67_confidence: number | null;
  pdl1_status: string | null;
  pdl1_confidence: number | null;
  fusion_cosine_similarity: number | null;
  fusion_r2: number | null;
  overall_confidence: number | null;
  availability: Record<string, unknown>;
  explainability: {
    artifacts?: Record<string, string>;
    shap?: {
      method: string;
      top_features: Array<{ feature: string; score: number }>;
      note: string;
    } | null;
    patch_importance?: Array<{ patch_index: number; importance: number }>;
    is_trained_model_explanation?: boolean;
    disclaimer?: string;
  };
  notes: string | null;
  created_at: string;
}

export interface AnalysisResultResponse {
  analysis_id: string;
  sample_id: string | null;
  patient_id: string | null;
  cancer_type: string;
  modality_mode: string;
  status: string;
  current_step: string | null;
  progress: number;
  error_message: string | null;
  model_version: string;
  is_demo: boolean;
  created_at: string;
  updated_at: string;
  images: ImageInfo[];
  preprocessing: PreprocessingSummary | null;
  prediction: PredictionInfo | null;
  disclaimer: string;
}

export interface HistoryItem {
  analysis_id: string;
  sample_id: string | null;
  patient_id: string | null;
  cancer_type: string;
  modality_mode: string;
  status: string;
  model_version: string;
  is_demo: boolean;
  cancer_grade: string | null;
  her2_status: string | null;
  ki67_status: string | null;
  pdl1_status: string | null;
  he_count: number;
  ihc_count: number;
  created_at: string;
}

export interface DashboardStats {
  total_analyses: number;
  completed_analyses: number;
  he_images_processed: number;
  ihc_images_processed: number;
  grade_distribution: Record<string, number>;
  biomarker_distribution: Record<string, Record<string, number>>;
  trained_models_count: number;
}

export interface HistoryResponse {
  stats: DashboardStats;
  items: HistoryItem[];
}

export interface ModelMetricItem {
  model_id: string;
  model_name: string;
  model_version: string;
  task: string;
  dataset_name: string;
  split: string;
  evaluation_date: string;
  is_verified_real: boolean;
  balanced_accuracy: number | null;
  precision_score: number | null;
  recall_score: number | null;
  f1_score: number | null;
  roc_auc: number | null;
  cohens_kappa: number | null;
  fusion_r2: number | null;
  cosine_similarity: number | null;
  confusion_matrix: number[][] | null;
  roc_curves: Array<{ class_name: string; points: Array<{ fpr: number; tpr: number }> }> | null;
  training_history: Array<{
    epoch: number;
    train_loss: number;
    val_loss: number;
    val_balanced_accuracy?: number | null;
    val_cosine_similarity?: number | null;
  }> | null;
  notes: string | null;
}

export interface MetricsResponse {
  has_verified_metrics: boolean;
  metrics: ModelMetricItem[];
  comparison: {
    metric: string;
    baseline_score: number;
    multimodal_score: number;
    improvement_percentage_points: number;
    improvement_relative_percent: number;
    target_10pct_relative_met: boolean;
  } | null;
  note: string;
}

export interface DatasetInfo {
  id: string;
  name: string;
  cancer_type: string;
  url: string;
  license: string;
  access: string;
  paired_he_ihc: boolean;
  scale: string;
  labels_available: string[];
  labels_missing: string[];
  recommended_for: string;
}

export interface ModelsResponse {
  models_dir: string;
  has_trained_checkpoint: boolean;
  checkpoints: Array<{
    filename: string;
    size_mb: number;
    is_trained: boolean;
    model_name?: string;
    model_version?: string;
    dataset_name?: string;
    multimodal?: boolean;
    epoch?: number;
  }>;
  runtime: {
    python_version: string;
    torch_installed: boolean;
    cuda_available: boolean;
    device: string;
    openslide_available: boolean;
    tiatoolbox_available: boolean;
    shap_installed: boolean;
  };
  capabilities: Record<string, boolean>;
  datasets: DatasetInfo[];
}

export type PageId =
  | 'landing'
  | 'dashboard'
  | 'upload'
  | 'preprocess'
  | 'analyze'
  | 'grading'
  | 'biomarkers'
  | 'explainability'
  | 'evaluation'
  | 'history'
  | 'report'
  | 'settings';
