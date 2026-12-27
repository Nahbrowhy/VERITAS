export interface ApiHealth {
  status: "ok";
  model_loaded: boolean;
  cuda_available: boolean;
  device: string;
  loaded_model_ids: string[];
}

export interface TestMetrics {
  accuracy?: number;
  precision_fake?: number;
  recall_fake?: number;
  f1_fake?: number;
  roc_auc?: number;
  threshold?: number;
  confusion_matrix?: number[][];
  evaluation?: {
    sample_count?: number;
    protocol?: string;
    split?: string;
  };
}

export interface ModelOption {
  id: string;
  name: string;
  architecture: string;
  input_size: number[];
  decision_threshold: number;
  dataset: string;
  model_loaded: boolean;
}

export interface ModelInfo {
  architecture: string;
  input_size: number[];
  classes: string[];
  model_loaded: boolean;
  device: string;
  dataset: string;
  dataset_revision?: string | null;
  decision_threshold?: number;
  default_model_id: string;
  models: ModelOption[];
}

export interface Prediction {
  model_id: string;
  model_name: string;
  prediction: "REAL" | "FAKE";
  confidence: number;
  probabilities: {
    real: number;
    fake: number;
  };
  decision_threshold: number;
  explanation_url: string;
  processing_time_ms: number;
}

export interface VideoFramePrediction {
  timestamp_seconds: number;
  frame_index: number;
  prediction: "REAL" | "FAKE";
  confidence: number;
  probabilities: {
    real: number;
    fake: number;
  };
}

export interface VideoGradCAMFrame {
  timestamp_seconds: number;
  frame_index: number;
  prediction: "REAL" | "FAKE";
  fake_probability: number;
  explanation_url: string;
}

export interface VideoPrediction {
  history_id: string | null;
  filename: string | null;
  analyzed_at: string | null;
  model_id: string;
  model_name: string;
  prediction: "REAL" | "FAKE";
  confidence: number;
  probabilities: {
    real: number;
    fake: number;
  };
  decision_threshold: number;
  aggregation_method: "median_fake_probability";
  aggregation_signals: {
    mean_fake_probability: number;
    median_fake_probability: number;
    maximum_fake_probability: number;
    suspicious_frame_proportion: number;
    suspicious_frame_count: number;
  };
  frames_analyzed: number;
  duration_seconds: number;
  frame_interval_seconds: number;
  fps: number;
  frame_predictions: VideoFramePrediction[];
  suspicious_timestamps_seconds: number[];
  gradcam_frames: VideoGradCAMFrame[];
  explanation_url: string | null;
  processing_time_ms: number;
  analysis_type: "frame_based_video";
}

export interface LiveCameraFramePrediction {
  model_id: string;
  model_name: string;
  prediction: "REAL" | "FAKE";
  confidence: number;
  probabilities: {
    real: number;
    fake: number;
  };
  decision_threshold: number;
  processing_time_ms: number;
  analyzed_at: string;
  analysis_type: "sampled_frame_live";
}

export interface HistoryRecord {
  id: string;
  filename: string;
  prediction: "REAL" | "FAKE";
  confidence: number;
  probabilities: {
    real: number;
    fake: number;
  };
  model_id: "model_a" | "model_b";
  model_name: string;
  decision_threshold: number;
  processing_time_ms: number;
  analyzed_at: string;
  explanation_url: string | null;
  explanation_available: boolean;
  media_type: "image" | "video";
  frames_analyzed: number | null;
  duration_seconds: number | null;
  frame_interval_seconds: number | null;
  aggregation_method: string | null;
}

export interface HistoryResponse {
  items: HistoryRecord[];
  total: number;
  limit: number;
  offset: number;
}

export interface EvaluationModel {
  id: string;
  name: string;
  architecture: string;
  dataset: string;
  input_size: number[];
  decision_threshold: number;
  threshold_artifact: unknown | null;
  model_loaded: boolean;
  best_epoch: number | null;
  best_validation_loss: number | null;
  validation_metrics: TestMetrics | null;
  test_metrics: TestMetrics | null;
  training_history: Array<Record<string, string>> | null;
  config: Record<string, unknown>;
}

export interface EvaluationReport {
  models: Record<string, EvaluationModel>;
  datasets: {
    deepguard_inventory: {
      sources?: Array<{
        name: string;
        official_file_inventory?: {
          real_images?: number;
          fake_images?: number;
          total_images?: number;
        };
      }>;
    };
    deepguard_split_summary: {
      sample_count?: number;
      split_counts?: Record<
        string,
        { images?: number; classes?: { REAL?: number; FAKE?: number } }
      >;
    };
    df40_extracted_test_inventory: {
      source: string;
      scope: string;
      real_files: number;
      fake_files: number;
      total_files: number;
      train_count: number | null;
      validation_count: number | null;
      dataset_total: number | null;
    };
  };
  explainability: {
    sample_count: number;
    sample_description: string;
    images_per_model: Record<string, number>;
    dataset_breakdown_per_model: Record<
      string,
      { real: number; fake: number }
    >;
    random_seed: number;
    gradcam: {
      target: string;
      target_layer: string;
      map_size: number[];
      raw_maps_present: boolean;
      raw_map_format: string;
    };
    quantitative_results_present: boolean;
    missing_outputs: string[];
    note: string;
  };
}

export const API_BASE_URL =
  process.env.NEXT_PUBLIC_API_BASE_URL?.replace(/\/$/, "") ??
  "http://127.0.0.1:8000";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE_URL}${path}`, init);
  } catch {
    throw new Error("Cannot reach the local analysis backend.");
  }
  if (!response.ok) {
    let detail = `Request failed (${response.status}).`;
    try {
      const body = (await response.json()) as { detail?: string };
      if (body.detail) detail = body.detail;
    } catch {
      // Keep the HTTP status message when the server does not return JSON.
    }
    throw new Error(detail);
  }
  if (response.status === 204) return undefined as T;
  return (await response.json()) as T;
}

export function getHealth(): Promise<ApiHealth> {
  return request<ApiHealth>("/api/health", { cache: "no-store" });
}

export function getModelInfo(): Promise<ModelInfo> {
  return request<ModelInfo>("/api/model-info", { cache: "no-store" });
}

export function getEvaluation(): Promise<EvaluationReport> {
  return request<EvaluationReport>("/api/evaluation", { cache: "no-store" });
}

export function analyzeImage(
  file: File,
  modelId: string,
): Promise<Prediction> {
  const formData = new FormData();
  formData.append("file", file);
  formData.append("model_id", modelId);
  return request<Prediction>("/api/predict", {
    method: "POST",
    body: formData,
  });
}

export function analyzeVideo(
  file: File,
  modelId: string,
  frameIntervalSeconds = 1,
): Promise<VideoPrediction> {
  const formData = new FormData();
  formData.append("file", file);
  formData.append("model_id", modelId);
  formData.append("frame_interval_seconds", String(frameIntervalSeconds));
  return request<VideoPrediction>("/api/predict-video", {
    method: "POST",
    body: formData,
  });
}

export function analyzeLiveFrame(
  blob: Blob,
  modelId: string,
): Promise<LiveCameraFramePrediction> {
  const formData = new FormData();
  formData.append("file", blob, "camera-frame.jpg");
  formData.append("model_id", modelId);
  return request<LiveCameraFramePrediction>("/api/predict-frame", {
    method: "POST",
    body: formData,
  });
}

export function getHistory(options: {
  search?: string;
  prediction?: "REAL" | "FAKE" | "";
  modelId?: "model_a" | "model_b" | "";
  sort?: "newest" | "oldest";
  limit?: number;
  offset?: number;
}): Promise<HistoryResponse> {
  const params = new URLSearchParams();
  if (options.search) params.set("search", options.search);
  if (options.prediction) params.set("prediction", options.prediction);
  if (options.modelId) params.set("model_id", options.modelId);
  if (options.sort) params.set("sort", options.sort);
  if (options.limit !== undefined) params.set("limit", String(options.limit));
  if (options.offset !== undefined) params.set("offset", String(options.offset));
  return request<HistoryResponse>(`/api/history?${params.toString()}`, {
    cache: "no-store",
  });
}

export function getHistoryRecord(id: string): Promise<HistoryRecord> {
  return request<HistoryRecord>(`/api/history/${encodeURIComponent(id)}`, {
    cache: "no-store",
  });
}

export async function deleteHistoryRecord(id: string): Promise<void> {
  await request<void>(`/api/history/${encodeURIComponent(id)}`, {
    method: "DELETE",
  });
}

export function clearHistory(): Promise<{ deleted_count: number }> {
  return request<{ deleted_count: number }>("/api/history", {
    method: "DELETE",
  });
}

export function getExplanationUrl(path: string): string {
  return new URL(path, `${API_BASE_URL}/`).toString();
}
