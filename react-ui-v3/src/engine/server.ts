// What the engine answers, route by route, as read from app/routes_*.py and app/api.py. A field is optional when some branch
// of the route leaves it out. Nothing here is derived: a screen that needs a computed figure gets it from src/engine/models/.
import type { BlendDiagnostics, ClipFx, IdentityBlend, Settings, TargetFaceInfo } from './types';
import type { QueueJob, QueueSnapshot } from './legacy';

/** POST answers that only say it worked. */
export interface Ack { status: string; message?: string }

// ── facesets (routes_faceset.py) ──
export interface FacesetEntry { filename: string; name: string; path: string; size: number; mtime: number; faces: number | null; thumb: string }
export interface FacesetLibrary { entries: FacesetEntry[]; dir: string; saved?: string; imported?: string; rebuilt?: number }

// ── models (routes_models.py, routes_model_catalog.py, routes_dfm.py) ──
export interface IntegrityFile {
  file: string; family?: string; required?: boolean; status: string; integrity_status?: string; admission_status?: string;
  usable?: boolean; bytes_done?: number; bytes_total?: number; error?: string;
}
export interface ModelIntegrity {
  /** 'unavailable' is this client's own: the engine did not answer. */
  phase: 'idle' | 'checking' | 'downloading' | 'ready' | 'degraded' | 'unavailable';
  message?: string; busy?: boolean; byte_integrity_ok?: boolean; strict_free_ready?: boolean; files?: IntegrityFile[];
  download_bytes_done?: number; download_bytes_total?: number; download_percent?: number | null; started_at?: number | null; finished_at?: number | null;
}
export type ChoiceStatus = 'ready' | 'unavailable' | 'unknown';
export interface EngineFile { file: string; state: string; rights?: string; sha256?: string | null }
export interface EngineChoice { name: string; state: ChoiceStatus; reason?: string; files?: EngineFile[] }
export interface EngineInventory {
  contract?: string; version?: number; swap_engines?: EngineChoice[]; families?: Record<string, EngineChoice[]>;
  load_history?: Array<{ model: string; provider: string; precision: string }>;
  optional_engines?: Array<{ name: string; media_kind: string; state: string; license_status: string; reason: string }>;
  geometry_bridge?: { requested: boolean; active: boolean; engine: string; reason: string };
}
export interface CatalogModel {
  name?: string; task: string; filename: string; description: string; sha256: string | null; size: number | null; license: string;
  default_precision: string; inputs: Record<string, Array<number | string>>; [key: string]: unknown;
}
export interface ModelCatalog { status: string; models: Record<string, CatalogModel>; swappers: CatalogModel[]; maskers: CatalogModel[]; restorers: CatalogModel[] }
export interface HelperModel { id: string; title: string; note: string; ready: boolean; files: Array<{ file: string; present: boolean; required: boolean; bytes: number }> }
/** `sidecar`: its settings file is beside it. `size` (the model's input side, px) comes with an import only. */
export interface DfmEntry { key: string; name: string; bytes: number; sidecar: boolean; size?: number }
export interface DfmLibrary { folder: string; models: DfmEntry[] }

// ── TensorRT cache (routes_trt_cache.py) ──
export interface TrtNamespace { name: string; kind: 'active' | 'stale' | 'unknown' | 'other'; size_mb: number; engines: number; modified: string | null }
export interface TrtCache {
  root: string; provider_active: string; active_namespace: string | null; status: 'not_loaded' | 'not_tensorrt' | 'ready' | 'not_built';
  active_engines: number; total_mb: number; stale_mb: number; loose_mb: number; loose_engines: number; namespaces: TrtNamespace[];
}
export interface TrtCleared { status: string; scope: string; removed: string[]; failed: string[]; freed_mb: number; after: TrtCache }

// ── storage (storage_manager.py) ──
export type StorageClass = 'SAFE_TO_DELETE' | 'REVIEW_BEFORE_DELETE' | 'PROTECTED';
export interface StorageItem {
  id: string; path: string; relative_path: string; category: string; classification: StorageClass; reason: string; regenerable: boolean;
  referenced: boolean; reference_count: number; size_bytes: number; is_directory: boolean; evidence: string;
}
export interface StorageReview {
  schema_version: number; project_root: string; active_work: boolean; active_reasons: string[]; items: StorageItem[]; deletion_policy: string;
  categories: Array<{ name: string; item_count: number; size_bytes: number; evidence?: string; [key: string]: unknown }>;
}
export interface StorageDeleted { deleted: StorageItem; inventory: StorageReview }

// ── saved projects (routes_projects.py, project_checkpoint.summarize) ──
export interface ProjectSummary {
  id: string; job_id: string | null; name: string; state: string; updated_at: string | number | null; safe_frame: number | null; next_frame: number | null;
  segments: number; plan_hash: string; recoverable: boolean; validation_errors: string[]; error: string; permission: boolean; project_file: string;
}
export interface ProjectDetail { project: ProjectSummary; record: Record<string, unknown> }
export interface ProjectConsent { consent_records: Array<Record<string, unknown>> }
/** load answers with the engine state and the clip's own tools; resume with a queue or a run; validate with `valid`. */
export interface ProjectReply {
  project?: ProjectSummary; valid?: boolean; state?: Record<string, unknown>; warnings?: string[]; clip_fx?: Partial<ClipFx> | null;
  identity_blend?: IdentityBlend | null; reasons?: string[]; files?: number; bytes?: number; [key: string]: unknown;
}

// ── split renders (routes_queue.py) ──
export interface Segment { index: number; job_id: string; state: string; label: string; start_frame: number; end_frame: number; frames: number; name: string; exists: boolean; bytes: number; error: string; fraction: number }
export interface JoinResult { ok: boolean; output?: string; segments?: string[]; source_audio?: boolean; audio?: string; verify?: Record<string, unknown> | null; automatic?: boolean; error?: string }
export interface SegmentGroup {
  group: string; target_name: string; target_media_id: string; count: number; segments: Segment[]; completed: number; present: number;
  can_join: boolean; join_blocked: string | null; joined: { name: string; exists: boolean; url: string; result: JoinResult | null };
}
/** POST /api/queue/join: finished jobs put into one file. */
export interface JoinedFile { path: string; url: string; name: string; absolute_path: string; segments: number }
export interface OrphanSegments { name: string; files: number; bytes: number; modified: number }
export interface OrphansDeleted { removed: string[]; failed: string[]; orphans: OrphanSegments[] }
export interface SegmentsJoined extends JoinResult { name: string; url: string; groups: SegmentGroup[] }
export interface SegmentRerendered { queue: QueueSnapshot; groups: SegmentGroup[] }

// ── runs and output files (api.py, routes_output.py, routes_export.py) ──
export interface StageReport {
  output?: string; ok?: boolean; state?: string; problems?: string[]; frames?: number; expected_frames?: number; orphans?: unknown[];
  color_preserved?: boolean; verified_target_frames?: number; faces_swapped?: number; wall_s?: number; [key: string]: unknown;
}
export interface RunReport { ok?: boolean; stages?: Partial<Record<string, StageReport>>; [key: string]: unknown }
export interface HistoryEntry {
  id: string; time?: number; outputs?: string[]; settings?: Record<string, unknown>; duration_s?: number | null; frames?: number | null;
  fps?: number | null; target?: string; report?: RunReport;
}
export interface HistoryReply { entries: HistoryEntry[] }
export interface OutputFile {
  name: string; kind: 'video' | 'image' | 'file'; url: string; path: string; absolute_path: string; mtime: number; size: number;
  provenance_status: string; content_verified: boolean; publishable: boolean;
}
export interface OutputList { output_path: string | null; files: OutputFile[] }
export interface ExportPreset { key: string; label: string; w: number; h: number }
export interface ExportedFile { path: string; url: string; name: string; absolute_path: string }

// ── this machine (routes_diagnostics.py) ──
export interface HardwareProfile {
  available: boolean; message?: string; gpu_name?: string; gpu?: string; gpu_vendor?: string; architecture?: string; vram_total_gb?: number; vram_available_gb?: number;
  cuda_available?: boolean; cuda_version?: string; driver_version?: string; tensorrt_available?: boolean; tensorrt_version?: string; onnxruntime_version?: string;
  nvdec_available?: boolean; nvenc_available?: boolean; nvdec_codecs?: string[]; nvenc_codecs?: string[]; fp16_supported?: boolean; bf16_supported?: boolean;
  int8_supported?: boolean; fp8_supported?: boolean; cpu_name?: string; cpu_physical_cores?: number; cpu_logical_cores?: number; cpu_performance_cores?: number;
  cpu_efficiency_cores?: number; ram_total_gb?: number; ram_available_gb?: number; platform?: string; device_profile?: Record<string, unknown>; [key: string]: unknown;
}
/** A figure the machine cannot give is absent. GB unless the name says otherwise. */
export interface SystemReading {
  gpu?: string; gpu_util?: number; gpu_mem_util?: number; gpu_temp?: number; gpu_power?: number; gpu_power_limit?: number; gpu_clock?: number;
  vram_total?: number; vram_used?: number; cpu_percent?: number; ram_total?: number; ram_used?: number; ram_available?: number; ram_committed?: number;
  ram_commit_limit?: number; swap_used?: number; swap_total?: number; swap_percent?: number; process_rss?: number; disk_free?: number; disk_total?: number;
  threads?: number; provider?: string; trt_precision?: string; nvdec_active?: boolean; batch_swap_active?: boolean; nvenc_active?: boolean; turbo_active?: boolean;
  pools?: { trt: number; detmask: number; detector: number; expr: number; vram_gb: number };
  hardware_profile?: HardwareProfile; runtime_scheduler?: Record<string, unknown>; tracking?: TrackingReport; fallbacks?: { total: number; sites: unknown };
  [key: string]: unknown;
}
export interface StageProfile { enabled: boolean; stages: Array<{ stage: string; total_s: number; share: number; calls: number; ms_per_call: number }>; message?: string }
export interface UpdateCheck {
  classification: string; available: boolean; reasons: string[]; candidate_sha: string | null; candidate_date: string | null; candidate_ref?: string | null;
  candidate_manifest: { present: boolean; valid: boolean; problems: string[] }; current: { sha?: string | null; date?: string | null; branch?: string | null; [key: string]: unknown };
  apply_channel: string; apply_gated: boolean | null; checked_at?: number | null; cached?: boolean;
}
export interface RuntimeEstimate {
  ms_per_frame: number | null; samples: number; source: string; total_ms: number | null; density_bucket: string | null; gpu: string; threads: number;
  precision: string; store: { entries: number; global_samples: number };
}
export interface AdvisorReply {
  ok: boolean; is_video: boolean; stats: Record<string, number>; message?: string;
  recommendations: Array<{ key: string; value: unknown; reason: string }>;
}

// ── tuning (routes_benchmark.py, routes_autotune.py, routes_recognition.py) ──
export interface BenchmarkChoice { value: string; label: string; detail: string; mode?: string; seconds?: number; frames?: number }
export interface BenchmarkPrompt {
  face_choices: BenchmarkChoice[]; mode_choices: BenchmarkChoice[]; default_faces: string; default_mode: string; active_models: Record<string, string>;
  model_summary: string; warnings: string[]; can_run: boolean; decline_notice: string;
}
export interface BenchmarkProgress {
  running: boolean; phase: string; status: string; frame: number; total_frames: number; frames_remaining: number; progress_pct: number; current_fps: number;
  average_fps: number; vram_used_mb: number; vram_total_mb: number; vram_pct: number; cpu_pct: number; gpu_pct: number | null; elapsed_sec: number; eta_sec: number | null;
  fps_series: number[]; vram_series: number[]; logs: string[]; error: string; done: boolean; cancelled: boolean;
}
export interface BenchmarkRow { setting: string; key: string; current: string; recommended: string; delta: string; note: string; changed: boolean; evidence: string; requires_restart: boolean }
export interface BenchmarkReport {
  ready: true; run_id: string; timestamp: string; score: number; score_basis: string; average_fps: number; p1_low_fps: number; peak_vram_mb: number; avg_latency_ms: number;
  p99_latency_ms: number; frames_processed: number; bottleneck: string; badge: string; badge_tone: string; badge_detail: string; bottleneck_evidence: string[];
  thermal: Record<string, unknown>; throttling_detected: boolean; active_models: Record<string, string>; workload: Record<string, unknown>; device: Record<string, unknown>;
  comparison: BenchmarkRow[]; presets: Record<string, unknown>; recommended_settings: Record<string, unknown>; applied: boolean; warnings: string[]; decline_notice: string;
}
export type BenchmarkResult = BenchmarkReport | { ready: false; running: boolean; error: string };
export interface SavedProfile {
  run_id: string; timestamp: string; score: number; avg_fps: number; p1_low_fps: number; workload: string; applied: boolean; active_models: Record<string, string>;
  recommended_settings: Record<string, unknown>;
}
export interface SettingsApplied {
  status: string; message?: string; applied?: Record<string, unknown> | boolean; pending?: Record<string, unknown>; skipped?: Record<string, unknown>;
  reverted?: Record<string, unknown>; restart_required?: boolean; [key: string]: unknown;
}
export interface TuneResult {
  status?: string; error?: string; started?: string; finished?: string; baseline?: string; provider_notes?: Record<string, string>;
  screen?: Array<{ arm: string; mean_fps: number; min_swaps: number; runs: number; excluded: string | null }>;
  confirm?: Array<{ arm: string; accepted: boolean; reason: string; improvement_pct: number | null; noise_pct: number | null; baseline_fps?: number; candidate_fps?: number; look_db?: number | null }>;
  winner?: { arm: string; provider: string; batch: number; fps: number; changed: boolean };
  encoder?: { codec: string; rows: Array<{ preset: string; fps: number | null; mbps?: number; decode_bound?: boolean; error?: string }>; picked: string | null; need_fps: number; applies: boolean; [key: string]: unknown };
  applied?: Record<string, unknown>; previous?: Record<string, unknown>; restart_required?: boolean; [key: string]: unknown;
}
export interface TuneStatus {
  ready: boolean; reason: string | null; target: string | null; available_frames: number;
  progress: { running: boolean; phase: string; status: string; arm: string | null; arms_done: number; arms_total: number; last_fps: number | null; log: string[]; error: string | null } | null;
  result: TuneResult | null; result_from_other_device: boolean; defaults: { screen_frames: number; confirm_frames: number; batches: number[]; presets: string[] };
}
export interface RecognitionModel {
  key: string; display_name: string; dim: number; description: string; input: string; color_space: string; quality_score: boolean; downloaded: boolean; status: string;
  status_reason: string; rights_profile: string; expected_size_bytes: number | null; installed_size_bytes: number | null; same_file_as: string[];
}
export interface RecognitionCurrent {
  selection: { model: string; provider: string }; advice: Record<string, unknown>; providers: Array<{ value: string; label: string; available: boolean; reason: string }>;
  active: Record<string, unknown> | null; scope: string;
}
export interface RecognitionApplied { status: string; model: string; provider: string; changed: boolean; degraded: boolean; active: Record<string, unknown>; message: string; after: RecognitionCurrent }

// ── live camera (routes_livecam.py, roop/virtualcam.py) ──
export interface LiveStats {
  latency_budget_ms: number; frames: number; keyframes: number; tracked_frames: number; scene_cuts: number; dropped_capture_frames: number;
  last_latency_ms: number; average_latency_ms: number; processing_fps: number; budget_exceeded: number; started_at: number;
}
export interface LiveStatus {
  active: boolean; error?: string | null; backend?: number; source_type?: string; target_id?: string | number | null; crop?: unknown; camera_index?: number; resolution?: string;
  fps_target?: number; detector_interval?: number; buffer_size?: number; virtual_camera?: string | null; audio?: Record<string, unknown> | null; stats?: LiveStats;
  stabilization?: unknown; vram?: { used_gb: number | null; total_gb: number | null };
}
export interface CaptureSource { id: string; kind: string; name: string; index?: number; hwnd?: number; title?: string; width?: number; height?: number; [key: string]: unknown }
export interface CaptureSources { webcams: CaptureSource[]; monitors: CaptureSource[]; windows: CaptureSource[] }
export interface AudioDevice { index: number; name: string; max_input_channels: number; max_output_channels: number; default_samplerate: number }

// ── signing and the timeline catalogue (api.py) ──
export interface ProvenanceReceipt {
  /** 'unknown' is this client's own: the engine did not answer. */
  status: 'ok' | 'unavailable' | 'unknown';
  reason?: string; schema?: string; algorithm?: string; legacy_schema?: string; disclosure?: string; enabled?: boolean; watermark_enabled?: boolean;
}
export interface ProvenanceCheck {
  status: string; verified: boolean; content_verified?: boolean; trusted?: boolean; manifest: Record<string, unknown> | null; reason: string; origin_claim?: string; media?: Record<string, unknown> | null;
}
export interface TimelineCatalog { status: string; ranges: Array<Record<string, unknown>>; total_ranges: number }
export interface PreflightWarning { check: 'signing' | 'model' | 'disk' | 'encoder' | 'trt' | 'enhancer' | 'resolution'; message: string }
export interface PreflightFix { action: 'switch_nvenc' | 'enable_restore_ultra'; label: string; codec?: string; enhancer?: string }
export interface PreflightReply { status: 'ready' | 'warning'; checks: Record<string, Record<string, unknown>>; warnings: PreflightWarning[]; auto_fixes: PreflightFix[] }
export interface Lut { name: string; path: string }
export interface Terms { text: string; version: string; acknowledged: boolean; source: string }

// ── review (routes_review.py, routes_quality.py) ──
export interface ReviewMetrics {
  items: number; answered: number; eligible: number; accepted?: number; coverage: number | null; left_alone_eligible?: number; abstention_eligible: number | null;
  ineligible?: number; abstention_ineligible?: number | null; false_additions: number; unknown_frames: number;
}
export interface ReviewEvent {
  seq: number; kind: string; frame: number; last_frame: number; track: number | string; reason: string; detail?: string; seconds?: number; answer: string; answers: string[];
}
export interface Review {
  id: string; created: number | string; revision: number; generation?: unknown; first_frame: number; frames: number; fps: number; parent?: string | null; unrepairable: string;
  left_out?: unknown; size: [number, number]; target: { name: string }; output: { name: string; exists: boolean }; open: number; metrics: ReviewMetrics; events?: ReviewEvent[];
}
/** `protected`: pixels of the face kept as they were. */
export interface ReviewFace { track: number; status: string; x0: number; y0: number; x1: number; y1: number; protected: number }
export interface ReviewPlan { mode: 'swap' | 'original'; owned: [number, number]; render: [number, number]; whole?: boolean; changed_settings: string[] }
export interface FaceException { status: string; reason: string; track: number | null; frames: number; ranges: Array<[number, number]> }
export interface QualityVideo { video: string; frames: number; outcome: Record<string, number>; exceptions: FaceException[] }
export interface QualityExceptions { videos: Array<Partial<QualityVideo> & Record<string, unknown>> }
export interface QualityReport {
  ok: boolean; is_video?: boolean; sampled?: number; has_source?: boolean; message?: string; detection_rate?: number;
  metrics?: { overall_score: number; grade: string; [key: string]: number | string };
}

// ── tracking of the running job (routes_trajectory.py) ──
export interface TrackingReport { available: boolean; settings: Record<string, string | number | boolean>; job: Record<string, string | number> | null }
export interface TrajectoryPose {
  available: boolean; reason?: string; frame?: number | null; requested?: number; frame_start?: number; first_frame?: number | null; last_frame?: number | null; pose_convention?: string;
  faces?: Array<{ track: number; yaw: number | null; pitch: number | null; roll: number | null; flags: number; bbox: number[]; scale: number; state: string; opacity: number | null; visible_anchor_ratio: number | null; cutout: boolean }>;
}

/** A file a tool made (/api/extras/*). */
export interface EditedFile { path: string; url: string; name: string; absolute_path: string; kind: 'image' | 'video' }
export interface FaceRadar {
  buckets: Record<string, { label: string; count: number }>; bucket_order: string[]; missing: string[]; total: number;
  /** Degrees: + yaw is turned to the viewer's right, + pitch is tilted down. */
  faces: Array<{ index: number; yaw: number; pitch: number; bucket: string; sharpness: number; score: number }>;
  prune_preview: { remove: Array<{ index: number; reason: 'blurry' | 'duplicate' }> } | null;
}
export interface MorphCandidate { id: string; kind: 'source' | 'library' | 'facemgr'; label: string; thumb: string; faces?: number | null; available: boolean; reason: string | null }
export interface MorphRequest { components: Array<{ id: string; weight: number }>; mode: 'slerp' | 'linear'; deidentify: { enabled: boolean; references: string[]; max_cosine?: number } }
/** The new identity itself is not sent, only how close it is to each part. */
export interface MorphSummary { components: Array<{ id: string; label: string }>; cosine_to_each: number[]; warning: string | null; deidentify: { satisfied: boolean; reason: string | null } | null }
export interface RuntimeReport { sections?: Record<string, { status?: string; values?: Record<string, unknown> }> }

export type { BlendDiagnostics, QueueJob, QueueSnapshot, Settings, TargetFaceInfo };
