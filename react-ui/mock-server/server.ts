import express from 'express';
import http from 'http';
import path from 'path';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'url';
import { WebSocketServer, WebSocket } from 'ws';
import { createServer as createViteServer } from 'vite';
import multer from 'multer';
import { installMockQueue } from './mockQueue';
import { mouthTelemetry, normalizeMouthCustody, type MouthJob } from './mouthCustody';
import * as identityMock from './identityMock';
import { buildStages, precisionSection, IdentityBlendResponse, TrtCacheSnapshot, AutotuneSnapshot, RecognitionCurrent, SegmentStatus, KeyframeOverride } from './pipelineTypes';

// This is a MOCK of app/api.py: simulated swaps, invented telemetry, SVG
// placeholders instead of frames. It exists so the React UI can be developed
// without a GPU or the Python backend. Nothing in production runs it.
// The batch queue (/api/queue/*) is simulated in mockQueue.ts: per-job progress
// is a counter, "dispatch validation" is a lookup against these arrays, and no
// guarantee of app/routes_queue.py is proven by anything the mock does.
// Paths are relative to this file, not to the working directory.
const UI_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const providerBenchmarkResult = JSON.parse(readFileSync(path.join(UI_ROOT, '.render-check', 'provider-matrix.fixture.json'), 'utf8')) as Record<string, unknown>;

const upload = multer({ limits: { fileSize: 500 * 1024 * 1024 } });

// SVG helper to generate crisp preview thumbnails
function createSampleFaceSvg(label: string, subtitle: string, bg1: string, bg2: string, seed = 1): string {
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512" width="512" height="512">
    <defs>
      <linearGradient id="bg_${seed}" x1="0%" y1="0%" x2="100%" y2="100%">
        <stop offset="0%" stop-color="${bg1}" />
        <stop offset="100%" stop-color="${bg2}" />
      </linearGradient>
      <filter id="shadow_${seed}">
        <feDropShadow dx="0" dy="8" stdDeviation="16" flood-color="#000" flood-opacity="0.4" />
      </filter>
    </defs>
    <rect width="512" height="512" fill="url(#bg_${seed})" />
    <!-- Grid overlay -->
    <path d="M0 64h512M0 128h512M0 192h512M0 256h512M0 320h512M0 384h512M0 448h512M64 0v512M128 0v512M192 0v512M256 0v512M320 0v512M384 0v512M448 0v512" stroke="rgba(255,255,255,0.05)" stroke-width="1"/>
    
    <!-- Stylized Face silhouette -->
    <g filter="url(#shadow_${seed})">
      <!-- Head / Hair -->
      <path d="M176 180 C160 100, 352 100, 336 180 C368 200, 368 300, 336 340 C304 400, 208 400, 176 340 C144 300, 144 200, 176 180 Z" fill="#2d3748" />
      <!-- Face shape -->
      <ellipse cx="256" cy="245" rx="76" ry="96" fill="#fed7aa" />
      <!-- Eyes -->
      <ellipse cx="226" cy="230" rx="9" ry="6" fill="#1e293b" />
      <ellipse cx="286" cy="230" rx="9" ry="6" fill="#1e293b" />
      <!-- Pupils / reflection -->
      <circle cx="228" cy="229" r="2.5" fill="#fff" />
      <circle cx="288" cy="229" r="2.5" fill="#fff" />
      <!-- Nose bridge & tip -->
      <path d="M256 226 L254 252 L262 254" stroke="#d97706" stroke-width="2.5" fill="none" stroke-linecap="round" />
      <!-- Mouth -->
      <path d="M236 280 Q256 294 276 280" stroke="#b91c1c" stroke-width="3" fill="none" stroke-linecap="round" />
      <!-- Jaw contour line -->
      <path d="M192 240 Q256 350 320 240" stroke="rgba(217, 119, 6, 0.4)" stroke-width="2" fill="none" stroke-dasharray="4 4"/>
      
      <!-- Keypoint landmarks dots -->
      <circle cx="226" cy="230" r="3" fill="#38bdf8" />
      <circle cx="286" cy="230" r="3" fill="#38bdf8" />
      <circle cx="256" cy="254" r="3" fill="#38bdf8" />
      <circle cx="236" cy="280" r="3" fill="#38bdf8" />
      <circle cx="276" cy="280" r="3" fill="#38bdf8" />
    </g>

    <!-- UI Badge / Text -->
    <rect x="24" y="420" width="464" height="68" rx="12" fill="rgba(15, 23, 42, 0.85)" stroke="rgba(255,255,255,0.15)" stroke-width="1" />
    <text x="44" y="450" fill="#f8fafc" font-family="system-ui, -apple-system, sans-serif" font-size="17" font-weight="700">${label}</text>
    <text x="44" y="472" fill="#94a3b8" font-family="system-ui, -apple-system, sans-serif" font-size="13">${subtitle}</text>
    <rect x="420" y="438" width="52" height="24" rx="6" fill="#0284c7" />
    <text x="446" y="455" fill="#fff" font-family="system-ui, -apple-system, sans-serif" font-size="11" font-weight="700" text-anchor="middle">512px</text>
  </svg>`;
  return `data:image/svg+xml;base64,${Buffer.from(svg).toString('base64')}`;
}

function createSampleTargetSvg(label: string, frame: number, total: number, isVideo: boolean, seed = 2): string {
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 360" width="640" height="360">
    <defs>
      <linearGradient id="tbg_${seed}" x1="0%" y1="0%" x2="100%" y2="100%">
        <stop offset="0%" stop-color="#0f172a" />
        <stop offset="100%" stop-color="#1e1b4b" />
      </linearGradient>
    </defs>
    <rect width="640" height="360" fill="url(#tbg_${seed})" />
    <!-- Subtle camera scene bokeh -->
    <circle cx="140" cy="110" r="90" fill="#3b82f6" opacity="0.12" />
    <circle cx="510" cy="240" r="120" fill="#6366f1" opacity="0.1" />
    <circle cx="340" cy="180" r="60" fill="#06b6d4" opacity="0.15" />
    
    <!-- Target Actor Figure -->
    <g transform="translate(60, 10)">
      <ellipse cx="260" cy="140" rx="55" ry="70" fill="#fed7aa" />
      <!-- Eyes and features -->
      <ellipse cx="240" cy="130" rx="7" ry="5" fill="#0f172a" />
      <ellipse cx="280" cy="130" rx="7" ry="5" fill="#0f172a" />
      <path d="M260 128 L258 148 L264 150" stroke="#ea580c" stroke-width="2" fill="none" />
      <path d="M246 170 Q260 180 274 170" stroke="#991b1b" stroke-width="2.5" fill="none" />
      <!-- Body / Shoulders -->
      <path d="M170 290 C180 210, 340 210, 350 290 Z" fill="#334155" />
      <!-- Detection bounding box overlay -->
      <rect x="190" y="60" width="140" height="160" rx="8" fill="none" stroke="#22c55e" stroke-width="2" stroke-dasharray="6 4" />
      <rect x="190" y="42" width="80" height="18" rx="4" fill="#22c55e" />
      <text x="230" y="55" fill="#0f172a" font-family="system-ui" font-size="11" font-weight="800" text-anchor="middle">Face #0 · 99%</text>
    </g>

    <!-- Cinema Bars / Info Footer -->
    <rect x="0" y="305" width="640" height="55" fill="rgba(10, 15, 30, 0.9)" />
    <text x="24" y="332" fill="#f8fafc" font-family="system-ui" font-size="14" font-weight="600">${label}</text>
    <text x="24" y="348" fill="#94a3b8" font-family="system-ui" font-size="11">${isVideo ? `Video clip (30 FPS) · Frame ${frame} of ${total}` : `Still high-res photograph`}</text>
    
    <rect x="530" y="320" width="86" height="24" rx="4" fill="#1e293b" stroke="#334155" stroke-width="1" />
    <text x="573" y="336" fill="#38bdf8" font-family="monospace" font-size="11" font-weight="700" text-anchor="middle">${isVideo ? `FR ${frame}/${total}` : 'STILL'}</text>
  </svg>`;
  return `data:image/svg+xml;base64,${Buffer.from(svg).toString('base64')}`;
}

// Initial source faces and target videos/images
const sourceThumbs = [
  createSampleFaceSvg('Source Alpha (Frontal)', 'Pitch: 0.0° · Yaw: -1.2° · Roll: 0.5°', '#1e293b', '#0f172a', 1),
  createSampleFaceSvg('Source Beta (3/4 Angle)', 'Pitch: -2.4° · Yaw: 24.1° · Roll: 1.1°', '#1e1b4b', '#090d16', 2),
  createSampleFaceSvg('Source Gamma (Studio)', 'Pitch: 1.1° · Yaw: -8.4° · Roll: -0.2°', '#14532d', '#052e16', 3),
];

// `id` and `name` are what the real /api/state.source_faces_info carries
// (source_gallery._get_source_faces_info): the queue re-resolves a job's
// faceset by `id`, the Batch Matrix labels it by `name`.
const sourceInfo = [
  { index: 0, id: '/mock/facesets/source_alpha.png', name: 'source_alpha.png', path: 'source_alpha.png', width: 512, height: 512, count: 1, poses: ['Frontal'], angles: { pitch: 0.0, yaw: -1.2, roll: 0.5 }, quality: 0.98, landmarks: 106 },
  { index: 1, id: '/mock/facesets/source_beta.png', name: 'source_beta.png', path: 'source_beta.png', width: 512, height: 512, count: 1, poses: ['Right 3/4'], angles: { pitch: -2.4, yaw: 24.1, roll: 1.1 }, quality: 0.95, landmarks: 106 },
  { index: 2, id: '/mock/facesets/source_gamma.png', name: 'source_gamma.png', path: 'source_gamma.png', width: 512, height: 512, count: 1, poses: ['Frontal'], angles: { pitch: 1.1, yaw: -8.4, roll: -0.2 }, quality: 0.97, landmarks: 106 },
];

// Match the stable `media_id` the real queue uses for target resolution.
const targetEntries = [
  {
    id: 0,
    media_id: 'mock-media-0001',
    name: 'interview_scene_1080p.mp4',
    filename: 'interview_scene_1080p.mp4',
    preview_available: true,
    startframe: 0,
    endframe: 180,
    start_frame: 0,
    end_frame: 180,
    frames: 180,
    fps: 30,
    is_video: true,
  },
  {
    id: 1,
    media_id: 'mock-media-0002',
    name: 'commercial_portrait.png',
    filename: 'commercial_portrait.png',
    preview_available: true,
    startframe: 0,
    endframe: 1,
    start_frame: 0,
    end_frame: 1,
    frames: 1,
    fps: 0,
    is_video: false,
  },
];

const targetThumbs = [
  createSampleTargetSvg('interview_scene_1080p.mp4', 1, 180, true, 101),
  createSampleTargetSvg('commercial_portrait.png', 1, 1, false, 102),
];

const targetFacesList: string[] = [
  createSampleFaceSvg('Target Face (Lead)', 'Person 1 · Detected at frame 1', '#1e293b', '#0f172a', 51),
];
let targetGroupsList: number[] = [0];
let targetNamesList: string[] = ['Actor Lead (Person 1)'];
let targetFacesInfoList: any[] = [
  { index: 0, person: 'Person 1', landmarks: 106, gender: 'female', age: 26, bbox: [190, 60, 320, 340], width: 320, height: 340, pose: 'Front' },
];
let storedProfiles: any[] = [];

function getTargetFacesPayload(extra: Record<string, any> = {}) {
  return {
    target_faces: targetFacesList,
    target_groups: targetGroupsList,
    target_names: targetNamesList,
    target_faces_info: targetFacesInfoList,
    count: targetFacesList.length,
    ...extra,
  };
}

// App global state
let activeHardwareProfile = 'desktop'; // 'desktop' (RTX 4070) or 'laptop' (RTX 3060)

let appSettings: Record<string, any> = {
  provider: 'cuda',
  trt_precision: 'mixed',
  force_cpu: false,
  auto_thread_selection: true,
  face_detector_threshold: 0.50,
  face_detector_nms: 0.3,
  detector_scale_pyramid: 'auto',
  max_threads: 10,
  memory_limit: 0,
  perf_trt_pool: 2,
  perf_detmask_pool: 2,
  perf_detector_pool: 2,
  perf_expr_pool: 1,
  perf_encoder_preset: 'auto',
  perf_nvdec: 'auto',
  perf_batch_swap: 'auto',
  perf_profile: 'Desktop Workstation (RTX 4070)',
  cpu_ort_intra_threads: 'auto',
  cpu_ort_inter_threads: 'auto',
  cpu_ffmpeg_threads: 'auto',
  perf_ort_arena_strategy: 'auto',
  perf_cudnn_conv_algo: 'auto',
  perf_gpu_mem_limit: 'auto',
  recognizer: 'default',
  face_demarcate: 'auto',
  track_stitch: 'auto',
  verify_swap: 'auto',
  upright_remeasure: 'auto',
  process_priority: 'auto',
  output_image_format: 'png',
  output_video_format: 'mp4',
  output_video_codec: 'libx264',
  video_quality: 14,
  use_os_temp_folder: false,
  output_show_video: true,
  server_share: false,
  clear_output: false,
  server_name: '',
  server_port: 3000,
  output_template: '{file}_{time}',
  faceset_library_path: '',
  selected_theme: 'Default',
  custom_themes: [],
  theme_follow_system: false,
  theme_dark: 'Default',
  theme_light: 'Glass Light',
  selected_enhancer: 'UltraMax',
  ultramax_texture_detail: 0.42,
  ultramax_grain_match: 0.30,
  ultramax_local_color: true,
  ultramax_eye_protect: 0.65,
  swap_model: 'realswap',
  mask_engine: 'RealityUX',
  // 3-stage pipeline controls (react-ui PipelineControls.jsx); the same names and defaults as app/settings.py.
  prepass_detect_interval: 1,
  temporal_smart_skip: false,
  auto_bypass_restorer_native_swap: false,
  restore_ultra_frequency_blend: true,
  // Stage 11 (app/settings.py): Expression & Gaze Fidelity and the identity crossover lock.
  pupil_gaze_retention: 0.0,
  micro_expression_restore: 0.0,
  inner_mouth_preserve: false,
  identity_lock: false,
  identity_lock_margin: 0.08,
  identity_lock_hold: 3,
  mask_engine_2: 'None',
  mask_clip_text: 'cup,hands,hair,banana',
  face_detection_mode: 'Selected face',
  blend_ratio: 0.85,
  face_mask_blend: 25.0,
  mouth_mask_blend: 10.0,
  stabilize_face: true,
  stabilize_enhancer: true,
  stabilize_enhancer_strength: 0.6,
  merger_sharpen: 0.55,
  color_transfer_mode: 'lct',
  codeformer_fidelity: 0.75,
  subsample_size: 256,
  upscale: '256px',
  // Stage 21: Stereoscopic 3D & VR Viewport
  stereo_mode: 'MONO_2D',
  // Stage 22: VFX Multi-Pass & Local Cryptographic Provenance
  vfx_multi_pass: false,
  vfx_export_matte: true,
  vfx_export_crops: true,
  enable_provenance_signer: true,
  embed_provenance_watermark: false,
  provenance_disclosure: 'AI-generated synthetic media produced with Roop Ultimate.',
  // Stage 18: WebGL2 3D .cube LUT Color Grading & Broadcast Scopes
  lut_path: '',
  lut_bake: false,
  lut_opacity: 1.0,
  color_temperature: 0.0,
  color_tint: 0.0,
  color_vibrance: 0.0,
  color_skin_protect: 1.0,
  color_lift: 0.0,
  color_gamma: 1.0,
  color_gain: 1.0,
};
// What a fresh install starts with: /api/settings/defaults must not follow later edits (the engine
// loads a throwaway Settings from a missing file), or "reset to default" is a no-op in the mock.
const defaultAppSettings: Record<string, any> = JSON.parse(JSON.stringify(appSettings));

// Target and source selection
let selectedSourceIndex = 0;
let selectedTargetIndex = 0;
let currentFrame = 1;

// Progress / swap job state
interface ProgressState {
  processing: boolean;
  paused: boolean;
  pause_requested: boolean;
  stop_requested: boolean;
  progress: number;
  desc: string;
  error: string;
  current_frame: number;
  total_frames: number;
  fps: number;
  eta_seconds: number;
  output_filename: string;
  runtime: any;
}

function getHardwareTelemetry(isProcessing = false) {
  const isDesktop = activeHardwareProfile === 'desktop';
  return {
    sections: {
      HARDWARE: {
        values: {
          gpu: { value: isDesktop ? 'NVIDIA GeForce RTX 4070 (12GB)' : 'NVIDIA GeForce RTX 3060 Laptop (6GB)' },
          vram: { total_gb: isDesktop ? 12.0 : 6.0, free_gb: isDesktop ? 9.07 : 3.82 },
          ram: { total_gb: isDesktop ? 32.0 : 16.0, free_gb: isDesktop ? 22.4 : 10.1 },
          tdp: { value: isDesktop ? '142W / 200W' : '68W / 85W' },
          temperature: { value: '54°C' },
          pcie: { value: 'PCIe 4.0 x16 (Full Bandwidth)' },
        },
      },
      POOLING: {
        values: {
          workers: { configured: isDesktop ? 10 : 4, active: isProcessing ? (isDesktop ? 10 : 4) : 0 },
          trt_pool: { configured: isDesktop ? 2 : 0, active: isProcessing ? (isDesktop ? 2 : 0) : 0 },
          detmask_pool: { configured: isDesktop ? 2 : 0, active: isProcessing ? (isDesktop ? 2 : 0) : 0 },
          detector_pool: { configured: isDesktop ? 2 : 0, active: isProcessing ? (isDesktop ? 2 : 0) : 0 },
          hard_cap_mb: { value: isDesktop ? '4096 MB' : '1536 MB' },
        },
      },
      PRECISION: precisionSection(String(appSettings.trt_precision || 'mixed'), String(appSettings.trt_precision || 'mixed')),
      STABILIZATION: {
        values: {
          blend_ratio: { value: 0.85 },
          face_mask_blend: { value: 25 },
          merger_sharpen: { value: 0.55 },
          stabilize_enhancer_strength: { value: 0.6 },
          one_euro_filter: { value: 'Active (Adaptive Frequency)' },
        },
      },
    },
  };
}

// Viseme Mouth Custody of the job in flight (null while idle): what /ws/telemetry reports under mouth_mode / mouth_fallback.
let mouthJob: MouthJob | null = null;
const targetHasAudio = (index: number): boolean => {
  const t = targetEntries[index] as { frames?: number; has_audio?: boolean } | undefined;
  return !!t && (t.frames ?? 0) > 1 && t.has_audio !== false;
};

let progressState: ProgressState = {
  processing: false,
  paused: false,
  pause_requested: false,
  stop_requested: false,
  progress: 0.0,
  desc: 'Ready',
  error: '',
  current_frame: 0,
  total_frames: 0,
  fps: 0,
  eta_seconds: 0,
  output_filename: '',
  runtime: getHardwareTelemetry(false),
};

// History & Output galleries
const historyRuns: any[] = [
  {
    id: 'run_sample_01',
    timestamp: Date.now() - 3600000,
    target: 'interview_scene_1080p.mp4',
    source: 'source_alpha.png',
    frames: 180,
    duration: '24.2s',
    avg_fps: 28.5,
    enhancer: 'UltraMax',
    model: 'realswap',
    output: '/api/file/output_interview_swapped.mp4',
  },
];

const outputFiles: any[] = [
  {
    name: 'interview_swapped_final.mp4',
    size: '18.4 MB',
    date: new Date(Date.now() - 3600000).toISOString(),
    url: '/api/file/interview_swapped_final.mp4',
    thumb: targetThumbs[0],
    frames: 180,
    resolution: '1920x1080',
  },
  {
    name: 'portrait_swapped_ultramax.png',
    size: '3.2 MB',
    date: new Date(Date.now() - 7200000).toISOString(),
    url: '/api/file/portrait_swapped_ultramax.png',
    thumb: targetThumbs[1],
    frames: 1,
    resolution: '1024x1024',
  },
];

// Active swap job timer
let swapInterval: NodeJS.Timeout | null = null;

function simulateSwapProcess() {
  if (swapInterval) clearInterval(swapInterval);
  const total = targetEntries[selectedTargetIndex]?.frames || 120;
  let frame = 0;
  progressState = {
    ...progressState,
    processing: true,
    paused: false,
    pause_requested: false,
    stop_requested: false,
    progress: 0.0,
    current_frame: 0,
    total_frames: total,
    fps: activeHardwareProfile === 'desktop' ? 31.4 : 18.2,
    eta_seconds: Math.round(total / (activeHardwareProfile === 'desktop' ? 31.4 : 18.2)),
    desc: `Swapping with ${appSettings.swap_model} + ${appSettings.selected_enhancer}...`,
    error: '',
    output_filename: '',
    runtime: getHardwareTelemetry(),
  };

  swapInterval = setInterval(() => {
    if (!progressState.processing) {
      if (swapInterval) clearInterval(swapInterval);
      return;
    }
    if (progressState.paused) return;

    frame += 4;
    if (frame >= total) {
      frame = total;
      progressState.processing = false;
      progressState.progress = 1.0;
      progressState.current_frame = total;
      progressState.desc = 'Swap finished successfully';
      const outName = `output_${Date.now().toString().slice(-4)}_${targetEntries[selectedTargetIndex]?.name || 'media.mp4'}`;
      progressState.output_filename = outName;
      outputFiles.unshift({
        name: outName,
        size: '14.2 MB',
        date: new Date().toISOString(),
        url: `/api/file/${outName}`,
        thumb: targetThumbs[selectedTargetIndex],
        frames: total,
        resolution: '1920x1080',
      });
      historyRuns.unshift({
        id: `run_${Date.now()}`,
        timestamp: Date.now(),
        target: targetEntries[selectedTargetIndex]?.name || 'media.mp4',
        source: sourceInfo[selectedSourceIndex]?.path || 'source.png',
        frames: total,
        duration: '12.6s',
        avg_fps: progressState.fps,
        enhancer: appSettings.selected_enhancer,
        model: appSettings.swap_model,
        output: `/api/file/${outName}`,
      });
      if (swapInterval) clearInterval(swapInterval);
    } else {
      progressState.current_frame = frame;
      progressState.progress = Number((frame / total).toFixed(3));
      const remainingFrames = total - frame;
      progressState.eta_seconds = Math.max(1, Math.round(remainingFrames / progressState.fps));
      progressState.desc = `Processing frame ${frame}/${total} (${progressState.fps} fps) · ${appSettings.selected_enhancer}`;
    }
  }, 100);
}

async function startServer() {
  const app = express();
  const PORT = Number(process.env.PORT) || 3000;

  // Every response says so, so a UI pointed at the wrong port cannot mistake
  // simulated numbers for a real render.
  app.use((req, res, next) => {
    res.setHeader('X-Mock-Server', 'true');
    next();
  });
  app.use(express.json({ limit: '50mb' }));
  app.use(express.urlencoded({ extended: true, limit: '50mb' }));

  // Create HTTP server & WebSocket for telemetry
  const server = http.createServer(app);
  // Two sockets share the server, so each is `noServer` and one upgrade listener routes by path:
  // a `path`-bound ws server answers every OTHER path with 400, which would kill its sibling.
  const wss = new WebSocketServer({ noServer: true });
  const statusWss = new WebSocketServer({ noServer: true });
  server.on('upgrade', (req, socket, head) => {
    // An upgraded socket has no error listener until ws adopts it, and never gets one on other paths: a client
    // that resets it (a closing test browser) would take the whole mock down.
    socket.on('error', () => socket.destroy());
    const pathname = (req.url || '').split('?')[0];
    const target = pathname === '/ws/telemetry' ? wss : pathname === '/ws/v1/pipeline/status' ? statusWss : null;
    if (target) target.handleUpgrade(req, socket, head, (ws) => target.emit('connection', ws, req));
  });

  // /api/v1/pipeline/status, as app/routes_pipeline_status.py serves it: a snapshot on connect and
  // another whenever the registry changes. The e2e suite drives it through POST /__mock/pipeline.
  // One row of the backend registry (app/roop/pipeline_status.py). `kind` is a STAGE_* name; any other field the
  // e2e suite posts (model, tag, ...) rides along untouched.
  interface PipelineActive { kind: string; since: number; [field: string]: unknown }
  const pipeline = { seq: 0, active: [] as PipelineActive[], lastCompile: null as Record<string, unknown> | null };
  const pipelineSnapshot = () => {
    const nowS = Date.now() / 1000;
    const active = pipeline.active.map((a) => ({ ...a, elapsed_s: Math.max(0, nowS - Number(a.since)) }));
    return {
      seq: pipeline.seq,
      time: nowS,
      active,
      compiling: active.some((a) => a.kind === 'STAGE_COMPILING_TRT'),
      canary: active.some((a) => a.kind === 'STAGE_RUNNING_CANARY'),
      governor: { throttles: 0, last: null },
      last_compile: pipeline.lastCompile,
      segments: {},
      events: [],
    };
  };
  statusWss.on('connection', (ws: WebSocket) => {
    let last = -1;
    const timer = setInterval(() => {
      if (ws.readyState !== WebSocket.OPEN || pipeline.seq === last) return;
      last = pipeline.seq;
      ws.send(JSON.stringify(pipelineSnapshot()));
    }, 100);
    ws.on('close', () => clearInterval(timer));
  });
  app.get('/api/v1/pipeline/status', (req, res) => res.json(pipelineSnapshot()));
  app.post('/__mock/pipeline', (req, res) => {
    const rows: Array<Record<string, unknown>> = Array.isArray(req.body?.active) ? req.body.active : [];
    pipeline.active = rows.map((a): PipelineActive => ({ since: Date.now() / 1000 - Number(a.elapsed_s || 0), kind: String(a.kind ?? ''), ...a }));
    // The registry keeps the last finished compile for the whole session; a post without the field leaves it alone.
    if ('last_compile' in (req.body ?? {})) pipeline.lastCompile = req.body.last_compile ?? null;
    pipeline.seq += 1;
    res.json({ ok: true, seq: pipeline.seq });
  });

  wss.on('connection', (ws: WebSocket) => {
    const timer = setInterval(() => {
      if (ws.readyState === WebSocket.OPEN) {
        const isDesktop = activeHardwareProfile === 'desktop';
        ws.send(JSON.stringify({
          fps: progressState.processing ? progressState.fps : 0,
          fps_basis: 'retired',
          // The real frame carries the current rate beside the run average (null while idle); pillModel's fpsText reads it.
          fps_now: progressState.processing ? progressState.fps : null,
          // Viseme Mouth Custody (api._mouth_custody_flat): constant while idle; typed against the contract.
          ...mouthTelemetry(mouthJob, progressState.processing),
          current_frame: progressState.current_frame,
          total_frames: progressState.total_frames,
          progress: progressState.progress,
          vram_used_gb: isDesktop ? (progressState.processing ? 9.07 : 3.2) : (progressState.processing ? 4.8 : 2.1),
          vram_total_gb: isDesktop ? 12.0 : 6.0,
          gpu_util: progressState.processing ? 98 : 12,
          temp_c: 56,
          active_workers: progressState.processing ? (isDesktop ? 10 : 4) : 0,
          status: progressState.desc,
          // stage / stages / summary, as stage_telemetry.snapshot() puts them on the real frame.
          ...buildStages(progressState.progress, progressState.processing, progressState.fps),
        }));
      }
    }, 500);

    ws.on('close', () => clearInterval(timer));
  });

  // ── Meta & Settings Endpoints ──────────────────────────────────────────
  app.get('/api/meta', (req, res) => {
    res.json({
      mock: true,
      git_version: 'v2.5.0-ultimate',
      installed_commit: { sha: 'a'.repeat(40), short: 'a'.repeat(12), date: '2026-09-22T00:00:00+00:00' },
      providers: ['cuda', 'tensorrt', 'cpu'],
      trt_precisions: ['mixed', 'fp32'],
      enhancers: [
        'None',
        'Adaptive',
        'Codeformer',
        'Codeformer (fp16)',
        'DMDNet',
        'GFPGAN',
        'GPEN 256',
        'GPEN 256 Pro',
        'GPEN Realistic',
        'GPEN',
        'GPEN Ultimate',
        'Restoreformer++',
        'Restore Ultra',
        'UltraMax',
        'KEEP (sidecar)',
        'Tile Diffusion Synthesizer',
      ],
      restoration_modes: ['Fast / Realtime', 'Balanced', 'VFX / Master Quality', 'Custom'],
      swap_models: [
        'realswap',
        'inswapper',
        'reswapper',
        'hyperswap',
        'hyperswap_1b',
        'hyperswap_1c',
        'ghost_1',
        'ghost_2',
        'ghost_3',
        'simswap',
        'simswap_512',
        'hififace',
        'blendswap',
        'uniface',
        'instyleswapper_a',
        'instyleswapper_b',
        'instyleswapper_c',
        'cscs',
        'alpha_256',
        'alphaface_256',
        'hyperswap_1a_256',
        'hyperswap_1b_256',
        'hyperswap_1c_256',
        'hyperswap_256',
        'hyperswap_1a_512',
        'hyperswap_1b_512',
        'hyperswap_1c_512',
        'hyperswap_512',
        'reswapper_128',
        'reswapper_256',
      ],
      face_detection_modes: [
        'First found',
        'All input faces',
        'All female',
        'All male',
        'All faces',
        'Selected face',
        'Selected people',
      ],
      mask_engines: [
        'None',
        'Clip2Seg',
        'DFL XSeg',
        'Face Parser (BiSeNet)',
        'RealityUX',
        'Face Occluder',
        'Face Occluder v3 (XSeg-3)',
        'Segment Anything (MobileSAM)',
        'Segment Anything (FastSAM)',
        'Segment Anything 2 (tracked)',
      ],
      sam2_model_sizes: ['tiny', 'small', 'base_plus', 'large'],
      color_transfer_modes: ['none', 'rct', 'lct', 'mkl', 'idt'],
      detector_engines: ['scrfd', 'yoloface', 'retinaface', 'retinaface_r50', 'retinaface_r50_gpu', 'yunet'],
      encoder_presets: ['auto', 'ultrafast', 'superfast', 'veryfast', 'faster', 'fast', 'medium', 'slow', 'slower', 'veryslow'],
      pool_sizes: ['auto', '1', '2', '3', '4', '5', '6', '7', '8', '10', '12', '16'],
      tristate: ['auto', 'on', 'off'],
      recognizers: ['default', 'adaface'],
      lipsync_models: ['wav2lip', 'musetalk'],
      priorities: ['auto', 'high', 'above_normal', 'normal'],
      no_face_actions: ['Use untouched original frame', 'Blank frame', 'Skip frame'],
      upscale: ['128px', '256px', '512px'],
      output_methods: ['File', 'Virtual Camera', 'Both'],
      image_formats: ['jpg', 'png', 'webp'],
      video_formats: ['avi', 'mkv', 'mp4', 'webm'],
      video_codecs: ['libx264', 'libx265', 'libvpx-vp9', 'h264_nvenc', 'hevc_nvenc'],
    });
  });

  app.get('/api/settings', (req, res) => {
    res.json(appSettings);
  });

  app.get('/api/settings/defaults', (req, res) => {
    res.json(defaultAppSettings);
  });

  app.post('/api/settings', (req, res) => {
    appSettings = { ...appSettings, ...req.body };
    res.json(appSettings);
  });

  app.get('/api/progress', (req, res) => {
    progressState.runtime = getHardwareTelemetry();
    res.json(progressState);
  });

  // ── State Endpoints (Sources & Targets) ──────────────────────────────
  app.get('/api/state', (req, res) => {
    res.json({
      source_faces: sourceThumbs,
      source_faces_info: sourceInfo,
      target_faces: targetFacesList,
      target_groups: targetGroupsList,
      target_faces_info: targetFacesInfoList,
      target_names: targetNamesList,
      targets: targetEntries,
      selected_target_index: selectedTargetIndex,
      selected_source_index: selectedSourceIndex,
      faceset_count: 3,
    });
  });

  // ── Profiles Endpoints ──────────────────────────────────────────────
  app.get('/api/profiles', (req, res) => {
    res.json({ profiles: storedProfiles });
  });

  app.post('/api/profiles', (req, res) => {
    if (req.body.profile === 'laptop' || req.body.profile === 'desktop') {
      activeHardwareProfile = req.body.profile;
      if (activeHardwareProfile === 'desktop') {
        appSettings.max_threads = 10;
        appSettings.perf_trt_pool = 2;
        appSettings.perf_detmask_pool = 2;
        appSettings.perf_detector_pool = 2;
      } else {
        appSettings.max_threads = 4;
        appSettings.perf_trt_pool = 0;
        appSettings.perf_detmask_pool = 0;
        appSettings.perf_detector_pool = 0;
      }
      return res.json({ ok: true, active_profile: activeHardwareProfile });
    }
    const list = req.body.profiles;
    if (Array.isArray(list)) {
      storedProfiles = list;
    }
    res.json({ status: 'success', count: storedProfiles.length, profiles: storedProfiles });
  });

  // ── Source Face operations ──────────────────────────────────────────
  app.post('/api/source/select', (req, res) => {
    const idx = Number(req.body.index ?? 0);
    selectedSourceIndex = Math.max(0, Math.min(idx, sourceThumbs.length - 1));
    res.json({ ok: true, selected_source_index: selectedSourceIndex });
  });

  app.post('/api/source/add', upload.array('files'), (req, res) => {
    const files = req.files as Express.Multer.File[] || [];
    for (const f of files) {
      const idx = sourceThumbs.length;
      sourceThumbs.push(createSampleFaceSvg(f.originalname, 'Custom Upload · 512px', '#1e293b', '#334155', idx + 10));
      sourceInfo.push({
        index: idx,
        id: `/mock/facesets/${f.originalname}`,
        name: f.originalname,
        path: f.originalname,
        width: 512,
        height: 512,
        count: 1,
        poses: ['Frontal'],
        angles: { pitch: 0, yaw: 0, roll: 0 },
        quality: 0.96,
        landmarks: 106,
      });
    }
    res.json({
      source_faces: sourceThumbs,
      source_faces_info: sourceInfo,
      selected_source_index: selectedSourceIndex,
    });
  });

  // As api.source_add_folder: the uploaded images (field `files`) become ONE multi-angle source faceset.
  app.post('/api/source/add-folder', upload.array('files'), (req, res) => {
    const files = req.files as Express.Multer.File[] || [];
    if (!files.length) {
      res.json({ source_faces: sourceThumbs, source_faces_info: sourceInfo, error: 'no faces found in the reference images' });
      return;
    }
    const idx = sourceThumbs.length;
    const name = files[0].originalname.replace(/\.[^.]+$/, '');
    sourceThumbs.push(createSampleFaceSvg(name, `${files.length} reference images`, '#1e293b', '#334155', idx + 10));
    sourceInfo.push({
      index: idx, id: `/mock/facesets/${name}-set`, name, path: files[0].originalname, width: 512, height: 512,
      count: files.length, poses: ['Frontal', 'Left', 'Right'].slice(0, Math.min(3, files.length)),
      angles: { pitch: 0, yaw: 0, roll: 0 }, quality: 0.94, landmarks: 106,
    });
    res.json({ source_faces: sourceThumbs, source_faces_info: sourceInfo, selected_source_index: selectedSourceIndex });
  });

  app.post('/api/source/remove', (req, res) => {
    const idx = Number(req.body.index ?? 0);
    if (sourceThumbs.length > 1 && idx >= 0 && idx < sourceThumbs.length) {
      sourceThumbs.splice(idx, 1);
      sourceInfo.splice(idx, 1);
      sourceInfo.forEach((info, i) => { info.index = i; });
      // Removing an entry BEFORE the selection shifts the selection down by
      // one; removing the selected entry keeps the slot (now the next face),
      // clamped to the end; removing one after it changes nothing.
      if (idx < selectedSourceIndex) {
        selectedSourceIndex -= 1;
      } else if (idx === selectedSourceIndex) {
        selectedSourceIndex = Math.min(selectedSourceIndex, sourceThumbs.length - 1);
      }
    }
    res.json({ source_faces: sourceThumbs, source_faces_info: sourceInfo, selected_source_index: selectedSourceIndex });
  });

  app.post('/api/source/clear', (req, res) => {
    sourceThumbs.length = 0;
    sourceInfo.length = 0;
    selectedSourceIndex = 0;
    res.json({ source_faces: [], source_faces_info: [], selected_source_index: 0 });
  });

  app.post('/api/source/move', (req, res) => {
    const idx = Number(req.body.index ?? 0);
    const direction = req.body.direction ?? 'right';
    const targetIdx = direction === 'left' ? idx - 1 : idx + 1;
    if (idx >= 0 && idx < sourceThumbs.length && targetIdx >= 0 && targetIdx < sourceThumbs.length) {
      const [thumb] = sourceThumbs.splice(idx, 1);
      const [info] = sourceInfo.splice(idx, 1);
      sourceThumbs.splice(targetIdx, 0, thumb);
      sourceInfo.splice(targetIdx, 0, info);
      sourceInfo.forEach((inf, i) => { inf.index = i; });
      if (selectedSourceIndex === idx) selectedSourceIndex = targetIdx;
    }
    res.json({ source_faces: sourceThumbs, source_faces_info: sourceInfo, selected_source_index: selectedSourceIndex });
  });

  app.post('/api/source/refresh_thumbs', (req, res) => {
    res.json({ source_faces: sourceThumbs, source_faces_info: sourceInfo, selected_source_index: selectedSourceIndex });
  });

  // ── Target Operations ───────────────────────────────────────────────
  app.post('/api/target/select', (req, res) => {
    const idx = Number(req.body.index ?? 0);
    selectedTargetIndex = Math.max(0, Math.min(idx, targetEntries.length - 1));
    res.json({ targets: targetEntries, selected_target_index: selectedTargetIndex, fps: targetEntries[selectedTargetIndex]?.fps || 30 });
  });

  app.post('/api/target/add', upload.array('files'), (req, res) => {
    const files = req.files as Express.Multer.File[] || [];
    for (const f of files) {
      const isVid = /\.(mp4|avi|mkv|mov|webm)$/i.test(f.originalname);
      targetEntries.push({
        id: targetEntries.length,
        media_id: `mock-media-${String(targetEntries.length + 1).padStart(4, '0')}`,
        name: f.originalname,
        filename: f.originalname,
        preview_available: true,
        startframe: 0,
        endframe: isVid ? 240 : 1,
        start_frame: 0,
        end_frame: isVid ? 240 : 1,
        frames: isVid ? 240 : 1,
        fps: isVid ? 30 : 0,
        is_video: isVid,
      });
      targetThumbs.push(createSampleTargetSvg(f.originalname, 1, isVid ? 240 : 1, isVid, targetEntries.length + 100));
    }
    res.json({ targets: targetEntries, selected_target_index: selectedTargetIndex, fps: targetEntries[selectedTargetIndex]?.fps || 30 });
  });

  app.post('/api/target/add_path', (req, res) => {
    res.json({ targets: targetEntries, selected_target_index: selectedTargetIndex });
  });

  app.post('/api/target/remove', (req, res) => {
    const idx = Number(req.body.index ?? 0);
    if (targetEntries.length > 1 && idx >= 0 && idx < targetEntries.length) {
      targetEntries.splice(idx, 1);
      targetThumbs.splice(idx, 1);
      selectedTargetIndex = Math.max(0, selectedTargetIndex - 1);
    }
    res.json({ targets: targetEntries, selected_target_index: selectedTargetIndex, fps: targetEntries[selectedTargetIndex]?.fps || 30 });
  });

  app.post('/api/target/clear', (req, res) => {
    targetEntries.length = 0;
    targetThumbs.length = 0;
    selectedTargetIndex = 0;
    res.json({ targets: [], selected_target_index: 0, fps: 0 });
  });

  app.post('/api/target/set_frame', (req, res) => {
    const which = req.body?.which;
    if (which === 'start' || which === 'end') {
      // In / Out: the real route stores them on the target entry and answers with the target list.
      const target = targetEntries.find((t) => t.media_id === req.body.target_media_id) || targetEntries[selectedTargetIndex];
      const frame = Math.max(1, Math.round(Number(req.body.frame)));
      if (target && Number.isFinite(frame)) {
        if (which === 'start') { target.start_frame = frame; target.startframe = frame - 1; }
        else { target.end_frame = frame; target.endframe = frame; }
      }
      res.json({ ok: true, frame, targets: targetEntries });
      return;
    }
    currentFrame = Number(req.body.frame ?? currentFrame);
    res.json({ ok: true, frame: currentFrame });
  });

  app.post('/api/target/use_face', (req, res) => {
    const idx = targetFacesList.length;
    targetFacesList.push(createSampleFaceSvg(`Target Face ${idx + 1}`, `Frame ${currentFrame}`, '#1e293b', '#0f172a', idx + 80));
    targetGroupsList.push(0);
    targetFacesInfoList.push({
      index: idx,
      person: targetNamesList[0] || 'Person 1',
      landmarks: 106,
      gender: 'female',
      age: 26,
      bbox: [190, 60, 140, 160],
      pose: 'Front'
    });
    res.json(getTargetFacesPayload({ count: 1 }));
  });

  app.post('/api/target/remove_face', (req, res) => {
    const idx = Number(req.body.index ?? -1);
    if (idx >= 0 && idx < targetFacesList.length) {
      targetFacesList.splice(idx, 1);
      targetGroupsList.splice(idx, 1);
      targetFacesInfoList.splice(idx, 1);
    }
    res.json(getTargetFacesPayload());
  });

  app.post('/api/target/clear_faces', (req, res) => {
    targetFacesList.length = 0;
    targetGroupsList.length = 0;
    targetFacesInfoList.length = 0;
    targetNamesList.length = 0;
    res.json(getTargetFacesPayload({ count: 0 }));
  });

  app.post('/api/target/add_angle', (req, res) => {
    const person = Number(req.body.person ?? 0);
    const idx = targetFacesList.length;
    targetFacesList.push(createSampleFaceSvg(`Angle ${idx + 1}`, 'Profile Angle', '#334155', '#1e293b', idx + 60));
    targetGroupsList.push(person);
    targetFacesInfoList.push({
      index: idx,
      person: targetNamesList[person] || `Person ${person + 1}`,
      landmarks: 106,
      gender: 'female',
      age: 26,
      bbox: [180, 50, 150, 170],
      pose: 'Profile'
    });
    res.json(getTargetFacesPayload());
  });

  app.post('/api/target/auto_angles', (req, res) => {
    const person = Number(req.body.person ?? 0);
    ['Left Profile', 'Right Profile'].forEach((pose) => {
      const idx = targetFacesList.length;
      targetFacesList.push(createSampleFaceSvg(`${pose}`, 'Auto-harvested', '#1e293b', '#0f172a', idx + 70));
      targetGroupsList.push(person);
      targetFacesInfoList.push({
        index: idx,
        person: targetNamesList[person] || `Person ${person + 1}`,
        landmarks: 106,
        gender: 'female',
        age: 26,
        bbox: [185, 55, 145, 165],
        pose
      });
    });
    res.json(getTargetFacesPayload({ scanned: 180, seconds: 1.2, bins: 5, new_angles: 2 }));
  });

  app.post('/api/target/auto_capture', (req, res) => {
    res.json(getTargetFacesPayload({ count: targetFacesList.length }));
  });

  app.post('/api/target/autocluster', (req, res) => {
    res.json(getTargetFacesPayload({ clustered: targetFacesList.length }));
  });

  app.post('/api/target/name', (req, res) => {
    const person = Number(req.body.person ?? 0);
    const name = String(req.body.name ?? '').trim();
    if (person >= 0) {
      while (targetNamesList.length <= person) {
        targetNamesList.push('');
      }
      targetNamesList[person] = name;
    }
    res.json(getTargetFacesPayload());
  });

  app.post('/api/target/group', (req, res) => {
    const groups = req.body.groups;
    if (Array.isArray(groups)) {
      targetGroupsList = groups.slice(0, targetFacesList.length).map((g: any) =>
        typeof g === 'number' ? g : (Array.isArray(g) ? (g[0] ?? 0) : parseInt(g, 10) || 0)
      );
    }
    res.json(getTargetFacesPayload());
  });

  app.post('/api/target/context', (req, res) => {
    res.json(getTargetFacesPayload());
  });

  app.post('/api/target/face_bank', (req, res) => {
    res.json(getTargetFacesPayload({ count: targetFacesList.length, characters: [] }));
  });

  // ── Preview Grid endpoint (binary JPEG stream) ─────────────────────
  app.get('/api/target/preview_grid', (req, res) => {
    const framesParam = req.query.frames ? String(req.query.frames).split(',').map(Number).filter(n => !isNaN(n)) : [1];
    const totalFrames = Math.max(1, Math.min(framesParam.length, 64));

    // Valid minimal 1x1 JPEG:
    const tinyJpg = Buffer.from('/9j/4AAQSkZJRgABAQEASABIAAD/2wBDAP//////////////////////////////////////////////////////////////////////////////////////wgALCAABAAEBAREA/8QAFBABAAAAAAAAAAAAAAAAAAAAAP/aAAgBAQABPxA=', 'base64');

    const chunks: Buffer[] = [];
    for (let i = 0; i < totalFrames; i++) {
      const lenBuf = Buffer.alloc(4);
      lenBuf.writeUInt32BE(tinyJpg.length, 0);
      chunks.push(lenBuf);
      chunks.push(tinyJpg);
    }
    res.setHeader('Content-Type', 'application/octet-stream');
    res.send(Buffer.concat(chunks));
  });

  // ── Timeline lanes: tracks + waveform (same shapes as app/api.py) ───
  // Deterministic and derived from the target's frame count, so a spec can predict every lane.
  // Cuts every ~7 s of video, three people with different coverage, a face-free gap and a smart-skip
  // stretch in the render map; the waveform is a speech-like envelope with a quiet intro.
  const mockCuts = (frames: number, fps: number): number[] => {
    const every = Math.max(8, Math.round(fps * 7));
    const out: number[] = [];
    for (let f = every + 1; f < frames; f += every) out.push(f);
    return out;
  };
  const mockPresence = (frames: number, fps: number) => {
    const cuts = [1, ...mockCuts(frames, fps), frames + 1];
    const people = [
      { person_id: 'tp_0', name: 'Actor 1', intervals: [] as number[][] },
      { person_id: 'tp_1', name: 'Actor 2', intervals: [] as number[][] },
      { person_id: 'tp_2', name: 'Actor 3', intervals: [] as number[][] },
    ];
    for (let i = 0; i + 1 < cuts.length; i++) {
      const a = cuts[i];
      const b = cuts[i + 1] - 1;
      people[0].intervals.push([a, b]);
      if (i % 2 === 1) people[1].intervals.push([a, Math.max(a, Math.floor((a + b) / 2))]);
      if (i % 3 === 2) people[2].intervals.push([Math.min(b, a + 3), b]);
    }
    return people;
  };
  // Identity confidence per SAMPLED detection, with the SAME rules as roop/identity_lock.py
  // (confidence = 1 - distance / threshold; amber when <= 0.25, or the runner-up is within 0.06),
  // so the strip the mock draws is the strip the backend would. Deterministic: every 9th sample of a
  // person is a crossing where the match dips toward the threshold.
  const mockIdentityConfidence = (frames: number, stride: number, threshold: number) =>
    [0, 1].map((r) => {
      const points: number[][] = [];
      const amber: number[] = [];
      for (let f = 0, i = 0; f < frames; f += stride, i++) {
        const dip = (i + r * 4) % 9 === 4;
        const own = dip ? 0.62 : 0.22 + 0.05 * Math.sin(i + r);
        const other = dip ? 0.66 : 0.78;
        const conf = Math.max(0, Math.min(1, 1 - own / threshold));
        const isAmber = conf <= 0.25 || other - own <= 0.06;
        points.push([f + 1, Math.round(conf * 1e4) / 1e4, isAmber ? 1 : 0]);
        if (isAmber) amber.push(f + 1);
      }
      return { person_id: `tp_${r}`, name: `Actor ${r + 1}`, points, amber, threshold };
    });
  app.get('/api/target/timeline_tracks', (req, res) => {
    const idx = Number(req.query.index ?? selectedTargetIndex);
    const target = targetEntries[idx];
    if (!target) { res.status(404).json({ message: 'no target' }); return; }
    const frames = target.frames || 1;
    const fps = target.fps || 30;
    const isVideo = frames > 1;
    const asked = Number(req.query.threshold);
    const threshold = asked > 0 ? asked : Number(appSettings.max_face_distance) || 0.75;
    res.json({
      target_media_id: target.media_id,
      scene_cuts: isVideo ? mockCuts(frames, fps) : [],
      presence: isVideo ? mockPresence(frames, fps) : [],
      presence_source: isVideo ? 'face_bank_sampled' : 'none',
      identity_confidence: isVideo ? mockIdentityConfidence(frames, 30, threshold) : [],
      identity_confidence_source: isVideo ? 'face_bank_sampled' : 'none',
      identity_threshold: threshold,
      sample_stride: isVideo ? 30 : 0,
      render: {
        video_matches: isVideo,
        range: isVideo ? [1, frames] : null,
        stage1_ran: isVideo,
        face_free: isVideo ? [[Math.floor(frames * 0.4), Math.floor(frames * 0.5)]] : [],
        reuse: isVideo ? [[Math.floor(frames * 0.6), Math.floor(frames * 0.7)]] : [],
      },
    });
  });
  app.get('/api/target/waveform', (req, res) => {
    const idx = Number(req.query.index ?? selectedTargetIndex);
    const target = targetEntries[idx];
    if (!target || !(target.frames > 1) || (target as { has_audio?: boolean }).has_audio === false) { res.json({ ready: true, state: 'none', duration: 0, peaks: '' }); return; }
    const duration = target.frames / (target.fps || 30);
    const t0 = Math.max(0, Number(req.query.t0 ?? 0));
    const t1 = Number(req.query.t1 ?? -1) < 0 ? duration : Math.min(duration, Number(req.query.t1));
    const bins = Math.max(1, Math.min(8192, Number(req.query.bins ?? 2048)));
    const peaks = Buffer.alloc(bins);
    for (let i = 0; i < bins; i++) {
      const t = t0 + ((i + 0.5) / bins) * (t1 - t0);
      const speech = 0.5 + 0.5 * Math.sin(t * 7.3) * Math.sin(t * 1.7);
      peaks[i] = t < 1 ? 6 : Math.round(Math.min(255, 40 + 190 * speech * speech));
    }
    res.json({ ready: true, state: 'ready', duration, t0, t1, bins, peaks: peaks.toString('base64') });
  });
  // Stage 17: the waveform of an UPLOADED dub track (the real route answers only files in its upload directory; the mock's
  // /api/lipsync/audio/add returns `temp/<name>`, so that is the prefix it accepts). 14.5 s, like the upload answer says.
  app.get('/api/audio/waveform', (req, res) => {
    const p = String(req.query.path ?? '');
    if (!p.startsWith('temp/')) { res.status(404).json({ message: 'no such uploaded audio track' }); return; }
    const duration = 14.5;
    const t0 = Math.max(0, Number(req.query.t0 ?? 0));
    const t1 = Number(req.query.t1 ?? -1) < 0 ? duration : Math.min(duration, Number(req.query.t1));
    const bins = Math.max(1, Math.min(8192, Number(req.query.bins ?? 2048)));
    const peaks = Buffer.alloc(bins);
    for (let i = 0; i < bins; i++) {
      const t = t0 + ((i + 0.5) / bins) * (t1 - t0);
      peaks[i] = t < 0.6 ? 4 : Math.round(Math.min(255, 30 + 200 * Math.abs(Math.sin(t * 5.1) * Math.sin(t * 0.9))));
    }
    res.json({ ready: true, state: 'ready', duration, t0, t1, bins, peaks: peaks.toString('base64') });
  });
  // Test hook, mock only: make a target silent (or give it audio back) so a spec can drive the silent-video fallback.
  app.post('/__mock/target_audio', (req, res) => {
    const idx = Number(req.body?.index ?? 0);
    const target = targetEntries[idx] as { has_audio?: boolean } | undefined;
    if (!target) { res.status(404).json({ message: 'no target' }); return; }
    target.has_audio = req.body?.has_audio !== false;
    res.json({ ok: true, index: idx, has_audio: target.has_audio });
  });
  // Test hook, mock only: resize a target so a spec can drive a 50,000-frame clip through the real UI.
  app.post('/api/mock/target_frames', (req, res) => {
    const idx = Number(req.body?.index ?? 0);
    const frames = Math.max(1, Math.round(Number(req.body?.frames ?? 180)));
    const target = targetEntries[idx];
    if (!target) { res.status(404).json({ message: 'no target' }); return; }
    target.frames = frames;
    target.endframe = frames;
    target.end_frame = frames;
    target.start_frame = 0;      // a resized clip starts with In/Out back at the whole clip
    target.startframe = 0;
    res.json({ ok: true, frames });
  });

  // ── Preview Generation ──────────────────────────────────────────────
  app.get('/api/target/preview', (req, res) => {
    const idx = Number(req.query.index ?? selectedTargetIndex);
    const frame = Number(req.query.frame ?? currentFrame);
    const target = targetEntries[idx] || targetEntries[0];
    const thumb = createSampleTargetSvg(target?.name || 'media', frame, target?.frames || 100, target?.is_video || false, idx + 200 + frame);
    res.setHeader('Content-Type', 'image/svg+xml');
    res.send(Buffer.from(thumb.split(',')[1], 'base64'));
  });

  const mockDiagnostics = (settings: Record<string, any>) => {
    const acquire = Number(settings.max_face_distance ?? 0.75);
    const hold = Number(settings.track_hold_distance ?? 0.95);
    const overlay = '<svg xmlns="http://www.w3.org/2000/svg" width="640" height="360">'
      + '<ellipse cx="260" cy="140" rx="62" ry="78" fill="rgb(0,200,0)" fill-opacity="0.45"/>'
      + '<rect x="200" y="62" width="120" height="22" fill="rgb(0,60,230)" fill-opacity="0.85"/>'
      + '<rect x="225" y="190" width="70" height="26" fill="rgb(230,0,0)" fill-opacity="0.85"/></svg>';
    return {
      mask_overlay: `data:image/svg+xml;base64,${Buffer.from(overlay).toString('base64')}`,
      faces: [{
        face: 0, bbox: [190, 60, 330, 220], person_id: 'Person 1 (Target Match)', track_id: 3,
        source_index: 0, distance: 0.41, similarity: 0.59, source_similarity: 0.08, gated: true, lock: 0.41 <= acquire ? 'ACQUIRED' : (hold > acquire && 0.41 <= hold ? 'HELD' : 'OUT'),
        pose: [8.2, -1.4, 0.4],
        kps_raw: [[240, 130], [280, 130], [260, 150], [246, 170], [274, 170]],
        kps_used: [[241, 131], [279, 131], [260, 151], [247, 169], [273, 169]],
        layers: true, rotated: false,
      }],
      thresholds: { acquire, hold },
      colors: { swap: 'green', xseg_carve: 'red', parser_preserve: 'blue', brush: 'magenta' },
    };
  };

  app.post('/api/preview', (req, res) => {
    const mouth = normalizeMouthCustody(req.body ?? {}, { targetHasAudio: targetHasAudio(Number(req.body?.index ?? selectedTargetIndex)) });
    if ('error' in mouth) { res.status(422).json({ message: mouth.error }); return; }
    const idx = Number(req.body.index ?? selectedTargetIndex);
    const frame = Number(req.body.frame ?? currentFrame);
    const soloStage = req.body?.solo_stage || null;
    const target = targetEntries[idx] || targetEntries[0];
    let label = `SWAPPED: ${sourceInfo[selectedSourceIndex]?.path || 'source'} -> ${target?.name || 'target'}`;
    if (soloStage === 'detect' || soloStage === 'detect_align' || soloStage === '1') {
      label = `[STAGE 1 SOLO: DETECT & ALIGN] 512 Crop + 106 Landmarks`;
    } else if (soloStage === 'swap' || soloStage === 'hyperswap' || soloStage === '2') {
      label = `[STAGE 2 SOLO: HYPERSWAP] Raw Unrestored Swap Output`;
    } else if (soloStage === 'gaze_mouth' || soloStage === '3') {
      label = `[STAGE 3 SOLO: GAZE & MOUTH] Gaze Tracking & Viseme Blend`;
    } else if (soloStage === 'mask' || soloStage === 'xseg_roto' || soloStage === '4') {
      label = `[STAGE 4 SOLO: XSEG3 + ROTO] Combined Alpha Matte Buffer`;
    } else if (soloStage === 'restore' || soloStage === 'restore_ultra' || soloStage === '5') {
      label = `[STAGE 5 SOLO: RESTORE ULTRA] Neural Restoration & High-Freq Detail`;
    } else if (soloStage === 'relight_lut' || soloStage === '6') {
      label = `[STAGE 6 SOLO: RELIGHT & LUT] Photometric Relighting & 3D LUT`;
    }

    const image = createSampleTargetSvg(
      label,
      frame,
      target?.frames || 100,
      target?.is_video || false,
      idx + 500 + frame
    );

    res.json({
      image,
      faces: [[190, 60, 140, 160]],
      person_ids: ['Person 1 (Target Match)'],
      kps: [[[240, 130], [280, 130], [260, 150], [246, 170], [274, 170]]],
      // (nose, chin) per face: what roop/roto_polygons.face_anchors reports for the Pen tool's 2-point pin
      anchors: [[[260, 150], [260, 215]]],
      pose: [{ pitch: -1.4, yaw: 8.2, roll: 0.4 }],
      enhancer: appSettings.selected_enhancer,
      swap_model: appSettings.swap_model,
      solo_stage: soloStage,
      // Stage 6 Diagnostic View: only when asked (app/api.py does the same), in the engine's shape
      // (roop/preview_diagnostics.collect). The overlay is a drawn stand-in, not a real matte.
      ...(req.body?.diagnostics ? { preview_diagnostics: mockDiagnostics(appSettings) } : {}),
    });
  });

  // Stage 24: 3x3 Parameter Sweep Contact Sheet Generator
  app.post('/api/preview/sweep', (req, res) => {
    const {
      x_param = 'restore_ultra_detail_weight',
      x_values = [0.25, 0.65, 1.0],
      y_param = 'mask_erode_dilate_radius',
      y_values = [-5, 0, 5],
      index = selectedTargetIndex,
      frame: reqFrame = currentFrame,
    } = req.body || {};

    const target = targetEntries[Number(index)] || targetEntries[0];
    const xVals = Array.isArray(x_values) && x_values.length === 3 ? x_values : [0.25, 0.65, 1.0];
    const yVals = Array.isArray(y_values) && y_values.length === 3 ? y_values : [-5, 0, 5];

    const tiles = [];
    for (let yi = 0; yi < 3; yi++) {
      for (let xi = 0; xi < 3; xi++) {
        const xv = xVals[xi];
        const yv = yVals[yi];
        const tileSvg = createSampleTargetSvg(
          `SWEEP [${xi},${yi}] ${x_param}=${xv} | ${y_param}=${yv}`,
          Number(reqFrame),
          target?.frames || 100,
          target?.is_video || false,
          1000 + yi * 10 + xi
        );
        tiles.push({
          tile_id: `${yi}_${xi}`,
          x_index: xi,
          y_index: yi,
          x_value: xv,
          y_value: yv,
          image: tileSvg,
          recipe: { [x_param]: xv, [y_param]: yv },
        });
      }
    }

    res.json({
      x_param,
      x_values: xVals,
      y_param,
      y_values: yVals,
      tiles,
      face_coordinates: {
        bbox: [190, 60, 140, 160],
        crop_rect: [140, 30, 240, 220],
        eyes: {
          left: [240, 130],
          right: [280, 130],
        },
        mouth: {
          center: [260, 170],
        },
        jawline: {
          center: [260, 215],
        },
      },
      count: tiles.length,
    });
  });

  app.post('/api/preview_upscale', (req, res) => {
    const target = targetEntries[selectedTargetIndex] || targetEntries[0];
    const image = createSampleTargetSvg(
      `UPSCALED (${appSettings.selected_enhancer}): ${target?.name}`,
      currentFrame,
      target?.frames || 100,
      target?.is_video || false,
      999
    );
    res.json({ image });
  });

  // ── Swap Execution Endpoints ─────────────────────────────────────────
  app.post('/api/swap', (req, res) => {
    if (progressState.processing) {
      return res.status(409).json({ message: 'Already processing' });
    }
    const mouth = normalizeMouthCustody(req.body ?? {}, { targetHasAudio: targetHasAudio(selectedTargetIndex) });
    if ('error' in mouth) return res.status(422).json({ message: mouth.error });
    mouthJob = mouth.job;
    simulateSwapProcess();
    res.json({ status: 'started', message: 'Swap process initiated successfully' });
  });

  app.post('/api/stop', (req, res) => {
    if (!progressState.processing) return res.json({ status: 'idle' });
    progressState.processing = false;
    progressState.stop_requested = true;
    progressState.desc = 'Swap stopped by user';
    if (swapInterval) clearInterval(swapInterval);
    res.json({ ok: true, message: 'Process stopped', status: 'stopping', stop_requested: true });
  });

  app.post('/api/pause', (req, res) => {
    if (!progressState.processing) return res.json({ status: 'idle' });
    progressState.paused = true;
    progressState.pause_requested = true;
    progressState.desc = 'Swap paused';
    res.json({ ok: true, paused: true, status: 'paused', pause: { requested: true, acknowledged: true } });
  });

  app.post('/api/resume', (req, res) => {
    progressState.paused = false;
    progressState.pause_requested = false;
    progressState.desc = 'Swap resumed';
    res.json({ ok: true, paused: false, status: 'resumed', pause: { requested: false, acknowledged: false } });
  });

  app.post('/api/reveal', (req, res) => {
    res.json({ ok: true, path: req.body.path || '/output' });
  });

  // ── Gallery & History ───────────────────────────────────────────────
  // Real shape: {output_path, files: [{name, kind, url, path, absolute_path, mtime, size}]}. `outputs` is the
  // mock's older key, kept for anything that still reads it. output_path does not start with '/', so the UI's
  // fileUrl() turns it into /api/file?path=... which this mock answers with a placeholder image.
  app.get('/api/output', (req, res) => {
    const files = outputFiles.map((o) => ({
      name: o.name,
      kind: /\.(mp4|mov|mkv|webm)$/i.test(o.name) ? 'video' : 'image',
      url: `/outputs/${o.name}`, path: `/outputs/${o.name}`, absolute_path: `C:/mock/output/${o.name}`,
      mtime: Date.parse(o.date) / 1000, size: 18_400_000,
    }));
    res.json({ output_path: 'C:/mock/output', files, outputs: outputFiles });
  });

  app.post('/api/output/delete', (req, res) => {
    const name = req.body.filename;
    const idx = outputFiles.findIndex((o) => o.name === name);
    if (idx >= 0) outputFiles.splice(idx, 1);
    res.json({ ok: true, outputs: outputFiles });
  });

  // Real shape: {entries: [{id, time (s), outputs: [names], settings, duration_s, frames, fps}]}. The settings are
  // fixed CHECKPOINT values (0.37, 13, ...) that no default equals, so a diff against the live settings always has
  // the same rows to show. `history` is the mock's older key.
  const checkpointSettings = () => ({
    ...appSettings, swap_model: 'inswapper', codeformer_fidelity: 0.37, face_mask_blend: 13, mask_erode_dilate_radius: -3,
    restore_ultra_detail_weight: 0.55, selected_enhancer: 'None', only_in_checkpoint: 7,
  });
  app.get('/api/history', (req, res) => {
    const entries = [
      { id: 1700000000001, time: Date.now() / 1000 - 3600, outputs: ['interview_swapped_final.mp4'], settings: checkpointSettings(), duration_s: 24.2, frames: 180, fps: 7.4 },
      { id: 1700000000002, time: Date.now() / 1000 - 7200, outputs: ['portrait_swapped_ultramax.png'], settings: { ...checkpointSettings(), codeformer_fidelity: 0.9 }, duration_s: 3.1, frames: 1, fps: 0.3 },
    ];
    res.json({ entries, history: historyRuns });
  });

  app.post('/api/history/delete', (req, res) => {
    const id = req.body.id;
    const idx = historyRuns.findIndex((h) => h.id === id);
    if (idx >= 0) historyRuns.splice(idx, 1);
    res.json({ ok: true, history: historyRuns });
  });

  // ── System & Hardware (RTX 4070 Desktop / RTX 3060 Laptop Profiles) ──
  app.get('/api/system/hardware', (req, res) => {
    const isDesktop = activeHardwareProfile === 'desktop';
    res.json({
      gpu: isDesktop ? 'NVIDIA GeForce RTX 4070' : 'NVIDIA GeForce RTX 3060 Laptop GPU',
      gpu_count: 1,
      vram_total_gb: isDesktop ? 12.0 : 6.0,
      vram_free_gb: isDesktop ? 9.07 : 3.82,
      cuda_version: '12.4',
      tensorrt_version: '10.2.0',
      cudnn_version: '9.1.0',
      cpu_cores: isDesktop ? 24 : 8,
      cpu_threads: isDesktop ? 32 : 16,
      ram_total_gb: isDesktop ? 32.0 : 16.0,
      ram_free_gb: isDesktop ? 22.4 : 10.1,
      active_profile: activeHardwareProfile,
      device_profile: {
        digest: 'mock-device-profile',
        checks: {
          CUDAExecutionProvider: { ok: true, ops_on_provider: 10, ops_total: 10, max_error: 1.2e-7, reason: '', remembered: true },
        },
      },
      profiles: {
        desktop: {
          name: 'Main Device (Desktop Workstation)',
          gpu: 'RTX 4070 Desktop (12GB VRAM, 200W TDP)',
          workers: 10,
          trt_pool: 2,
          hard_cap_mb: 4096,
        },
        laptop: {
          name: 'Secondary Device (Laptop Workstation)',
          gpu: 'RTX 3060 Laptop GPU (6GB VRAM, Mobile TDP)',
          workers: 4,
          trt_pool: 0,
          hard_cap_mb: 1536,
        },
      },
    });
  });

  // The real route (routes_diagnostics.py) answers the ROOP_PROFILE stage accumulators: {enabled, stages[]}.
  // The mock reports them off, as a default engine does; active_profile/telemetry stay for the hardware panel.
  app.get('/api/system/profile', (req, res) => {
    res.json({ enabled: false, stages: [], active_profile: activeHardwareProfile, telemetry: getHardwareTelemetry() });
  });

  app.post('/api/system/profile', (req, res) => {
    if (req.body.profile === 'laptop' || req.body.profile === 'desktop') {
      activeHardwareProfile = req.body.profile;
      if (activeHardwareProfile === 'desktop') {
        appSettings.max_threads = 10;
        appSettings.perf_trt_pool = 2;
        appSettings.perf_detmask_pool = 2;
        appSettings.perf_detector_pool = 2;
      } else {
        appSettings.max_threads = 4;
        appSettings.perf_trt_pool = 0;
        appSettings.perf_detmask_pool = 0;
        appSettings.perf_detector_pool = 0;
      }
    }
    res.json({ ok: true, active_profile: activeHardwareProfile });
  });

  // The REAL shape (app/routes_diagnostics.py get_telemetry): a flat object, not the runtime `sections` block this
  // route used to return. `gpu_util` / `gpu_temp` / `gpu_power` only exist when nvidia-smi answers. The numbers
  // drift on a slow sine so a sparkline has something to draw.
  app.get('/api/system/telemetry', (req, res) => {
    const isDesktop = activeHardwareProfile === 'desktop';
    const t = Date.now() / 1000;
    const wave = (period: number, lo: number, hi: number) => lo + (hi - lo) * (0.5 + 0.5 * Math.sin(t / period));
    const vramTotal = isDesktop ? 12 : 6;
    const ramTotal = isDesktop ? 31.7 : 15.8;
    res.json({
      gpu: isDesktop ? 'NVIDIA GeForce RTX 4070' : 'NVIDIA GeForce RTX 3060 Laptop GPU',
      vram_total: vramTotal,
      vram_used: Number((vramTotal * wave(23, 0.42, 0.61)).toFixed(2)),
      gpu_util: Number(wave(7, 8, 46).toFixed(1)),
      gpu_temp: Number(wave(41, 49, 58).toFixed(1)),
      gpu_power: Number(wave(13, 38, 96).toFixed(1)),
      cpu_percent: Number(wave(5, 6, 31).toFixed(1)),
      ram_total: ramTotal,
      ram_used: Number((ramTotal * wave(61, 0.44, 0.52)).toFixed(2)),
      ram_available: Number((ramTotal * 0.5).toFixed(2)),
      process_rss: 2.31,
      threads: isDesktop ? 42 : 27,
      // What the backend's /api/system/telemetry reports about acceleration; the Face Swap dock badge reads these.
      provider: 'tensorrt',
      trt_precision: 'mixed',
      turbo_active: true,
      nvdec_active: true,
      nvenc_active: true,
      batch_swap_active: true,
    });
  });

  // Head-pose HUD (roop/trajectory_cache.py): one head that turns deterministically with the frame number, and a
  // second that is gap-filled on every 5th frame, so the HUD shows both a detection and a flagged face.
  app.get('/api/trajectory/tracking', (_req, res) => res.json({
    available: true,
    settings: { tracking_engine: 'samurai_sentry_tapnext', tracking_speed_mode: 'adaptive_fast', flow_backend: 'neuflow_v2', temporal_smoother_mode: 'bidirectional_rts', occlusion_gated_identity: true, bystander_foreground_cutout: true, sam2_tracker_model: 'sam2.1_hiera_tiny', contact_zorder_solver: true, occlusion_safe_color_lock: true, velocity_matched_motion_blur: true, continuous_enhancer_attenuation: true, source_angle_hysteresis_deg: 6, geometry_mode: '2d_classic', geometry_smoothing: 0.65, geometry_occlusion: 0.5, geometry_jaw_feather: 14 },
    job: { lock: 'on', people: 'tiny', people_frames: 120, points: 'adaptive_fast', hard_spans: 3, hard_faces: 40, placed_by_points: 36, swapped_faces: 300, smoothed: 300, fading: 8, frozen: 25, cutouts: 60 },
  }));
  app.get('/api/trajectory/pose', (req, res) => {
    const frame = Math.max(0, Number(req.query.frame) || 0);
    res.json({
      available: true,
      frame,
      requested: frame,
      frame_start: 0,
      first_frame: 0,
      last_frame: 359,
      pose_convention: "solve_pose_5pt: +yaw nose toward the viewer's right, +pitch tilted down, +roll clockwise (degrees)",
      faces: [
        { track: 0, yaw: Math.round(40 * Math.sin(frame / 12) * 100) / 100, pitch: -8.5, roll: 2.25, flags: 0, bbox: [10, 10, 110, 130], scale: 1.02 },
        { track: 1, yaw: -22.5, pitch: 12, roll: -4, flags: frame % 5 === 0 ? 1 : 0, bbox: [200, 20, 300, 140], scale: 0.98 },
      ],
    });
  });

  // ── Faceset & Face Manager ──────────────────────────────────────────
  app.get('/api/faceset/library', (req, res) => {
    res.json({
      libraries: [
        { name: 'Cinematic Actors', count: 18, modified: '2026-03-15' },
        { name: 'Studio Cast 2026', count: 24, modified: '2026-04-01' },
      ],
    });
  });

  app.post('/api/faceset/library/save', (req, res) => res.json({ ok: true }));
  app.post('/api/faceset/library/load', (req, res) => res.json({ ok: true }));
  app.post('/api/faceset/library/delete', (req, res) => res.json({ ok: true }));
  app.post('/api/faceset/library/rename', (req, res) => res.json({ ok: true }));
  app.post('/api/faceset/library/rebuild_thumbs', (req, res) => res.json({ ok: true }));
  app.post('/api/faceset/library/open', (req, res) => res.json({ ok: true }));

  // Face Manager workspace, in the REAL response shape (app/routes: add / cut / build return
  // {faces, scores, meta} and `add` of a video adds {video, frames}); it used to answer a bare {ok: true}, which
  // is why nothing client-side could be tested against it.
  const facemgr = { faces: [] as string[], scores: [] as number[], meta: [] as any[], video: null as string | null };
  const facemgrPayload = (extra: Record<string, unknown> = {}) => ({
    faces: facemgr.faces, scores: facemgr.scores, meta: facemgr.meta, ...extra,
  });
  // Seven faces that between them exercise every rule: all five pose buckets, one blurry face that is the ONLY
  // right profile (kept for coverage), one blurry frontal (dropped), and one near-duplicate of face 1.
  const FACE_SEED = [
    { yaw: 0, pitch: 0, sharpness: 0.85, score: 0.82 },
    { yaw: -58, pitch: 3, sharpness: 0.7, score: 0.7 },
    { yaw: 62, pitch: -4, sharpness: 0.04, score: 0.3 },
    { yaw: 4, pitch: 27, sharpness: 0.9, score: 0.88 },
    { yaw: -6, pitch: -26, sharpness: 0.6, score: 0.66 },
    { yaw: 1, pitch: 1, sharpness: 0.05, score: 0.2 },
    { yaw: 2, pitch: 0, sharpness: 0.86, score: 0.8, dup_of: 0 },
  ];
  const facemgrAddFace = () => {
    const seed = FACE_SEED[facemgr.faces.length % FACE_SEED.length];
    facemgr.faces.push(createSampleFaceSvg('Face ' + (facemgr.faces.length + 1), 'faceset', '#2a3042', '#1b1d26', facemgr.faces.length + 1));
    facemgr.scores.push(seed.score);
    facemgr.meta.push({ yaw: seed.yaw, pitch: seed.pitch, sharpness: seed.sharpness, sharp_var: seed.sharpness * 300, dup_of: seed.dup_of ?? null });
  };

  app.post('/api/facemgr/add', upload.array('files'), (req, res) => {
    const files = (req.files as any[]) || [];
    const video = files.find((f) => /^video\//.test(f.mimetype || '') || /\.(mp4|mov|mkv|webm|avi)$/i.test(f.originalname || ''));
    if (video) {
      facemgr.video = video.originalname;
      return res.json(facemgrPayload({ video: video.originalname, frames: 240 }));
    }
    files.forEach(() => facemgrAddFace());
    return res.json(facemgrPayload());
  });
  app.get('/api/facemgr/frame', (req, res) => {
    const n = Number(req.query.frame) || 1;
    res.setHeader('Content-Type', 'image/svg+xml');
    res.send(`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 360" width="640" height="360"><rect width="640" height="360" fill="#1b1d26"/><text x="320" y="190" fill="#8b90a3" font-size="28" text-anchor="middle">frame ${n}</text></svg>`);
  });
  app.post('/api/facemgr/cut', (req, res) => { facemgrAddFace(); res.json(facemgrPayload()); });
  app.post('/api/facemgr/build', (req, res) => res.json({ ok: true, name: 'faceset.fsz', path: 'output/faceset.fsz' }));
  app.post('/api/facemgr/clear', (req, res) => {
    facemgr.faces = []; facemgr.scores = []; facemgr.meta = []; facemgr.video = null;
    res.json(facemgrPayload());
  });
  app.post('/api/facemgr/prune', (req, res) => res.json(facemgrPayload({ removed: 0 })));

  // Pose radar / Auto-Prune / Morph Lab, mirroring app/roop/identity_lab.py and app/routes_identity_lab.py.
  const BUCKETS = ['frontal', 'left_profile', 'right_profile', 'high_angle', 'low_angle'];
  const BUCKET_LABELS: Record<string, string> = { frontal: 'Frontal', left_profile: 'Left profile', right_profile: 'Right profile', high_angle: 'High angle', low_angle: 'Low angle' };
  const poseBucket = (yaw: number, pitch: number) => (Math.abs(yaw) >= 40 ? (yaw < 0 ? 'left_profile' : 'right_profile')
    : Math.abs(pitch) >= 20 ? (pitch > 0 ? 'high_angle' : 'low_angle') : 'frontal');
  const faceRows = () => facemgr.meta.map((m, i) => ({
    index: i, yaw: m.yaw ?? 0, pitch: m.pitch ?? 0, bucket: poseBucket(m.yaw ?? 0, m.pitch ?? 0),
    sharpness: m.sharpness ?? 0.8, sharp_var: m.sharp_var ?? 240, score: facemgr.scores[i] ?? 0,
  }));
  const prunePlan = () => {
    const rows = faceRows();
    const sorted = rows.map((r) => r.sharpness).sort((a, b) => a - b);
    const median = sorted.length ? sorted[Math.floor(sorted.length / 2)] : 0;
    const blurBelow = Math.min(0.35, Math.max(0.10, 0.45 * median));
    const perBucket: Record<string, number> = {};
    rows.forEach((r) => { perBucket[r.bucket] = (perBucket[r.bucket] || 0) + 1; });
    const remove: any[] = [];
    const kept: any[] = [];
    rows.forEach((r) => {
      if (r.sharpness < blurBelow) {
        if (perBucket[r.bucket] === 1) kept.push({ index: r.index, reason: 'kept_for_coverage', bucket: r.bucket, sharpness: r.sharpness });
        else remove.push({ index: r.index, reason: 'blurry', bucket: r.bucket, sharpness: r.sharpness, below: blurBelow });
      } else if (facemgr.meta[r.index]?.dup_of != null) {
        remove.push({ index: r.index, reason: 'duplicate', bucket: r.bucket, duplicate_of: facemgr.meta[r.index].dup_of, cosine: 0.99 });
      }
    });
    const gone = new Set(remove.map((d) => d.index));
    return { remove, kept_for_coverage: kept, keep: rows.filter((r) => !gone.has(r.index)).map((r) => r.index),
      thresholds: { blur_below: blurBelow, median_sharpness: median, duplicate_cosine: 0.96 } };
  };
  app.get('/api/facemgr/radar', (req, res) => {
    const rows = faceRows();
    const buckets: Record<string, any> = {};
    BUCKETS.forEach((b) => { buckets[b] = { label: BUCKET_LABELS[b], count: 0, indices: [], mean_sharpness: 0, best_score: 0 }; });
    rows.forEach((r) => { const b = buckets[r.bucket]; b.count += 1; b.indices.push(r.index); b.mean_sharpness += r.sharpness; b.best_score = Math.max(b.best_score, r.score); });
    BUCKETS.forEach((b) => { if (buckets[b].count) buckets[b].mean_sharpness = Number((buckets[b].mean_sharpness / buckets[b].count).toFixed(3)); });
    const covered = BUCKETS.filter((b) => buckets[b].count);
    res.json({ buckets, total: rows.length, covered, missing: BUCKETS.filter((b) => !covered.includes(b)),
      coverage: rows.length ? covered.length / BUCKETS.length : 0, faces: rows, prune_preview: rows.length ? prunePlan() : null, bucket_order: BUCKETS });
  });
  app.post('/api/facemgr/auto_prune', (req, res) => {
    if (!facemgr.faces.length) { res.status(400).json({ message: 'no faces to prune' }); return; }
    const plan = prunePlan();
    const dry = !!req.body?.dry_run;
    if (!dry) {
      const keep = new Set(plan.keep);
      facemgr.faces = facemgr.faces.filter((_, i) => keep.has(i));
      facemgr.scores = facemgr.scores.filter((_, i) => keep.has(i));
      facemgr.meta = facemgr.meta.filter((_, i) => keep.has(i));
    }
    res.json(facemgrPayload({ removed: dry ? 0 : plan.remove.length, plan, dry_run: dry }));
  });

  const morphSaved: string[] = [];
  const morphCandidates = () => [
    { id: 'src:0', kind: 'source', label: 'Source face 1', thumb: createSampleFaceSvg('A', 'src', '#334155', '#1e293b', 31), available: true, reason: null },
    { id: 'src:1', kind: 'source', label: 'Source face 2', thumb: createSampleFaceSvg('B', 'src', '#3f3a5a', '#1e1b2e', 32), available: true, reason: null },
    { id: 'lib:Alice.fsz', kind: 'library', label: 'Alice', thumb: createSampleFaceSvg('C', 'lib', '#44403c', '#1c1917', 33), faces: 6, available: true, reason: null },
    { id: 'lib:Bob.fsz', kind: 'library', label: 'Bob', thumb: createSampleFaceSvg('D', 'lib', '#14532d', '#052e16', 34), faces: 3, available: true, reason: null },
    { id: 'lib:Legacy.fsz', kind: 'library', label: 'Legacy', thumb: '', faces: 2, available: false, reason: 'legacy .fsz: load it into the Face Manager first' },
    ...morphSaved.map((n) => ({ id: `lib:${n}.fsz`, kind: 'library', label: n, thumb: createSampleFaceSvg('M', 'mix', '#7c2d12', '#431407', 35), faces: 1, available: true, reason: null })),
  ];
  const morphBlend = (body: any) => {
    const comps = Array.isArray(body?.components) ? body.components : [];
    if (comps.length < 2 || comps.length > identityMock.MAX_SOURCES) return { status: 400, body: { message: `pick 2 to ${identityMock.MAX_SOURCES} identities` } };
    const ids = comps.map((c: any) => String(c.id));
    if (new Set(ids).size !== ids.length) return { status: 400, body: { message: 'each identity can be used once' } };
    const cands = morphCandidates();
    const known = ids.map((id: string) => cands.find((c) => c.id === id));
    if (known.some((c: any) => !c || !c.available)) return { status: 400, body: { message: 'saved identity not found or unavailable' } };
    const mode = String(body?.mode || 'slerp').trim().toLowerCase();
    if (!(identityMock.BLEND_MODES as readonly string[]).includes(mode)) return { status: 400, body: { message: `mode must be one of ${identityMock.BLEND_MODES.join(', ')}` } };
    const raw = comps.map((c: any) => Math.max(0, Number(c.weight) || 0));
    if (raw.reduce((a: number, b: number) => a + b, 0) <= 0) return { status: 400, body: { message: 'at least one weight must be above zero' } };
    let deid: { references: number[]; max_cosine: number; min_primary_cosine: number } | null = null;
    const d = body?.deidentify;
    if (d && typeof d === 'object' && d.enabled && Array.isArray(d.references) && d.references.length) {
      const refs = d.references.map((r: any) => String(r));
      if (refs.length > identityMock.MAX_SOURCES || new Set(refs).size !== refs.length) return { status: 400, body: { message: `name 1 to ${identityMock.MAX_SOURCES} different de-identification references` } };
      const maxCosine = Number(d.max_cosine ?? identityMock.DEFAULT_PRIVACY_COSINE);
      if (!Number.isFinite(maxCosine)) return { status: 400, body: { message: 'de-identification thresholds must be numbers' } };
      if (refs.some((r: string) => !cands.find((c) => c.id === r && c.available))) return { status: 400, body: { message: 'saved identity not found or unavailable' } };
      deid = { references: refs.map((r: string) => ids.indexOf(r)), max_cosine: maxCosine, min_primary_cosine: Number(d.min_primary_cosine ?? 0) || 0 };
    }
    return { status: 200, body: {
      ...identityMock.morphSummary(raw, mode, deid),
      components: ids.map((id: string, i: number) => ({ id, label: (known[i] as any).label })),
    } };
  };
  app.get('/api/facemgr/morph/candidates', (req, res) => res.json({ candidates: morphCandidates() }));
  app.post('/api/facemgr/morph/blend', (req, res) => { const r = morphBlend(req.body); res.status(r.status).json(r.body); });
  app.post('/api/facemgr/morph/save', (req, res) => {
    const r = morphBlend(req.body);
    if (r.status !== 200) { res.status(r.status).json(r.body); return; }
    let name = String(req.body?.name || 'Blended identity').trim() || 'Blended identity';
    let n = 1;
    const base = name;
    while (morphSaved.includes(name)) { name = `${base} (${n})`; n += 1; }
    morphSaved.push(name);
    res.json({ entries: [], dir: 'C:/mock/facesets', saved: name, weights: (r.body as any).weights, mode: (r.body as any).mode,
      deidentify: (r.body as any).deidentify, cosine_to_each: (r.body as any).cosine_to_each });
  });
  app.post('/api/facemgr/morph/preview', (req, res) => {
    const r = morphBlend(req.body);
    if (r.status !== 200) { res.status(r.status).json(r.body); return; }
    res.json({ source_faces: [], source_faces_info: [], faceset_count: 1, index: 0, weights: (r.body as any).weights,
      mode: (r.body as any).mode, deidentify: (r.body as any).deidentify });
  });
  app.post('/api/facemgr/remove', (req, res) => {
    const i = Number(req.body?.index);
    if (i >= 0 && i < facemgr.faces.length) { facemgr.faces.splice(i, 1); facemgr.scores.splice(i, 1); facemgr.meta.splice(i, 1); }
    res.json(facemgrPayload());
  });

  // ── Extras & Quality ────────────────────────────────────────────────
  app.get('/api/extras/frame_ops', (req, res) => {
    res.json({
      ops: [
        { id: 'denoise', name: 'Temporal Denoise', description: 'Removes grain and sensor noise' },
        { id: 'deflicker', name: 'Face Deflicker', description: 'Stabilizes inter-frame luminance fluctuations' },
        { id: 'sharpen', name: 'Unsharp Mask', description: 'Edge micro-contrast boost' },
        { id: 'color_match', name: 'Reinhard Color Match', description: 'Matches tone to reference' },
      ],
    });
  });

  // routes_quality.quality_analyze's shape. The old {score, recommendation} was no shape the engine sends,
  // so 1.0's report read every metric as undefined against the mock.
  app.post('/api/quality/analyze', (req, res) => {
    const path = String((req.body || {}).path || '');
    if (!path) return res.status(404).json({ message: 'No output available to analyze' });
    const isVideo = /\.(mp4|mov|mkv|webm|avi|gif|webp)$/i.test(path);
    res.json({
      ok: true, is_video: isVideo, sampled: isVideo ? 24 : 1, has_source: true,
      metrics: {
        identity_similarity: 0.512, identity_score: 90.5, sharpness_raw: 612.4, sharpness_score: 76.6,
        detection_rate: 95.8, ...(isVideo ? { temporal_stability: 88.1 } : {}),
        overall_score: isVideo ? 87.6 : 86.3, grade: 'A',
      },
    });
  });

  // routes_diagnostics.settings_advisor's shape: clip stats, and ONLY the settings it would change,
  // each with its reason. The old {advice, suggested_settings} was no shape the engine sends.
  app.post('/api/advisor', (req, res) => {
    if (progressState.processing) return res.status(409).json({ message: 'busy processing' });
    const cur = (req.body || {}).settings || appSettings;
    const recs = [
      { key: 'face_detector_threshold', value: 0.42, reason: 'Faces are small (3.1% of the frame at the smallest): a lower threshold keeps them detected.' },
      { key: 'detector_engine', value: 'retinaface', reason: 'SCRFD missed faces in 2 of 12 sampled frames; RetinaFace finds turned faces more reliably.' },
    ].filter((r) => cur[r.key] !== r.value);
    res.json({
      ok: true, is_video: true,
      stats: { sampled_frames: 12, detection_coverage: 83.3, median_faces: 2, min_face_size_pct: 3.1, max_face_size_pct: 11.4, brightness: 118.2, motion: 4.6 },
      recommendations: recs,
    });
  });

  
  app.post('/api/render/preflight', (req, res) => {
    const p = req.body || {};
    const isDesktop = activeHardwareProfile === 'desktop';
    const freeBytes = isDesktop ? 142 * 1024 * 1024 * 1024 : 18 * 1024 * 1024 * 1024;
    const targetSize = Number(p.target_size || 400 * 1024 * 1024);
    const batchCount = Math.max(1, Number(p.batch_count || 1));
    const requiredBytes = targetSize * 2.5 * batchCount;
    const ratio = +(freeBytes / Math.max(1, requiredBytes)).toFixed(2);
    const diskWarn = ratio < 1.5;
    const diskCheck = {
      ok: !diskWarn,
      free_bytes: freeBytes,
      free_gb: +(freeBytes / (1024 ** 3)).toFixed(2),
      required_bytes: requiredBytes,
      required_gb: +(requiredBytes / (1024 ** 3)).toFixed(2),
      ratio,
      warning: diskWarn
        ? `Low disk space: estimated ${(requiredBytes / 1024 ** 3).toFixed(1)} GB required (output + GOP segment footprint), but only ${(freeBytes / 1024 ** 3).toFixed(1)} GB free on output drive (<1.5x buffer).`
        : null,
    };

    const hasNvidia = isDesktop || appSettings.provider === 'cuda' || appSettings.provider === 'tensorrt';
    const codec = String(p.codec || appSettings.output_video_codec || 'libx264').toLowerCase();
    const encoderMismatch = hasNvidia && (codec === 'libx264' || codec === 'libx265' || codec.startsWith('libx'));
    const encoderCheck = {
      ok: !encoderMismatch,
      has_nvidia: hasNvidia,
      current_codec: codec,
      recommended_codec: hasNvidia ? 'h264_nvenc' : codec,
      warning: encoderMismatch
        ? 'NVIDIA GPU is active for Stage 3 inference, but video encoder is set to slow CPU libx264 instead of NVENC.'
        : null,
      auto_fix: encoderMismatch ? 'switch_nvenc' : null,
    };

    const isTrt = appSettings.provider === 'tensorrt';
    const trtReady = !isTrt || isDesktop;
    const trtStatus = trtReady ? '[TRT Ready]' : '[Will Compile ~90s]';
    const trtCheck = {
      ok: trtReady,
      is_trt: isTrt,
      status: trtStatus,
      warning: trtReady ? null : 'First-run TensorRT engine compile will occur (~90s).',
    };

    let maxFacePx = 0;
    for (const f of targetFacesInfoList) {
      if (f.width && f.height) {
        maxFacePx = Math.max(maxFacePx, f.width, f.height);
      } else if (f.bbox && f.bbox.length >= 4) {
        maxFacePx = Math.max(maxFacePx, Math.round(f.bbox[2]), Math.round(f.bbox[3]));
      }
    }
    if (maxFacePx <= 0 && p.max_face_px) {
      maxFacePx = Number(p.max_face_px);
    }
    const enhancer = String(p.selected_enhancer || appSettings.selected_enhancer || '');
    const isRestoreUltra = enhancer === 'Restore Ultra' || (enhancer !== '' && enhancer !== 'None' && appSettings.restore_ultra_frequency_blend);
    const resolutionMismatch = (maxFacePx > 256) && !isRestoreUltra;
    const resolutionCheck = {
      ok: !resolutionMismatch,
      max_face_px: maxFacePx,
      selected_enhancer: enhancer,
      is_restore_ultra: isRestoreUltra,
      warning: resolutionMismatch
        ? `Target face bounding box is ${maxFacePx}×${maxFacePx}px (>256px), but Restore Ultra is disabled. A 128px raw swap upscaled to ${maxFacePx}px will look soft.`
        : null,
      auto_fix: resolutionMismatch ? 'enable_restore_ultra' : null,
    };

    const warnings: Array<{ check: string; message: string }> = [];
    const autoFixes: Array<{ action: string; label: string; codec?: string; enhancer?: string }> = [];
    if (diskCheck.warning) warnings.push({ check: 'disk', message: diskCheck.warning });
    if (encoderCheck.warning) {
      warnings.push({ check: 'encoder', message: encoderCheck.warning });
      autoFixes.push({ action: 'switch_nvenc', label: 'Switch to NVENC', codec: 'h264_nvenc' });
    }
    if (trtCheck.warning) warnings.push({ check: 'trt', message: trtCheck.warning });
    if (resolutionCheck.warning) {
      warnings.push({ check: 'resolution', message: resolutionCheck.warning });
      autoFixes.push({ action: 'enable_restore_ultra', label: 'Enable Restore Ultra', enhancer: 'Restore Ultra' });
    }

    res.json({
      status: warnings.length === 0 ? 'ready' : 'warning',
      checks: {
        disk: diskCheck,
        encoder: encoderCheck,
        trt: trtCheck,
        resolution: resolutionCheck,
      },
      warnings,
      auto_fixes: autoFixes,
    });
  });

  app.post('/api/runtime_estimate', (req, res) => {
    res.json({ estimated_seconds: 14.5, fps: 28.5 });
  });

  // ── Presets & Queue ─────────────────────────────────────────────────
  app.get('/api/export/presets', (req, res) => {
    res.json({
      presets: [
        { id: 'web_1080p', name: 'Web Streaming (1080p MP4, CRF 18)', codec: 'libx264', crf: 18 },
        { id: 'cinema_4k', name: 'Cinematic Master (4K ProRes / HEVC)', codec: 'hevc_nvenc', crf: 12 },
        { id: 'lossless_png', name: 'Lossless Image Sequence (PNG)', codec: 'png', crf: 0 },
      ],
    });
  });

  app.post('/api/export/apply', (req, res) => res.json({ ok: true }));

  // ── Batch queue (SIMULATED; see mockQueue.ts) ─────────────────────────
  // A queued job drives the same progressState /api/progress and the telemetry
  // socket read, as the real queue shares api.py's `_progress` -- so the
  // ProcessingDock shows a batch exactly as it shows a single run. /api/swap's
  // 409 while `processing` therefore also holds during a batch.
  installMockQueue(app, {
    targets: () => targetEntries.map((t) => ({ name: t.name, media_id: t.media_id, frames: t.frames,
      start_frame: t.start_frame, end_frame: t.end_frame, fps: t.fps })),
    sources: () => sourceInfo.map((s) => ({ id: s.id, name: s.name })),
    personCount: () => new Set(targetGroupsList).size,
    fps: () => (activeHardwareProfile === 'desktop' ? 31.4 : 18.2),
    singleRunActive: () => progressState.processing && swapInterval !== null,
    onProgress: (job, phase) => {
      if (!job || phase === 'end') {
        const done = job?.state === 'COMPLETED';
        progressState = { ...progressState, processing: false, paused: false, pause_requested: false,
          progress: done ? 1.0 : progressState.progress,
          desc: job ? `[MOCK queue] ${job.label || job.target_name} -> ${job.state}${job.error ? ` (${job.error})` : ''}` : 'Ready',
          error: job && job.state === 'FAILED' ? job.error : '',
          output_filename: done ? job.outputs[0] || '' : '', runtime: getHardwareTelemetry(false) };
        return;
      }
      const p = job.progress;
      progressState = { ...progressState, processing: true,
        paused: job.state === 'PAUSED', pause_requested: job.state === 'PAUSE_REQUESTED',
        stop_requested: false, progress: p.fraction, current_frame: p.frames_done || 0,
        total_frames: p.frames_total || 0, fps: p.fps || 0, eta_seconds: p.eta_s || 0, error: '',
        desc: job.state === 'PAUSED' ? 'Paused' : job.state === 'PAUSE_REQUESTED' ? 'Pause requested...'
          : `[MOCK queue] ${job.target_name} <- ${job.source_name} · frame ${p.frames_done}/${p.frames_total}`,
        runtime: getHardwareTelemetry(true) };
    },
    onOutput: (job) => {
      const tIdx = Number(job.payload.target_index ?? 0);
      const outName = `output_${Date.now().toString().slice(-4)}_${job.target_name || 'media.mp4'}`;
      outputFiles.unshift({ name: outName, size: '9.8 MB', date: new Date().toISOString(),
        url: `/api/file/${outName}`, thumb: targetThumbs[tIdx], frames: job.progress.frames_total,
        resolution: '1920x1080' });
      historyRuns.unshift({ id: `run_${Date.now()}`, timestamp: Date.now(), target: job.target_name,
        source: job.source_name, frames: job.progress.frames_total, duration: 'simulated',
        avg_fps: job.progress.fps, enhancer: job.payload.enhancer || appSettings.selected_enhancer,
        model: job.payload.swap_model || appSettings.swap_model, output: `/api/file/${outName}`,
        mock_queue_job: job.id });
      return outName;
    },
  });

  app.get('/api/jobs/active', (req, res) => res.json({ jobs: [] }));
  app.get('/api/projects', (req, res) => res.json({ projects: [] }));
  app.post('/api/projects/:action', (req, res) => res.json({ ok: true }));
  app.post('/api/projects/:id/consent/revoke', (req, res) => res.json({ project_id: req.params.id, revoked_record_ids: [], disabled_queue_jobs: [] }));
  app.get('/api/faceset/library', (req, res) => res.json({ items: [] }));
  app.post('/api/faceset/library/:action', (req, res) => res.json({ ok: true }));
  app.get('/api/update/check', (req, res) => res.json({
    classification: 'SAFE', available: false, reasons: ['no newer commit is available on the configured branch'],
    candidate_sha: 'a'.repeat(40), candidate_date: '2026-09-22T00:00:00+00:00', candidate_ref: null,
    candidate_manifest: { present: true, valid: true, problems: [] },
    current: { sha: 'a'.repeat(40), date: '2026-09-22T00:00:00+00:00', branch: 'main', version: 'main@mock' },
    apply_channel: 'pinokio', apply_gated: false, checked_at: Date.now() / 1000, cached: false,
  }));
  // The engine's shape (storage_manager.StorageManager.scan / delete_item): a reviewed item list, and a
  // delete of ONE explicitly confirmed SAFE_TO_DELETE item. The old {total_gb, used_gb} stand-in was no
  // shape the engine ever sent.
  const storageItems = [
    { id: 'st-temp-1', relative_path: 'app/temp/preview_cache', category: 'temporary files', size_bytes: 734003200, is_directory: true,
      classification: 'SAFE_TO_DELETE', reason: 'Temporary frames left by an earlier render; regenerated on demand.', regenerable: true, referenced: false, reference_count: 0 },
    { id: 'st-log-1', relative_path: 'logs/api/old.log', category: 'logs', size_bytes: 1048576, is_directory: false,
      classification: 'SAFE_TO_DELETE', reason: 'An old launcher log.', regenerable: true, referenced: false, reference_count: 0 },
    { id: 'st-trt-1', relative_path: 'app/models/trt_cache', category: 'application cache', size_bytes: 2147483648, is_directory: true,
      classification: 'REVIEW_BEFORE_DELETE', reason: 'TensorRT engines; deleting forces a ~90 s rebuild per model.', regenerable: true, referenced: false, reference_count: 0 },
    { id: 'st-out-1', relative_path: 'app/output/clip_swapped.mp4', category: 'outputs', size_bytes: 52428800, is_directory: false,
      classification: 'PROTECTED', reason: 'A render output referenced by the run history.', regenerable: false, referenced: true, reference_count: 1 },
  ];
  const storageReview = () => {
    const names = Array.from(new Set(storageItems.map((i) => i.category)));
    return {
      schema_version: 1, project_root: 'C:/mock/roop-ultimate', active_work: !!progressState.processing,
      active_reasons: progressState.processing ? ['render in progress'] : [],
      categories: names.map((name) => {
        const list = storageItems.filter((i) => i.category === name);
        return { name, status: 'VERIFIED', evidence: `mock ${name}`, item_count: list.length, size_bytes: list.reduce((n, i) => n + i.size_bytes, 0) };
      }),
      items: storageItems,
      deletion_policy: 'Only a single freshly revalidated SAFE_TO_DELETE item may be explicitly deleted.',
    };
  };
  app.get('/api/storage', (req, res) => res.json(storageReview()));
  app.post('/api/storage/delete', (req, res) => {
    const body = req.body || {};
    if (!body.confirm) return res.status(400).json({ message: 'explicit confirmation is required before deleting storage', storage_error: true });
    const at = storageItems.findIndex((i) => i.id === String(body.item_id || ''));
    if (at < 0) return res.status(404).json({ message: 'storage item not found; rescan', storage_error: true });
    if (storageItems[at].classification !== 'SAFE_TO_DELETE') return res.status(409).json({ message: 'item is not SAFE_TO_DELETE', storage_error: true });
    const [gone] = storageItems.splice(at, 1);
    res.json({ deleted: gone, inventory: storageReview() });
  });
  app.get('/api/runtime/state', (req, res) => res.json({ state: 'ready', initialized: true, ...getHardwareTelemetry(progressState.processing) }));

  // ── Hardware Benchmark & Optimization Suite ─────────────────────────
  interface BenchmarkProgressState {
    running: boolean;
    cancelled: boolean;
    done: boolean;
    error: string | null;
    phase: string;
    status: string;
    frame: number;
    total_frames: number;
    progress_pct: number;
    current_fps: number;
    average_fps: number;
    elapsed_sec: number;
    eta_sec: number;
    vram_used_mb: number;
    vram_pct: number;
    gpu_pct: number;
    faces: string;
    mode: string;
  }

  let benchmarkState: BenchmarkProgressState = {
    running: false,
    cancelled: false,
    done: false,
    error: null,
    phase: 'idle',
    status: 'Ready to evaluate',
    frame: 0,
    total_frames: 90,
    progress_pct: 0,
    current_fps: 0,
    average_fps: 0,
    elapsed_sec: 0,
    eta_sec: 0,
    vram_used_mb: 3200,
    vram_pct: 26,
    gpu_pct: 0,
    faces: '1',
    mode: 'quick',
  };

  let benchmarkInterval: any = null;
  let lastBenchmarkReport: any = {
    ready: true,
    run_id: 'run_baseline_rtx4070_prev',
    timestamp: new Date(Date.now() - 3600000).toISOString(),
    score: 94,
    badge: 'Optimal Balanced',
    badge_tone: 'good',
    badge_detail: 'High throughput achieved with safe 3.1 GB unfragmented VRAM buffer.',
    bottleneck: 'GPU Compute Bound (Expected)',
    bottleneck_evidence: [
      'Engine saturation reached 96% with zero PCIe bandwidth throttling.',
      'Frame pacing stability within 4.2% jitter margin.',
      'Dual TRT execution pool fully occupied without context eviction.',
    ],
    average_fps: 24.8,
    p1_low_fps: 20.4,
    avg_latency_ms: 40.3,
    p99_latency_ms: 54.1,
    peak_vram_mb: 8940,
    applied: true,
    device: {
      gpu_name: 'NVIDIA GeForce RTX 4070 Desktop (12GB)',
      vram_total_mb: 12288,
      cpu_logical_cores: 32,
    },
    active_models: {
      swapper: 'inswapper_128',
      enhancer: 'None',
      mask_engine: 'box_tight',
    },
    thermal: {
      throttling_detected: false,
      retention_pct: 99.2,
    },
    presets: {
      balanced: {
        threads: 10,
        temp_format: 'png',
        recommended_settings: {
          max_threads: 10,
          perf_trt_pool: 2,
          perf_detmask_pool: 2,
          perf_detector_pool: 2,
          temp_frame_format: 'png',
        },
      },
      max_throughput: {
        threads: 14,
        temp_format: 'jpg',
        recommended_settings: {
          max_threads: 14,
          perf_trt_pool: 3,
          perf_detmask_pool: 2,
          perf_detector_pool: 2,
          temp_frame_format: 'jpg',
        },
      },
      stable_low_power: {
        threads: 6,
        temp_format: 'png',
        recommended_settings: {
          max_threads: 6,
          perf_trt_pool: 1,
          perf_detmask_pool: 1,
          perf_detector_pool: 1,
          temp_frame_format: 'png',
        },
      },
    },
    recommended_settings: {
      max_threads: 10,
      perf_trt_pool: 2,
      perf_detmask_pool: 2,
      perf_detector_pool: 2,
      temp_frame_format: 'png',
    },
    comparison: [
      { setting: 'Execution Threads', key: 'max_threads', current: 10, recommended: 10, changed: false, note: 'Matches 24 physical cores optimal dispatch', requires_restart: false },
      { setting: 'TensorRT Swap Pool', key: 'perf_trt_pool', current: 2, recommended: 2, changed: false, note: 'Parallel dual-instance inference without paging', requires_restart: true },
      { setting: 'Detection Mask Pool', key: 'perf_detmask_pool', current: 2, recommended: 2, changed: false, note: 'Prevents CPU-GPU mask synchronization stalls', requires_restart: true },
      { setting: 'Detector Model Pool', key: 'perf_detector_pool', current: 2, recommended: 2, changed: false, note: 'Smooth multi-face detection pipeline', requires_restart: true },
      { setting: 'Temp Frame Format', key: 'temp_frame_format', current: 'png', recommended: 'png', changed: false, note: 'Preserves lossless 10-bit source fidelity', requires_restart: false },
    ],
  };

  let savedBenchmarkProfiles: any[] = [
    {
      run_id: 'run_baseline_rtx4070_prev',
      timestamp: new Date(Date.now() - 3600000).toISOString(),
      score: 94,
      avg_fps: 24.8,
      p1_low_fps: 20.4,
      workload: '1 Face (Solo) · Quick',
      active_models: { swapper: 'inswapper_128', enhancer: 'None' },
      applied: true,
      recommended_settings: {
        max_threads: 10,
        perf_trt_pool: 2,
        perf_detmask_pool: 2,
        perf_detector_pool: 2,
        temp_frame_format: 'png',
      },
    },
    {
      run_id: 'run_laptop_rtx3060_mobile',
      timestamp: new Date(Date.now() - 86400000).toISOString(),
      score: 79,
      avg_fps: 15.2,
      p1_low_fps: 12.1,
      workload: '2 Faces (Duo) · Full',
      active_models: { swapper: 'inswapper_128', enhancer: 'GPEN-BFR-512' },
      applied: false,
      recommended_settings: {
        max_threads: 4,
        perf_trt_pool: 0,
        perf_detmask_pool: 0,
        perf_detector_pool: 0,
        temp_frame_format: 'png',
      },
    },
  ];

  app.get('/api/benchmark/prompt', (req, res) => {
    const isDesktop = activeHardwareProfile === 'desktop';
    res.json({
      can_run: !progressState.processing,
      gpu_name: isDesktop ? 'NVIDIA GeForce RTX 4070 Desktop (12GB)' : 'NVIDIA GeForce RTX 3060 Laptop GPU (6GB)',
      active_models: {
        swapper: appSettings.swap_model || 'inswapper_128',
        enhancer: appSettings.selected_enhancer || 'None',
        mask_engine: appSettings.face_demarcate || 'box_tight',
      },
      default_faces: '1',
      default_mode: 'quick',
      warnings: progressState.processing
        ? ['A render process is actively utilizing the GPU. Benchmarking now would measure a busy card and degrade rendering throughput.']
        : [],
    });
  });

  app.post('/api/benchmark/start', (req, res) => {
    if (progressState.processing) {
      return res.status(409).json({ message: 'A render is in progress — benchmarking now would measure a busy GPU.' });
    }
    if (benchmarkState.running) {
      return res.status(409).json({ message: 'A benchmark is already running.' });
    }

    const faces = String(req.body?.faces || '1');
    const mode = String(req.body?.mode || 'quick');
    const totalFrames = mode === 'full' ? 300 : 90;
    const isDesktop = activeHardwareProfile === 'desktop';
    const baseFps = isDesktop ? (faces === '1' ? 24.5 : faces === '2' ? 18.2 : 13.5) : (faces === '1' ? 15.2 : faces === '2' ? 10.4 : 7.1);

    benchmarkState = {
      running: true,
      cancelled: false,
      done: false,
      error: null,
      phase: 'prepare',
      status: 'Allocating benchmark tensors and warming up CUDA runtime...',
      frame: 0,
      total_frames: totalFrames,
      progress_pct: 0,
      current_fps: 0,
      average_fps: 0,
      elapsed_sec: 0,
      eta_sec: Math.ceil(totalFrames / baseFps),
      vram_used_mb: isDesktop ? 4500 : 2600,
      vram_pct: isDesktop ? 36 : 43,
      gpu_pct: 45,
      faces,
      mode,
    };

    let stepCount = 0;
    if (benchmarkInterval) clearInterval(benchmarkInterval);

    benchmarkInterval = setInterval(() => {
      if (!benchmarkState.running) {
        clearInterval(benchmarkInterval);
        return;
      }

      stepCount++;
      benchmarkState.elapsed_sec = stepCount * 0.5;

      if (stepCount < 3) {
        benchmarkState.phase = 'prepare';
        benchmarkState.status = 'Pre-allocating pinned memory buffers & profiling tensor graph...';
        benchmarkState.gpu_pct = 50 + stepCount * 10;
        return;
      }

      benchmarkState.phase = 'measuring';
      const frameDelta = Math.max(1, Math.round(baseFps * 0.5 + (Math.random() * 2 - 1)));
      benchmarkState.frame = Math.min(benchmarkState.total_frames, benchmarkState.frame + frameDelta);
      benchmarkState.progress_pct = (benchmarkState.frame / benchmarkState.total_frames) * 100;
      benchmarkState.current_fps = +(baseFps + (Math.random() * 1.8 - 0.9)).toFixed(1);
      benchmarkState.average_fps = +(baseFps * 0.98 + (Math.random() * 0.4)).toFixed(1);
      benchmarkState.gpu_pct = Math.min(99, Math.round(92 + Math.random() * 6));
      benchmarkState.vram_used_mb = isDesktop ? Math.round(8600 + Math.random() * 300) : Math.round(4100 + Math.random() * 200);
      benchmarkState.vram_pct = isDesktop ? Math.round((benchmarkState.vram_used_mb / 12288) * 100) : Math.round((benchmarkState.vram_used_mb / 6144) * 100);

      const remainingFrames = benchmarkState.total_frames - benchmarkState.frame;
      benchmarkState.eta_sec = Math.max(0, Math.ceil(remainingFrames / baseFps));
      benchmarkState.status = `Processing benchmark frame ${benchmarkState.frame}/${benchmarkState.total_frames} (${benchmarkState.current_fps} FPS)`;

      if (benchmarkState.frame >= benchmarkState.total_frames) {
        clearInterval(benchmarkInterval);
        benchmarkState.running = false;
        benchmarkState.done = true;
        benchmarkState.phase = 'complete';
        benchmarkState.status = 'Benchmark evaluation complete. Compiling dashboard report...';
        benchmarkState.progress_pct = 100;

        // Build report
        const finalAvgFps = +(baseFps * 1.01).toFixed(2);
        const finalP1Low = +(baseFps * 0.82).toFixed(2);
        const finalScore = isDesktop ? 94 : 81;
        const newRunId = `run_${Date.now()}`;

        lastBenchmarkReport = {
          ready: true,
          run_id: newRunId,
          timestamp: new Date().toISOString(),
          score: finalScore,
          badge: isDesktop ? 'Optimal Balanced' : 'Stable Mobile Tuned',
          badge_tone: isDesktop ? 'good' : 'neutral',
          badge_detail: isDesktop
            ? 'Optimal 100% on-device VRAM residency with 0 PCIe thrash.'
            : 'Balanced profile constrained to safe 1.5GB parallel stabilization buffer.',
          bottleneck: isDesktop ? 'GPU Bound (Optimal)' : 'VRAM Headroom Guard Active',
          bottleneck_evidence: isDesktop
            ? [
                'GPU core utilization sustained at 96% throughout all measurement passes.',
                '1% low frame pacing remains above 80% of mean execution throughput.',
                'TRT Engine memory footprint comfortably beneath 12.0 GB hard budget.',
              ]
            : [
                'GPU memory constrained to 6.0GB VRAM tier; TRT pool set to 0 for single-context safety.',
                'Adaptive block sizing engaged to prevent system paging memory spikes.',
              ],
          average_fps: finalAvgFps,
          p1_low_fps: finalP1Low,
          avg_latency_ms: +(1000 / finalAvgFps).toFixed(1),
          p99_latency_ms: +(1000 / finalP1Low * 1.08).toFixed(1),
          peak_vram_mb: isDesktop ? 8920 : 4380,
          applied: false,
          device: {
            gpu_name: isDesktop ? 'NVIDIA GeForce RTX 4070 Desktop (12GB)' : 'NVIDIA GeForce RTX 3060 Laptop GPU (6GB)',
            vram_total_mb: isDesktop ? 12288 : 6144,
            cpu_logical_cores: isDesktop ? 32 : 16,
          },
          active_models: {
            swapper: appSettings.swap_model || 'inswapper_128',
            enhancer: appSettings.selected_enhancer || 'None',
            mask_engine: appSettings.face_demarcate || 'box_tight',
          },
          thermal: {
            throttling_detected: false,
            retention_pct: isDesktop ? 99.4 : 96.8,
          },
          presets: {
            balanced: {
              threads: isDesktop ? 10 : 4,
              temp_format: 'png',
              recommended_settings: {
                max_threads: isDesktop ? 10 : 4,
                perf_trt_pool: isDesktop ? 2 : 0,
                perf_detmask_pool: isDesktop ? 2 : 0,
                perf_detector_pool: isDesktop ? 2 : 0,
                temp_frame_format: 'png',
              },
            },
            max_throughput: {
              threads: isDesktop ? 14 : 6,
              temp_format: 'jpg',
              recommended_settings: {
                max_threads: isDesktop ? 14 : 6,
                perf_trt_pool: isDesktop ? 3 : 1,
                perf_detmask_pool: isDesktop ? 2 : 1,
                perf_detector_pool: isDesktop ? 2 : 1,
                temp_frame_format: 'jpg',
              },
            },
            stable_low_power: {
              threads: isDesktop ? 6 : 2,
              temp_format: 'png',
              recommended_settings: {
                max_threads: isDesktop ? 6 : 2,
                perf_trt_pool: isDesktop ? 1 : 0,
                perf_detmask_pool: isDesktop ? 1 : 0,
                perf_detector_pool: isDesktop ? 1 : 0,
                temp_frame_format: 'png',
              },
            },
          },
          recommended_settings: {
            max_threads: isDesktop ? 10 : 4,
            perf_trt_pool: isDesktop ? 2 : 0,
            perf_detmask_pool: isDesktop ? 2 : 0,
            perf_detector_pool: isDesktop ? 2 : 0,
            temp_frame_format: 'png',
          },
          comparison: [
            {
              setting: 'Execution Threads',
              key: 'max_threads',
              current: appSettings.max_threads,
              recommended: isDesktop ? 10 : 4,
              changed: appSettings.max_threads !== (isDesktop ? 10 : 4),
              note: isDesktop ? 'Balances CPU extraction and GPU submission queues' : 'Caps host CPU dispatch to avoid laptop thermal throttling',
              requires_restart: false,
            },
            {
              setting: 'TensorRT Swap Pool',
              key: 'perf_trt_pool',
              current: appSettings.perf_trt_pool,
              recommended: isDesktop ? 2 : 0,
              changed: appSettings.perf_trt_pool !== (isDesktop ? 2 : 0),
              note: isDesktop ? 'Dual inference engines in VRAM' : 'Zero pool single-context for 6GB VRAM limit',
              requires_restart: true,
            },
            {
              setting: 'Detection Mask Pool',
              key: 'perf_detmask_pool',
              current: appSettings.perf_detmask_pool,
              recommended: isDesktop ? 2 : 0,
              changed: appSettings.perf_detmask_pool !== (isDesktop ? 2 : 0),
              note: 'Eliminates mask generation bottleneck',
              requires_restart: true,
            },
            {
              setting: 'Detector Pool',
              key: 'perf_detector_pool',
              current: appSettings.perf_detector_pool,
              recommended: isDesktop ? 2 : 0,
              changed: appSettings.perf_detector_pool !== (isDesktop ? 2 : 0),
              note: 'Concurrent face detector passes',
              requires_restart: true,
            },
            {
              setting: 'Temporary Frame Format',
              key: 'temp_frame_format',
              current: appSettings.temp_frame_format || 'png',
              recommended: 'png',
              changed: false,
              note: 'Lossless disk frame extraction',
              requires_restart: false,
            },
          ],
        };

        savedBenchmarkProfiles.unshift({
          run_id: newRunId,
          timestamp: lastBenchmarkReport.timestamp,
          score: finalScore,
          avg_fps: finalAvgFps,
          p1_low_fps: finalP1Low,
          workload: `${faces} Face${faces === '1' ? '' : 's'} · ${mode === 'full' ? 'Full' : 'Quick'}`,
          active_models: lastBenchmarkReport.active_models,
          applied: false,
          recommended_settings: lastBenchmarkReport.recommended_settings,
        });
      }
    }, 500);

    res.json({
      status: 'started',
      message: 'Hardware benchmark execution initiated',
      frames: totalFrames,
    });
  });

  app.get('/api/benchmark/progress', (req, res) => {
    res.json(benchmarkState);
  });

  app.post('/api/benchmark/cancel', (req, res) => {
    if (benchmarkInterval) clearInterval(benchmarkInterval);
    benchmarkState.running = false;
    benchmarkState.cancelled = true;
    benchmarkState.phase = 'cancelled';
    benchmarkState.status = 'Benchmark cancelled by user';
    res.json({ ok: true, status: 'cancelled' });
  });

  app.get('/api/benchmark/result', (req, res) => {
    if (!lastBenchmarkReport) {
      return res.json({ ready: false, running: benchmarkState.running, error: benchmarkState.error });
    }
    res.json({ ...lastBenchmarkReport, ready: true });
  });

  app.post('/api/benchmark/apply', (req, res) => {
    const recommended = req.body?.recommended_settings || lastBenchmarkReport?.recommended_settings;
    if (recommended && typeof recommended === 'object') {
      Object.assign(appSettings, recommended);
      if (lastBenchmarkReport) lastBenchmarkReport.applied = true;
      const targetRunId = req.body?.run_id || lastBenchmarkReport?.run_id;
      if (targetRunId) {
        const found = savedBenchmarkProfiles.find((p) => p.run_id === targetRunId);
        if (found) found.applied = true;
      }
      return res.json({ status: 'applied', message: 'Recommended settings applied successfully' });
    }
    res.status(400).json({ status: 'error', message: 'No recommended settings provided' });
  });

  app.post('/api/benchmark/decline', (req, res) => {
    if (lastBenchmarkReport) lastBenchmarkReport.applied = false;
    res.json({ status: 'declined', message: 'Benchmark recommendations declined' });
  });

  app.post('/api/benchmark/revert', (req, res) => {
    const isDesktop = activeHardwareProfile === 'desktop';
    appSettings.max_threads = isDesktop ? 10 : 4;
    appSettings.perf_trt_pool = isDesktop ? 2 : 0;
    appSettings.perf_detmask_pool = isDesktop ? 2 : 0;
    appSettings.perf_detector_pool = isDesktop ? 2 : 0;
    appSettings.temp_frame_format = 'png';
    if (lastBenchmarkReport) lastBenchmarkReport.applied = false;
    res.json({ status: 'reverted', message: 'Restored factory stock defaults for benchmark-owned settings' });
  });

  app.get('/api/benchmark/defaults', (req, res) => {
    res.json({
      owned_settings: ['max_threads', 'perf_trt_pool', 'perf_detmask_pool', 'perf_detector_pool', 'temp_frame_format'],
      defaults: {
        max_threads: 10,
        perf_trt_pool: 2,
        perf_detmask_pool: 2,
        perf_detector_pool: 2,
        temp_frame_format: 'png',
      },
    });
  });

  app.get('/api/benchmark/profiles', (req, res) => {
    res.json({ profiles: savedBenchmarkProfiles });
  });

  app.post('/api/benchmark/profiles/apply', (req, res) => {
    const runId = req.body?.run_id;
    let rec = req.body?.recommended_settings;
    if (!rec && runId) {
      const p = savedBenchmarkProfiles.find((x) => x.run_id === runId);
      rec = p?.recommended_settings;
    }
    if (rec && typeof rec === 'object') {
      Object.assign(appSettings, rec);
      savedBenchmarkProfiles.forEach((p) => {
        p.applied = p.run_id === runId;
      });
      return res.json({ status: 'applied', message: `Profile ${runId} applied successfully` });
    }
    res.status(404).json({ status: 'error', message: 'Profile not found' });
  });

  app.get('/api/settings/benchmark_threads', (req, res) => {
    res.json({
      threads: [2, 4, 6, 8, 10, 12, 16],
      fps: [8.2, 14.1, 18.9, 22.4, 25.1, 24.8, 23.5],
      optimal_threads: activeHardwareProfile === 'desktop' ? 10 : 4,
    });
  });

  // ── Livecam & Desktop Capture (Stage 19) ───────────────────────────
  let livecamActive = false;
  let livecamConfig = { source_type: 'webcam', target_id: 0, crop: null };

  const mockMonitors = [
    { index: 0, name: 'Display 1 (Primary)', width: 1920, height: 1080, left: 0, top: 0, right: 1920, bottom: 1080, is_primary: true },
    { index: 1, name: 'Display 2 (Reference Monitor)', width: 2560, height: 1440, left: 1920, top: 0, right: 4480, bottom: 1440, is_primary: false },
  ];
  const mockWindows = [
    { hwnd: 1001, title: 'OBS Studio 30.2 - Clean Feed Window', width: 1920, height: 1080, left: 100, top: 100, right: 2020, bottom: 1180, is_minimized: false },
    { hwnd: 1002, title: 'VLC Media Player - Reference Target', width: 1280, height: 720, left: 200, top: 150, right: 1480, bottom: 870, is_minimized: false },
    { hwnd: 1003, title: 'DaVinci Resolve Studio 19 - Grading Node', width: 2560, height: 1440, left: 0, top: 0, right: 2560, bottom: 1440, is_minimized: false },
  ];
  const mockWebcams = [
    { id: 'webcam:0', kind: 'webcam', index: 0, name: 'Default Camera (Device 0)' },
    { id: 'webcam:1', kind: 'webcam', index: 1, name: 'Secondary Camera (Device 1)' },
  ];

  app.get('/api/livecam/sources', (req, res) => {
    res.json({
      webcams: mockWebcams,
      monitors: mockMonitors,
      windows: mockWindows,
    });
  });

  app.get('/api/livecam/monitors', (req, res) => {
    res.json({ monitors: mockMonitors });
  });

  app.get('/api/livecam/windows', (req, res) => {
    res.json({ windows: mockWindows });
  });

  app.get('/api/livecam/status', (req, res) => res.json({
    active: livecamActive,
    fps: 30,
    stats: { frames: livecamActive ? 1 : 0 },
    source_type: livecamConfig.source_type,
    target_id: livecamConfig.target_id,
    crop: livecamConfig.crop,
  }));

  app.post('/api/livecam/start', (req, res) => {
    livecamActive = true;
    const body = req.body || {};
    livecamConfig = {
      source_type: body.source_type || 'webcam',
      target_id: body.window_id ?? body.monitor_index ?? body.cam_number ?? 0,
      crop: body.crop || null,
    };
    res.json({
      ok: true,
      active: true,
      starting: true,
      detector_interval: body.detector_interval || 6,
      source_type: livecamConfig.source_type,
      target_id: livecamConfig.target_id,
      crop: livecamConfig.crop,
    });
  });

  app.post('/api/livecam/stop', (req, res) => {
    livecamActive = false;
    res.json({ ok: true, active: false });
  });

  app.get('/api/livecam/frame', (req, res) => {
    const thumb = createSampleTargetSvg('Virtual LiveCam Stream', 1, 1, false, 888);
    res.setHeader('Content-Type', 'image/svg+xml');
    res.send(Buffer.from(thumb.split(',')[1], 'base64'));
  });

  // Mock static file responder for preview/downloads
  app.get('/api/file/:name', (req, res) => {
    const name = req.params.name;
    const thumb = createSampleTargetSvg(`File: ${name}`, 1, 100, true, 303);
    res.setHeader('Content-Type', 'image/svg+xml');
    res.send(Buffer.from(thumb.split(',')[1], 'base64'));
  });

  // ── Terms & Compliance ──────────────────────────────────────────────
  let termsAcknowledged = true;
  app.get('/api/terms', (req, res) => {
    res.json({
      text: 'Roop Ultimate End-User License and Terms of Ethical AI Generation.',
      version: '1.0',
      acknowledged: termsAcknowledged,
      source: 'TERMS.md',
    });
  });
  app.post('/api/terms/acknowledge', (req, res) => {
    termsAcknowledged = true;
    res.json({ acknowledged: true, version: '1.0' });
  });

  // ── React UI 2.0: DFM import, helper models, leftover slices, LUTs, audition audio ──
  const mockDfm: { key: string; name: string; bytes: number; sidecar: boolean }[] = [];
  const mockLuts: { path: string; name: string }[] = [];
  app.get('/api/models/dfm', (_req, res) => res.json({ folder: 'C:/mock/models/dfm', models: mockDfm }));
  app.post('/api/models/dfm/import', upload.single('file'), (req, res) => {
    const name = req.file?.originalname || '';
    if (!/\.dfm$/i.test(name)) { res.status(400).json({ message: 'choose a DeepFaceLab .dfm file' }); return; }
    const stem = name.replace(/\.dfm$/i, '');
    if (mockDfm.some((m) => m.name === stem)) { res.status(409).json({ message: `a DFM named '${stem}' is already installed` }); return; }
    const entry = { key: `dfm:${stem}`, name: stem, bytes: req.file?.size || 0, sidecar: false };
    mockDfm.push(entry);
    res.json({ ...entry, size: 224 });
  });
  app.get('/api/models/helpers', (_req, res) => res.json({
    helpers: [['liveportrait', 'LivePortrait expression'], ['xseg', 'XSeg occlusion mask'], ['bisenet', 'BiSeNet face parser']]
      .map(([id, title]) => ({ id, title, note: '', ready: true, files: [{ file: `${id}.onnx`, present: true, required: true, bytes: 1024 }] })),
  }));
  app.get('/api/queue/segments/orphans', (_req, res) => res.json({ orphans: [] }));
  app.post('/api/queue/segments/orphans/delete', (_req, res) => res.json({ removed: [], failed: [], orphans: [] }));
  app.get('/api/lut/list', (_req, res) => res.json({ luts: mockLuts }));
  app.post('/api/lut/upload', upload.single('file'), (req, res) => {
    const name = req.file?.originalname || '';
    if (!/\.cube$/i.test(name)) { res.status(400).json({ message: 'only .cube 3D LUT files are accepted' }); return; }
    const entry = { path: `C:/mock/luts/${name}`, name };
    mockLuts.unshift(entry);
    res.json({ ...entry, size: 2 });
  });
  // One second of silence as 8 kHz mono PCM: enough for an <audio> element to load and play.
  app.get('/api/audio/audition', (_req, res) => {
    const data = 8000 * 2;
    const wav = Buffer.alloc(44 + data);
    wav.write('RIFF', 0); wav.writeUInt32LE(36 + data, 4); wav.write('WAVEfmt ', 8); wav.writeUInt32LE(16, 16);
    wav.writeUInt16LE(1, 20); wav.writeUInt16LE(1, 22); wav.writeUInt32LE(8000, 24); wav.writeUInt32LE(data, 28);
    wav.writeUInt16LE(2, 32); wav.writeUInt16LE(16, 34); wav.write('data', 36); wav.writeUInt32LE(data, 40);
    res.type('audio/wav').send(wav);
  });

  // The engine's shape (app/roop/engine_inventory.py): one choice of each family that cannot run, the rest not checked.
  app.get('/api/models/engines', (_req, res) => {
    const file = (name: string, state: string, rights: string) => ({ file: name, state, rights, sha256: 'b'.repeat(64) });
    const ready = (name: string, f?: string) => ({ name, state: 'ready', reason: '', files: f ? [file(f, 'ready', 'STRICT_FREE')] : [] });
    res.json({
      swap_engines: [
        ready('inswapper', 'inswapper_128.onnx'), ready('hyperswap_1a_256', 'hyperswap_1a_256.onnx'), ready('realswap', 'hififace_unofficial_256.onnx'),
        { name: 'simswap', state: 'unavailable', reason: 'simswap_256.onnx: rights not approved', files: [file('simswap_256.onnx', 'blocked', 'BLOCKED')] },
      ],
      families: {
        selected_enhancer: [ready('None'), ready('GFPGAN', 'GFPGANv1.4.onnx'), { name: 'GPEN', state: 'unavailable', reason: 'GPEN-BFR-512.onnx: not installed', files: [file('GPEN-BFR-512.onnx', 'missing', 'BLOCKED')] }],
        mask_engine: [ready('None'), ready('DFL XSeg', 'xseg.onnx')], detector_engine: [ready('scrfd', 'buffalo_l/det_10g.onnx')], recognizer: [ready('default', 'buffalo_l/w600k_r50.onnx')],
      },
    });
  });
  app.get('/api/provenance/receipt', (_req, res) => res.json({ status: 'ok', enabled: true }));
  app.post('/api/provenance/verify', (_req, res) => res.json({
    status: 'VERIFIED_TRUSTED_KEY_AND_CONTENT', verified: true, content_verified: true, trusted: true, reason: '',
    manifest: { sha256: 'c'.repeat(64), size_bytes: 18_400_000, settings: { export: {
      kind: 'video', frames: 180, audio_samples: 288_000, audio_rate: 48_000, timing: { against: 'source', max_error_ms: 0 },
      notes: ["only the first of the source's 2 audio tracks is in the output"] } } },
    media: { codec: 'h264', width: 1920, height: 1080, fps: 30, frames: 180, rotation: 0, duration_s: 6, audio_codec: 'aac' },
  }));
  app.get('/api/quality/exceptions', (_req, res) => res.json({ videos: [] }));
  app.get('/api/reviews', (_req, res) => res.json({ reviews: [], keep: 50 }));

  // ── Models Integrity ────────────────────────────────────────────────
  app.get('/api/models/integrity', (req, res) => {
    res.json({
      phase: 'idle',
      message: 'All neural weights and ONNX models verified intact.',
      busy: false,
      files: [],
      download_bytes_done: 0,
      download_bytes_total: 0,
      download_percent: null,
      started_at: null,
      finished_at: null,
    });
  });

  // ── Live Stream & Frame Peek ─────────────────────────────────────────
  app.get('/api/live_frame', (req, res) => {
    const thumb = createSampleTargetSvg('Live Swapped Stream Frame', 1, 1, false, 777);
    res.setHeader('Content-Type', 'image/svg+xml');
    res.send(Buffer.from(thumb.split(',')[1], 'base64'));
  });

  app.get('/api/livecam/audio/devices', (req, res) => {
    res.json({
      devices: [
        { id: 'default', name: 'Default Audio Input Device' },
        { id: 'mic1', name: 'Studio Microphone (USB Audio)' },
      ],
    });
  });

  app.post('/api/lipsync/audio/add', upload.single('file'), (req, res) => {
    res.json({
      filename: req.file?.originalname || 'sample_dub.wav',
      path: `temp/${req.file?.originalname || 'sample_dub.wav'}`,
      duration: 14.5,
    });
  });

  // ── File Serving (Query Parameter and Route Parameter) ──────────────
  app.get('/api/file', (req, res) => {
    const filePath = (req.query.path as string) || 'download';
    const filename = path.basename(filePath);
    const thumb = createSampleTargetSvg(`File: ${filename}`, 1, 100, true, 303);
    res.setHeader('Content-Type', 'image/svg+xml');
    res.setHeader('Content-Disposition', `inline; filename="${filename}"`);
    res.send(Buffer.from(thumb.split(',')[1], 'base64'));
  });

  // ── Benchmark Management ────────────────────────────────────────────
  let providerBenchmarkStatus = {
    running: false,
    progress: 0,
    profile: 'providers',
    mock_sample: false,
    status_msg: '',
    logs: [] as string[],
    result: null as Record<string, unknown> | null,
    error: '',
  };

  app.post('/api/settings/benchmark_threads', (req, res) => {
    const profile = typeof req.body?.profile === 'string' ? req.body.profile : 'full';
    if (profile !== 'providers') {
      return res.status(400).json({ message: 'The mock server only has a provider benchmark sample.' });
    }
    providerBenchmarkStatus = {
      running: false,
      progress: 1,
      profile,
      mock_sample: true,
      status_msg: 'Mock sample complete (RTX 4070 fixture)',
      logs: ['Mock sample only; the values come from the checked-in RTX 4070 fixture.'],
      result: providerBenchmarkResult,
      error: '',
    };
    res.json({ status: 'started', profile, est_sec: 1 });
  });

  app.get('/api/settings/benchmark_status', (req, res) => {
    res.json(providerBenchmarkStatus);
  });

  app.post('/api/settings/benchmark_cancel', (req, res) => {
    providerBenchmarkStatus = {
      ...providerBenchmarkStatus,
      running: false,
      status_msg: 'Cancelled',
      result: null,
    };
    res.json({ status: 'cancelled' });
  });

  // ── Extras & Frame Post-Processing ──────────────────────────────────
  app.post('/api/extras/apply', upload.single('file'), (req, res) => {
    // The audio half of mouth custody (the media editor has no mouth): an out-of-range slip or a non-audio track is a 422.
    const audio = normalizeMouthCustody({ audio_offset_ms: req.body?.audio_offset_ms, override_audio_path: req.body?.override_audio_path || undefined });
    if ('error' in audio) { res.status(422).json({ message: audio.error }); return; }
    res.json({
      path: '/outputs/edited_sample.png',
      url: '/outputs/edited_sample.png',
      name: 'edited_sample.png',
      absolute_path: 'output/edited_sample.png',
      kind: 'image',
    });
  });

  app.post('/api/extras/enhance', upload.single('file'), (req, res) => {
    const op = req.body?.operation || 'upscale';
    const sub = req.body?.subtype || 'esrganx2';
    res.json({
      path: `/outputs/${op}_${sub}_sample.png`,
      url: `/outputs/${op}_${sub}_sample.png`,
      name: `${op}_${sub}_sample.png`,
      absolute_path: `output/${op}_${sub}_sample.png`,
      kind: 'image',
    });
  });

  // ── Face Manager Archive ────────────────────────────────────────────
  app.post('/api/facemgr/faceset', upload.single('file'), (req, res) => {
    res.json({
      faces: [],
      count: 0,
    });
  });

  // ── Identity Blender ────────────────────────────────────────────────
  // Shapes mirror app/routes_identity.py; the numbers come from mock-server/identityMock.ts (a fixed pair cosine,
  // not embeddings). The recipe is sanitised the way BlendRecipe.from_payload does it, so the UI reads back what the
  // backend would hold (dials cleared to the four names, keyframes sorted / deduped / restricted to the sources).
  let identityRecipe = identityMock.emptyRecipe();
  const identityLimits = () => ({
    max_sources: identityMock.MAX_SOURCES, age_years: 30, dial_sigmas: 2.0, dials: ['age', 'gender', 'jawline', 'expression'],
    default_min_cosine: 0.8, modes: [...identityMock.BLEND_MODES], curves: [...identityMock.CURVES],
    max_keyframes: identityMock.MAX_KEYFRAMES, default_bezier: identityMock.DEFAULT_BEZIER,
    default_privacy_cosine: identityMock.DEFAULT_PRIVACY_COSINE,
  });
  const identityResponse = (): IdentityBlendResponse => ({
    recipe: identityRecipe,
    active: identityMock.recipeActive(identityRecipe),
    limits: identityLimits(),
    directions: {
      available: ['jawline'],
      fitted_names: ['age', 'gender', 'jawline', 'expression'],
      heldout: {},
      corpus: {},
      fitted: '2026-09-26',
      dials: {
        jawline: { metric: 'r', score: 0.5, writable: true, render_verdict: 'monotone but weak', guard_reach_dial: 1.0 },
      },
    },
    diagnostics: identityMock.describeBlend(identityRecipe),
  });

  app.get('/api/identity/blend', (req, res) => {
    res.json(identityResponse());
  });

  app.post('/api/identity/blend', (req, res) => {
    identityRecipe = identityMock.sanitizeRecipe(req.body);
    res.json(identityResponse());
  });

  app.post('/api/identity/keyframes/evaluate', (req, res) => {
    const recipe = req.body?.recipe && typeof req.body.recipe === 'object' ? identityMock.sanitizeRecipe(req.body.recipe) : identityRecipe;
    if (!recipe.keyframes.length || recipe.components.length < 2) {
      res.status(400).json({ message: 'the recipe has no keyframes over 2 or more sources' });
      return;
    }
    const frames = Array.isArray(req.body?.frames) ? req.body.frames.map((f: any) => Math.trunc(Number(f))) : undefined;
    const samples = Number.isFinite(Number(req.body?.samples ?? 96)) ? Number(req.body?.samples ?? 96) : NaN;
    if ((frames && frames.some((f: number) => !Number.isFinite(f))) || !Number.isFinite(samples)) {
      res.status(400).json({ message: 'frames and samples must be integers' });
      return;
    }
    res.json(identityMock.evaluateKeyframes(recipe, frames, Math.max(2, Math.min(Math.trunc(samples), 512))));
  });

  app.post('/api/identity/export_fsz', (req, res) => {
    const recipe = req.body?.recipe && typeof req.body.recipe === 'object' ? identityMock.sanitizeRecipe(req.body.recipe) : identityRecipe;
    if (!recipe.components.length) {
      res.status(400).json({ message: 'nothing to export: add a loaded source to the blender' });
      return;
    }
    let name = String(req.body?.name || 'Blended identity').trim() || 'Blended identity';
    let n = 1;
    const base = name;
    while (morphSaved.includes(name)) { name = `${base} (${n})`; n += 1; }
    morphSaved.push(name);
    const frame = req.body?.frame_index == null ? null : Math.trunc(Number(req.body.frame_index));
    res.json({
      entries: [], dir: 'C:/mock/facesets', saved: name, mode: recipe.mode, frame_index: frame,
      keyframed: recipe.keyframes.length >= 2 && recipe.components.length >= 2,
      deidentified: recipe.deidentify.enabled && recipe.deidentify.references.length > 0,
    });
  });

  // ── TensorRT Cache Diagnostics & Pruning ────────────────────────────
  app.get('/api/trt_cache', (req, res) => {
    const snapshot: TrtCacheSnapshot = {
      root: 'models/trt_cache',
      provider_active: 'TensorrtExecutionProvider',
      active_namespace: 'fp16_RTX4070_trt10.4_ort1.19_c1a2b3c4d5e6f7a8',
      status: 'ready',
      active_engines: 4,
      total_mb: 842.5,
      stale_mb: 184.2,
      loose_mb: 42.0,
      loose_engines: 1,
      namespaces: [
        {
          name: 'fp16_RTX4070_trt10.4_ort1.19_c1a2b3c4d5e6f7a8',
          kind: 'active',
          size_mb: 616.3,
          engines: 4,
          modified: '2026-10-27 12:00',
        },
        {
          name: 'fp16_RTX4070_trt10.2_ort1.18_c8f7e6d5c4b3a210',
          kind: 'stale',
          size_mb: 184.2,
          engines: 3,
          modified: '2026-09-15 10:30',
        },
      ],
    };
    res.json(snapshot);
  });

  app.post('/api/trt_cache/clear', (req, res) => {
    res.json({ status: 'cleared', removed_mb: 184.2 });
  });

  // ── AutoTune Benchmarking ───────────────────────────────────────────
  let autotuneRunning = false;
  app.get('/api/autotune', (req, res) => {
    const snapshot: AutotuneSnapshot = {
      ready: true,
      reason: null,
      target: targetEntries[selectedTargetIndex]?.name || 'target_sample.mp4',
      available_frames: 240,
      progress: autotuneRunning ? { running: true, phase: 'screen', progress: 0.45, current_arm: 'cuda_b2' } : null,
      result: null,
      defaults: {
        screen_frames: 30,
        confirm_frames: 90,
        batches: [1, 2, 4],
        presets: ['p1', 'p4', 'p7'],
      },
    };
    res.json(snapshot);
  });

  app.post('/api/autotune/start', (req, res) => {
    autotuneRunning = true;
    res.json({
      status: 'started',
      baseline: 'cuda_b1',
      providers: ['CUDAExecutionProvider', 'TensorrtExecutionProvider'],
      threads: 12,
      available_frames: 240,
    });
  });

  app.post('/api/autotune/cancel', (req, res) => {
    autotuneRunning = false;
    res.json({ status: 'cancelling' });
  });

  app.post('/api/autotune/revert', (req, res) => {
    autotuneRunning = false;
    res.json({ status: 'reverted', restored: {} });
  });

  // ── Recognition Model Hot-Swap & Advice ─────────────────────────────
  app.get('/api/recognition/models', (req, res) => {
    res.json({
      models: [
        { key: 'default', display_name: 'InsightFace w600k (ArcFace)', dim: 512, description: 'Default face recognition backbone', downloaded: true },
        { key: 'adaface', display_name: 'AdaFace IR-101', dim: 512, description: 'Quality-adaptive margin loss backbone', downloaded: true },
        { key: 'facenet512', display_name: 'FaceNet-512', dim: 512, description: 'VGGFace2 trained Inception-ResNet', downloaded: false },
      ],
    });
  });

  app.get('/api/recognition/current', (req, res) => {
    const current: RecognitionCurrent = {
      selection: { model: 'default', provider: 'app' },
      advice: {
        tier: 'TIER_DESKTOP_RTX4070',
        label: 'Desktop RTX 4070 (12GB VRAM)',
        device_name: 'NVIDIA GeForce RTX 4070',
        vram_gb: 12.0,
        compute_capability: '8.9',
        architecture: 'Ada Lovelace',
        provider: 'tensorrt',
        strategy: 'TensorRT FP16 pooled engine execution',
        model_hint: null,
        reason: 'Optimal VRAM and compute capability for hardware acceleration',
      },
      providers: [
        { value: 'app', label: 'Same as the app (Follow App)', available: true },
        { value: 'cuda', label: 'CUDA', available: true },
        { value: 'tensorrt', label: 'TensorRT', available: true },
        { value: 'cpu', label: 'CPU', available: true },
      ],
      active: {
        model_name: 'w600k',
        provider: 'TensorrtExecutionProvider',
        degraded: false,
        active_providers: ['TensorrtExecutionProvider'],
      },
      scope: 'Used by the embedding API and IdentityBank.',
    };
    res.json(current);
  });

  app.post('/api/recognition/set', (req, res) => {
    const model = req.body?.model_name || 'default';
    const provider = req.body?.provider || 'app';
    res.json({
      model,
      provider,
      changed: true,
      reinitialized: true,
      downloaded: true,
      degraded: false,
      message: `Using ${model} on ${provider}.`,
      scope: 'Used by the embedding API and IdentityBank.',
    });
  });

  // ── UltraMax Enhancer REST Controls ─────────────────────────────────
  let ultramaxParams: {
    skin_texture_strength: number;
    eye_clarity: number;
    teeth_detail_weight: number;
    lip_detail_weight: number;
    blend_ratio: number;
    batch_size: number;
    precision_mode: string;
    provider: string;
    restore_original_mouth: boolean;
    mouth_open_threshold: number;
    ultramax_texture_detail?: number;
    ultramax_grain_match?: number;
    ultramax_local_color?: boolean;
    ultramax_eye_protect?: number;
  } = {
    skin_texture_strength: 1.0,
    eye_clarity: 1.0,
    teeth_detail_weight: 0.5,
    lip_detail_weight: 0.5,
    blend_ratio: 0.75,
    batch_size: 1,
    precision_mode: 'hybrid_fp16_fp32',
    provider: 'tensorrt',
    restore_original_mouth: false,
    mouth_open_threshold: 0.35,
    ultramax_texture_detail: 0.42,
    ultramax_grain_match: 0.30,
    ultramax_local_color: true,
    ultramax_eye_protect: 0.65,
  };

  app.get('/api/enhancer/ultramax/settings', (req, res) => {
    res.json(ultramaxParams);
  });

  app.post('/api/enhancer/ultramax/settings', (req, res) => {
    ultramaxParams = { ...ultramaxParams, ...req.body };
    res.json(ultramaxParams);
  });

  app.get('/api/enhancer/ultramax/status', (req, res) => {
    res.json({
      compiling: false,
      progress: 1.0,
      stage: 'ready',
      status: 'ready',
      message: 'UltraMax TensorRT engine active and ready.',
      compilation_time_s: 14.2,
      engine_path: 'models/trt_cache/ultramax_fp16.engine',
    });
  });

  app.post('/api/enhancer/ultramax/compile', (req, res) => {
    res.json({
      compiling: false,
      progress: 1.0,
      stage: 'ready',
      status: 'ready',
      message: 'Compilation complete.',
    });
  });

  app.get('/api/enhancer/ultramax/telemetry', (req, res) => {
    res.json({
      event: 'telemetry',
      timestamp: Date.now() / 1000,
      instantaneous_fps: 28.4,
      average_fps: 27.9,
      fps_now: 28.4,
      fps: 27.9,
      cpu_load_percentage: 22.4,
      system_ram_mb: 4820,
      system_ram_total_mb: 32500,
      system_ram_allocation: 4820,
      gpu_vram_used_mb: 3150,
      gpu_vram_total_mb: 12288,
      gpu_vram_usage: 3150,
      active_execution_provider: 'tensorrt',
      active_provider: 'tensorrt',
      pipeline_queue_depths: {
        decode: 2,
        preprocess: 2,
        detect_track: 2,
        swap: 1,
        enhance: 1,
        composite: 2,
        encode: 1,
      },
      compilation: {
        compiling: false,
        progress: 1.0,
        stage: 'ready',
        status: 'ready',
        message: 'Engine ready',
      },
      settings: ultramaxParams,
    });
  });

  // ── Segments & Keyframe Overrides ───────────────────────────────────
  let storedSegments: SegmentStatus[] = [];
  let storedKeyframes: KeyframeOverride[] = [];

  app.get('/api/segments', (req, res) => {
    res.json({ segments: storedSegments, count: storedSegments.length });
  });

  app.post('/api/segments', (req, res) => {
    if (Array.isArray(req.body?.segments)) {
      storedSegments = req.body.segments;
    } else if (req.body?.id) {
      storedSegments.push(req.body);
    }
    res.json({ ok: true, segments: storedSegments, count: storedSegments.length });
  });

  app.get('/api/keyframes', (req, res) => {
    res.json({ keyframes: storedKeyframes, count: storedKeyframes.length });
  });

  // ── Stage 22: NLE Interchange & Cryptographic Provenance ──────────
  app.post('/api/timeline/catalog', (req, res) => {
    const { video_path: _video_path, fps: _fps = 30 } = req.body || {};
    res.json({
      status: 'ok',
      ranges: [
        { frame_in: 0, frame_out: 150, duration_frames: 150, tc_in: '00:00:00:00', tc_out: '00:00:05:00', speaker_cluster_id: 'person_1' },
        { frame_in: 250, frame_out: 400, duration_frames: 150, tc_in: '00:00:08:10', tc_out: '00:00:13:10', speaker_cluster_id: 'person_2' }
      ],
      total_ranges: 2
    });
  });

  app.post('/api/timeline/export_edl', (req, res) => {
    const doc = req.body?.document || req.body || {};
    const title = (doc.name || 'ROOP_TIMELINE').replace(/\s+/g, '_');
    const edl = `TITLE: ${title}\nFCM: NON-DROP FRAME\n\n001  AX       V     C        00:00:00:00 00:01:00:00 00:00:00:00 00:01:00:00\n* FROM CLIP NAME: source.mp4\n* TRACK: V1\n\n002  SWAP     V     C        00:00:05:00 00:00:15:00 00:00:05:00 00:00:15:00\n* FROM CLIP NAME: face_swap_v2.mov\n* TRACK: V2\n* SPEAKER: person_1\n`;
    res.json({ status: 'ok', edl, filename: `${title}.edl` });
  });

  app.post('/api/timeline/export_otio', (req, res) => {
    const doc = req.body?.document || req.body || {};
    const title = (doc.name || 'ROOP_TIMELINE').replace(/\s+/g, '_');
    const otio = JSON.stringify({
      OTIO_SCHEMA: 'Timeline.1',
      name: title,
      tracks: { OTIO_SCHEMA: 'Stack.1', children: [] }
    });
    res.json({ status: 'ok', otio, filename: `${title}.otio` });
  });

  app.post('/api/timeline/import_edl', (req, res) => {
    res.json({
      status: 'ok',
      cuts: [
        { event: 1, reel: 'AX', track: 'V1', frame_in: 0, frame_out: 1800, duration_frames: 1800, tc_in: '00:00:00:00', tc_out: '00:01:00:00' },
        { event: 2, reel: 'SWAP', track: 'V2', frame_in: 150, frame_out: 450, duration_frames: 300, tc_in: '00:00:05:00', tc_out: '00:00:15:00', speaker_cluster_id: 'person_1' }
      ],
      count: 2
    });
  });

  app.post('/api/timeline/import_otio', (req, res) => {
    res.json({
      status: 'ok',
      cuts: [
        { name: 'FaceSwap_1', track: 'V2_FaceSwap', frame_in: 150, frame_out: 450, duration_frames: 300, tc_in: '00:00:05:00', tc_out: '00:00:15:00', speaker_cluster_id: 'person_1' }
      ],
      count: 1
    });
  });

  app.post('/api/provenance/verify', (req, res) => {
    res.json({
      status: 'ok',
      verified: true,
      manifest: {
        schema: 'roop.provenance.v1',
        generator: 'Roop Ultimate',
        version: '2.1.0',
        timestamp: new Date().toISOString(),
        synthetic_media_disclosure: 'AI-generated synthetic media produced with Roop Ultimate.',
        stage14_receipt_hash: 'mock_receipt_hash_7749',
        payload_sha256: 'mock_payload_hash_1234',
        signer_id: 'roop_local_hmac_sha256',
        signature: 'mock_sig_abcd'
      },
      reason: 'Valid cryptographic provenance'
    });
  });

  app.get('/api/provenance/receipt', (req, res) => {
    res.json({
      status: 'ok',
      schema: 'roop.provenance.v1',
      receipt_hash: 'mock_receipt_hash_7749',
      disclosure: 'AI-generated synthetic media produced with Roop Ultimate.',
      enabled: true,
      watermark_enabled: false
    });
  });

  app.post('/api/keyframes', (req, res) => {
    if (Array.isArray(req.body?.keyframes)) {
      storedKeyframes = req.body.keyframes;
    } else if (req.body?.frame !== undefined) {
      storedKeyframes.push(req.body);
    }
    res.json({ ok: true, keyframes: storedKeyframes, count: storedKeyframes.length });
  });

  // Fallback for any unhandled /api/* endpoints so they never fall through to Vite SPA
  app.all('/api/*', (req, res) => {
    res.status(404).json({ error: 'Endpoint not found', path: req.path });
  });

  // ── Vite middleware (Dev) OR Static files (Prod) ────────────────────
  if (process.env.NODE_ENV !== 'production') {
    const vite = await createViteServer({
      configFile: path.join(UI_ROOT, 'vite.config.js'),
      root: UI_ROOT,
      server: { middlewareMode: true, proxy: {} },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.join(UI_ROOT, 'dist');
    app.use(express.static(distPath));
    app.get('*all', (req, res) => {
      res.sendFile(path.join(distPath, 'index.html'));
    });
  }

  server.listen(PORT, '0.0.0.0', () => {
    console.log([
      '',
      '==========================================================',
      '  ROOP ULTIMATE  --  MOCK API SERVER  (not the real backend)',
      '  Swaps are simulated, telemetry is invented, previews are SVG.',
      '  The real backend is app/api.py (python run.py).',
      `  Listening on http://0.0.0.0:${PORT}  (PORT env var)`,
      '  Every response carries X-Mock-Server: true; /api/meta has mock: true.',
      '==========================================================',
      '',
    ].join('\n'));
  });
}

startServer().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
