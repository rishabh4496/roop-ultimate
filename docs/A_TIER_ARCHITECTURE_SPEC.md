# Roop Ultimate — A-Tier Target Architecture & Data Contracts Specification

**Status:** Stage 0 Architecture Specification (Design & Contract Freeze)  
**Target Hardware Profiles:**
- **Main (RTX 4070 Desktop, 12 GB VRAM, 32 GB RAM):** `perf_trt_pool=2`, `perf_detmask_pool=2`, `perf_detector_pool=2`, `ROOP_THREADS=20`, surgical Mixed/FP16 TensorRT with FP32 safety locks, ~9.07 GB active VRAM ceiling (~3.0 GB headroom), `hard_cap=4096 MB` parallel stabilization.
- **Secondary (RTX 3060 Laptop, 6 GB VRAM, 16 GB RAM):** Single-context `0/0` pools + GPU guard lock (TensorRT not admitted, CUDA/ORT EP), `rss_budget_mb <= 2500`, `hard_cap=1536 MB`, preserving tuned look settings.

---

## 1. Reference Pattern Extraction & Mapping

### 1.1 Local `roop_3d` & Existing In-Repo 3D / Pose Modules
On-disk inspection confirms `roop_3d/` currently contains **only** the Stage 00 audit scaffold (`roop_3d/audit/inventory.md`, `local_models_discovered.json`, `model_and_license_register.csv`, `protected_paths.json`, `risks.md`, `verify_isolation.py`) and an empty stub `roop_3d/models/__init__.py`. The actual operational 3D pose-projection and multi-angle identity-locking modules live inside `app/roop/` and `face_engine/`:

| Capability | Existing In-Repo Module & Symbols | Reusable Pattern for Unified Architecture |
|---|---|---|
| **3D EPnP Pose & Geometry** | `app/roop/face_3d_recon.py` (`_REF3D_68`, `estimate_pose`, `decompose_yaw_pitch`, `_safe_affine_warp`, `pose_warp_plan`, `warp_source_to_pose`, `Face3DRecon`); `app/roop/head_pose.py`; `app/roop/face_util.py` (`solve_pose_5pt`, `solve_pose_jaw_5pt`) | 68-pt `cv2.solvePnP` Euler decomposition `(yaw, pitch, roll)` feeding pose-bin lookup and optional geometric warp hints for image-source swappers and piecewise fallbacks. |
| **Pose-Aware Source Scoring** | `app/roop/pose_source_selector.py` (`PoseEstimate`, `estimate_target_pose`, `expression_from_landmarks`, `score_source_entry`, `select_pose_aware_source`, `SourceSelection`) | Joint scoring over `(yaw, pitch, roll)` angular proximity, facial proportion ratios, lighting distance, and expression matching. |
| **Multi-Angle Identity Bank** | `app/roop/FaceSet.py` (`FaceSet`, `pose_bins`, `get_pose_matched_embedding`, `reference_embedding_for_pose`, `canonical_poses`, `_nearest_pose_index`); `app/roop/faceset_v2.py` (`POSE_BINS`, `POSE_MATRIX_YAW_EDGES`, `POSE_MATRIX_PITCH_EDGES`, `slerp_vectors`, `validate_metadata`); `app/roop/faceset_manager.py` | V2 `.fsz` archive format (`3x3` yaw/pitch bins, top-3 inverse-distance SLERP spherical blending, Laplacian sharpness floor `100.0`, outlier cosine floor `0.60`, `225 deg^2` hysteresis). *Fix required:* wire `faceset_manager.py` into live `ProcessMgr` render (`"Nothing here has a render consumer yet"` at `faceset_manager.py:24-25`). |
| **Pose Pre-Flight LUT** | `app/roop/stage0_preflight.py` (`SourceIdentityTable`, `freeze_for`, `ROLL_EDGES`) | Pre-computes `3 x 3 x 3` `(yaw, pitch, roll)` lookup table once before frame 0 for zero-overhead per-face identity conditioning. |
| **Zero-Copy & Stream Tracker** | `face_engine/core/zero_copy_engine.py` (`ZeroCopyExecutionEngine`), `face_engine/pipeline/tracker.py` (`RobustByteTracker`, `LucasKanadeTracker`), `face_engine/pipeline/hybrid_masker.py` (`HybridVideoMasker`), `face_engine/pipeline/aligner.py` (`profile_guarded_similarity_cuda`) | Direct CUDA-pointer ORT IOBinding, ByteTrack two-stage IoU/Hungarian association + Kalman XYAH + EMA landmarks, CUDA-graphed LK flow. |

### 1.2 External Industry Reference Patterns (Clean-Room Mapping)

1. **VisoMaster Patterns:**
   - *Multi-detector consensus:* Primary high-recall detector (`retinaface_r50` / `scrfd`) supplemented asynchronously on partial-miss or rotated frames by secondary detector family (`yoloface` / `yunet`) using coordinate-space NMS (`IoU >= 0.45`) with canonical track-mean re-embedding rather than raw re-detection resolution drift.
   - *Dense + 5-pt Dual Alignment:* Canonical 5-pt SimilarityTransform for standard ArcFace/HyperSwap inference (`< 42°` yaw) paired with dense 106/203/478-pt eye-cheek-jawline contour extraction for boundary mattes, occlusion hulls, and profile piecewise warps.
   - *Layered Mask Taxonomy:* Strict separation of face interior mask (`XSeg`), semantic accessory/hair/glasses parser (`BiSeNet`), teeth/mouth aperture protect mask, eye/sclera/iris protect mask, and dynamic hand/mic occluder mask inside one immutable `MaskBundle`.
   - *MKL / HM-MVGD-CFG Color Transfer:* Skin-masked Monge-Kantorovich Linear (`MKL`) + histogram-matched mean-variance Gaussian distribution transfer computed strictly over non-occluded skin pixels.

2. **HiFace & REALY Patterns:**
   - *3D Pose / Expression / Lighting Disentanglement:* Separate identity vector lookup (conditioned on head yaw/pitch pose bin) from high-frequency skin micro-detail (`identity_detail` V2 static pores/moles) and target-driven expression folds (nasolabial/crow's feet/brow wrinkles).
   - *Region-Wise Profile Preservation:* Prevent foreground/nose/cheek/jawline shearing at `45–90°` yaw by weighting silhouette blending smoothly across facial visibility confidence and using Delaunay piecewise affine refinement on high-yaw plates.

3. **SocAIty/face2face & BoraPolat/Face-Swap-App Patterns:**
   - *Spherical Centroid + Pose-Bucketed Source Fusion:* Never rely on naive arithmetic averages across wildly mismatched angles; maintain per-pose-bucket normalized centroids and interpolate cleanly on the unit hypersphere (`SLERP`) with tangent-plane bias guards.
   - *Persistent Multi-Face Assignment:* Maintain contiguous integer `track_id`s across shots via Hungarian bipartite matching (`cost = w_iou * (1 - IoU) + w_emb * cos_dist`) with explicit lock-on (`hold_threshold` vs `acquire_threshold`) hysteresis.

4. **Faceswap & DeepFaceLab (DFL) Patterns:**
   - *Distance-Transform Feather Curves:* Exact Euclidean distance transform (`cv2.DIST_L2`) inward/outward falloff curves (`sigmoid` / smoothstep LUT) rather than naive erosion + wide Gaussian blur, eliminating curvature pinch and edge haloes.
   - *Laplacian Pyramid Multi-Band Blending:* 3-to-4 level pyramid decomposing low-frequency ambient illumination (partially adapted to target plate) separately from high-frequency identity pores/features (preserved from swap/restorer).
   - *Spatially & Spectrally Correlated Film Grain & Flow-Aligned Motion Blur:* Deterministic seeded grain matching plate noise variance across Y/Cb/Cr sub-bands *after* final paste-back scale, plus temporal optical-flow directional blur convolution only when plate flow magnitude exceeds sharpness threshold.

---

## 2. Authoritative Python Data Contracts (`Pydantic v2` / `Dataclass` Frozen Interfaces)

All Stage 1–7 refactors shall exchange structured data through the following explicit contracts (avoiding ad-hoc nested dicts and raw frame/crop coordinate confusion).

```python
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Literal, Optional, Tuple
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator


class OcclusionState(str, Enum):
    VISIBLE = "visible"
    PARTIAL_OCCLUSION = "partial_occlusion"
    COASTING = "coasting"
    LOST = "lost"


class CoordinateSpace(str, Enum):
    FULL_FRAME = "full_frame"
    ALIGNED_CROP = "aligned_crop"


@dataclass(slots=True)
class TrackedFaceState:
    """Persistent frame-to-frame face state owning geometry, lifecycle, and lock confidence."""
    track_id: int
    frame_idx: int
    shot_id: int

    # Full-frame pixel coordinates (smoothed when stabilize_face / temporal_mode active)
    smoothed_bbox: np.ndarray                 # shape (4,), float32 [x1, y1, x2, y2]
    smoothed_kps_5: np.ndarray                # shape (5, 2), float32
    smoothed_kps_68_or_203: Optional[np.ndarray]  # shape (68, 2|3) or (106|203, 2), float32
    yaw_pitch_roll: Tuple[float, float, float]    # degrees (+yaw right, +pitch up, +roll cw)

    # Identity & locking state
    embedding_ema: np.ndarray                 # shape (512,), L2-normalized float32 (w600k/AdaFace consistent metric)
    adaface_embedding_ema: Optional[np.ndarray] = None
    assigned_source_index: Optional[int] = None
    lock_confidence: float = 0.0              # [0.0, 1.0] hysteresis lock confidence
    cos_dist_to_assigned: float = 1.0         # current distance in [0.0, 2.0]

    # Lifecycle & blending controls
    occlusion_state: OcclusionState = OcclusionState.VISIBLE
    occluded_frames: int = 0                  # consecutive frames without raw detection (coasting/bridged)
    swap_weight: float = 1.0                  # [0.0, 1.0] smooth ramp-out during extended coasting/borderline profile
    emb_contam_score: float = 0.0             # [0.0, 1.0] neighbour bbox contamination overlap
    det_score: float = 0.0
    is_synthetic: bool = False                # True when flow-bridged, Hermite-interpolated, or Kalman-coasted
    applied_rotation_action: Optional[str] = None  # non-None when autorotated in process_face (gates crop stabilizers)


@dataclass(slots=True)
class PoseBucketEntry:
    """Single source observation stored in canonical pose coordinates."""
    yaw_bin: int                              # 0: left, 1: center, 2: right
    pitch_bin: int                            # 0: down, 1: level, 2: up
    roll_bin: int                             # 0: ccw, 1: level, 2: cw
    yaw_deg: float
    pitch_deg: float
    roll_deg: float
    embedding: np.ndarray                     # shape (512,), L2-normalized float32
    adaface_embedding: Optional[np.ndarray]
    quality_score: float                      # composite sharpness (Laplacian >= 100.0) & det_score
    crop_bgr: Optional[np.ndarray] = None     # aligned 256/512 still for image-source swappers / 3D pose warp
    dermal_detail_residual: Optional[np.ndarray] = None  # high-pass V2 static identity skin map


@dataclass(slots=True)
class SourceIdentityBank:
    """Multi-angle source identity container backed by .fsz V2 or multi-still input."""
    source_id: str
    format_version: int                       # 1 = legacy centroid only; 2 = pose-indexed .fsz V2
    canonical_model_id: str                   # embedder model id (e.g., 'w600k_r50') to prevent cross-model drift
    mean_embedding: np.ndarray                # shape (512,), quality-weighted unit centroid
    entries: List[PoseBucketEntry] = field(default_factory=list)
    pose_lut: Dict[Tuple[int, int, int], np.ndarray] = field(default_factory=dict)  # Stage 0 3x3x3 frozen vectors
    mean_adaface_embedding: Optional[np.ndarray] = None
    max_per_bin: int = 6
    slerp_top_k: int = 3
    min_identity_cosine: float = 0.60         # outlier rejection gate (faceset_v2.DEFAULT_MIN_IDENTITY_COSINE)
    laplacian_floor: float = 100.0

    def pose_matched_embedding(self, yaw: float, pitch: float, roll: float = 0.0) -> np.ndarray:
        """Return spherical top-k inverse-distance weighted SLERP embedding for target pose."""
        if not self.entries:
            return self.mean_embedding
        key = (
            0 if yaw < -25.0 else (2 if yaw > 25.0 else 1),
            0 if pitch < -15.0 else (2 if pitch > 15.0 else 1),
            0 if roll < -15.0 else (2 if roll > 15.0 else 1),
        )
        if key in self.pose_lut:
            return self.pose_lut[key]
        # Top-k angular inverse-distance spherical blend handled by faceset_v2.slerp_vectors
        return self.mean_embedding


@dataclass(slots=True)
class MaskBundle:
    """Strictly coordinate-scoped compositing mattes emitted in aligned_crop space [0.0, 1.0].

    Convention: Inside MaskBundle, ALL component masks use semantic foreground weight
    [0.0 = keep original target plate, 1.0 = apply swapped/restored pixel],
    resolving the XSeg-inverted vs BiSeNet-keep sign ambiguities in one canonical representation.
    """
    space: CoordinateSpace                  # Must equal CoordinateSpace.ALIGNED_CROP before Stabilizer/Blend
    crop_size: Tuple[int, int]                # (H, W) of aligned crop
    affine_M: np.ndarray                      # shape (2, 3), float32 frame -> crop matrix used to register masks
    track_id: Optional[int]

    xseg_mask: Optional[np.ndarray]           # float32 (H, W) [0..1] face-visibility (already inverted cleanly)
    parser_mask: Optional[np.ndarray]         # float32 (H, W) [0..1] BiSeNet semantic face interior minus hair/hat/cloth/glasses
    mouth_mask: Optional[np.ndarray]          # float32 (H, W) [0..1] inner mouth/teeth protection (1.0 = protect plate)
    eye_mask: Optional[np.ndarray]            # float32 (H, W) [0..1] sclera/iris protection aligned with head roll
    occlusion_mask: Optional[np.ndarray]      # float32 (H, W) [0..1] foreground occluder (hand/mic/hair; 1.0 = protect plate)
    manual_roto_delta: Optional[np.ndarray]   # float32 (H, W) [-1..+1] signed user paint/erase canvas override
    final_alpha: np.ndarray                   # float32 (H, W) [0..1] combined, stabilized, distance-feathered matte


class SwapPipelineConfig(BaseModel):
    """Unified, validated A-Tier configuration contract governing Phases 1-7."""
    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    # 1. Detection & Multi-Scale Consensus
    detector_engine: Literal[
        "scrfd", "retinaface", "retinaface_r50", "retinaface_r50_gpu", "yoloface", "yunet"
    ] = "retinaface_r50"
    fallback_detector_engine: Optional[Literal["scrfd", "yoloface", "yunet"]] = "yoloface"
    detector_threshold: float = Field(0.50, ge=0.15, le=0.90)
    detector_nms: float = Field(0.40, ge=0.20, le=0.70)
    allow_closeup_downscale_rescue: bool = True   # permits det_size=320 even on fixed-640 models via resized wrapper
    lm68_probe_interval: int = Field(4, ge=1, le=24)  # reduced from 12 to catch inverted faces quickly

    # 2. Tracking, Hysteresis & Smoothing
    temporal_detection: bool = True
    track_acquire_cos_dist: float = Field(0.75, ge=0.20, le=1.20)
    track_hold_cos_dist: float = Field(0.95, ge=0.30, le=1.40)
    track_veto_cos_dist: float = Field(1.05, ge=0.40, le=1.50)  # must remain >= track_acquire + margin (fixes double jeopardy)
    max_coast_frames: int = Field(15, ge=0, le=45)
    stabilize_landmarks: bool = True
    stabilize_method: Literal["one_euro", "coupled", "zero_phase", "kalman"] = "one_euro"
    one_euro_min_cutoff: float = Field(0.05, ge=0.005, le=2.0)
    one_euro_beta: float = Field(0.02, ge=0.0, le=1.0)
    piecewise_profile_yaw_deg: float = Field(42.0, ge=25.0, le=75.0)  # MediaPipe+Delaunay trigger yaw

    # 3. Swapper & Restorers
    swap_model: str = "realswap"
    enable_dfm_loader: bool = True
    enhancer_name: Literal[
        "None", "GPEN 256", "GPEN 512", "GPEN 256 Pro", "GPEN Realistic",
        "RestoreUltra", "RestoreFormer++", "CodeFormer", "GFPGAN", "UltraMax"
    ] = "GPEN 256"
    dual_restorer_mode: Literal["off", "identity_plus_micro_clarity"] = "off"
    dual_restorer_clarity_weight: float = Field(0.25, ge=0.0, le=0.75)
    auto_bypass_restorer_native_swap: bool = False
    expression_restore_strength: float = Field(0.35, ge=0.0, le=1.0)
    expression_gaze_follow: float = Field(0.50, ge=0.0, le=1.0)
    expression_blink_sync: bool = True
    hf_wrinkle_preserve_strength: float = Field(0.30, ge=0.0, le=1.0)

    # 4. Masking, Color & Compositing
    mask_engine: Literal["RealityUX", "DFL XSeg", "XSeg 3", "Clip2Seg", "FastSAM", "MobileSAM"] = "RealityUX"
    enable_xseg_occlusion: bool = True
    mask_edge_mode: Literal["distance", "gaussian"] = "distance"
    mask_flow_warp: bool = True
    multiband_laplacian_levels: int = Field(3, ge=1, le=5)
    color_transfer_mode: Literal["mkl_masked", "lct_masked", "rct_masked", "idt_masked", "none"] = "mkl_masked"
    light_harmonizer: bool = True
    grain_match_seed: int = 1337
    grain_match_strength: float = Field(1.0, ge=0.0, le=2.0)
    motion_blur_optical_flow: bool = True

    # 5. Distributed GOP & Chunking
    distributed_overlap_pre_roll_frames: int = Field(12, ge=0, le=32)
    distributed_overlap_post_roll_frames: int = Field(12, ge=0, le=32)

    @model_validator(mode="after")
    def _validate_hysteresis_and_veto(self) -> "SwapPipelineConfig":
        if self.track_hold_cos_dist < self.track_acquire_cos_dist:
            raise ValueError("track_hold_cos_dist must be >= track_acquire_cos_dist for hysteresis stability")
        if self.track_veto_cos_dist < self.track_acquire_cos_dist:
            raise ValueError("track_veto_cos_dist must not be tighter than track_acquire_cos_dist")
        return self


class ModelPrecisionTier(str, Enum):
    FP32_LOCKED = "fp32"
    SURGICAL_MIXED_FP16 = "mixed"
    FP16_SAFE = "fp16"


class VRAMBudgetPlan(BaseModel):
    """Strict hardware-tiered VRAM/RAM admission plan respecting 4070 12GB and 3060 6GB gates."""
    model_config = ConfigDict(extra="forbid")

    profile_name: Literal["rtx_4070_desktop", "rtx_3060_laptop", "cpu_fallback"]
    total_vram_mb: int
    hard_vram_ceiling_mb: int                 # e.g., 9280 MB for 12GB 4070 (leaving >= 3000 MB free headroom)
    safety_headroom_mb: int = 3072
    rss_ceiling_mb: Optional[float] = None    # e.g., 2500.0 MB strict target on 3060 laptop
    stab_chunk_hard_cap_mb: int               # 4096 MB (4070) | 1536 MB (3060)

    # Pool concurrency widths
    tensorrt_enabled: bool
    trt_pool_size: int = Field(ge=0, le=4)
    detector_pool_size: int = Field(ge=0, le=4)
    detmask_pool_size: int = Field(ge=0, le=4)
    max_worker_threads: int = Field(ge=1, le=32)
    allow_multi_gpu_distributed: bool = True

    # Surgical precision policy locks (PRECISION_POLICY.md)
    model_precisions: Dict[str, ModelPrecisionTier] = Field(default_factory=lambda: {
        "xseg": ModelPrecisionTier.FP32_LOCKED,
        "2d106det": ModelPrecisionTier.FP32_LOCKED,
        "1k3d68": ModelPrecisionTier.FP32_LOCKED,
        "gpen_bfr_256": ModelPrecisionTier.FP32_LOCKED,
        "gpen_1024": ModelPrecisionTier.FP32_LOCKED,
        "gpen_2048": ModelPrecisionTier.FP32_LOCKED,
        "gfpgan_v1.4": ModelPrecisionTier.FP32_LOCKED,
        "hyperswap": ModelPrecisionTier.SURGICAL_MIXED_FP16,
        "inswapper_128": ModelPrecisionTier.SURGICAL_MIXED_FP16,
        "restoreformer_pp": ModelPrecisionTier.SURGICAL_MIXED_FP16,
        "codeformer": ModelPrecisionTier.SURGICAL_MIXED_FP16,
        "retinaface_r50": ModelPrecisionTier.SURGICAL_MIXED_FP16,
    })

    @model_validator(mode="after")
    def _enforce_ceiling(self) -> "VRAMBudgetPlan":
        if self.profile_name == "rtx_4070_desktop" and self.hard_vram_ceiling_mb > (self.total_vram_mb - 2800):
            raise ValueError("12GB desktop profile must preserve >= 2.8-3.0 GB unfragmented VRAM headroom")
        if self.profile_name == "rtx_3060_laptop":
            if self.tensorrt_enabled or self.trt_pool_size > 0 or self.detmask_pool_size > 0:
                raise ValueError("RTX 3060 6GB profile forbids TRT admission and concurrent model pools")
        return self
```

---

## 3. Clean-Room Integration Specifications (Addendum Subsystems)

### 3.1 LivePortrait Expression Restorer + Dual Restorer Pipeline
- **Problem Solved:** Previously, attempting dual restoration via parallel `CodeFormer` + `GPEN-512` frequency splitting (`_init_detail_stream` in `Enhance_UltraMax.py:81-101`) cost `3.1x` GPU time and yielded softer blends, while `Enhance_RestoreUltra` unconditionally stacked `apply_restore_ultra_profile` over bypassed `RestoreFormer++` crops and `UltraMaxCudaSlot` ran `nan_to_num` before non-finite guards.
- **Clean-Room Spec:**
  1. **Unified Single-Decision Bypass & Ordering:** Enforce `should_bypass_restorer` inside every restorer (`Enhance_UltraMax`, `Enhance_GPEN*`, `Enhance_GFPGAN`, `Enhance_RestoreUltra`) before `Run()`, preventing double-clarity stacking on bypassed crops.
  2. **Optional Sequential Dual Restorer (`identity_plus_micro_clarity`):** On `RTX 4070 12GB` only (auto-gated off on `<= 7 GB`), Stage A runs structural face restoration (`CodeFormer` or `GPEN 256`), followed directly by Stage B's lightweight **GPU high-pass micro-clarity & eye/pore refinement pass** (`RestoreUltra` clarity kernel, zero second heavy GAN forward pass) modulated by `dual_restorer_clarity_weight` (`0.25`) — achieving sharp pore fidelity in `~1.08x` time instead of `3.1x`.
  3. **Post-Restorer LivePortrait Hook:** Retain `Expression_LivePortrait` (`warping_spade.onnx` with `gridsample5d` INT32 `GatherND` lowering and `ReduceMean/Pow/Sqrt/Div` FP32 wrapping) **after** restoration & HF temporal stabilization (`ProcessMgr.py:7238-7271`), reading `restorer.prepare(enhanced_crop, aligned_target_plate, blink_sync)`. Ensure both `applied_rotation_action is None` checks and `nan_to_num` strictly follow `~torch.isfinite(tensor).any()` abort-to-unrestored checks so FP16 corruption can never emit grey `127.5` faces.

### 3.2 HiFace-Inspired Static vs. Dynamic Wrinkle Preservation
- **Problem Solved:** Current `apply_detail_transfer` (`procmgr_color.py:287-329`) and `ultramax_realism.py:468-515` suppress all strong Sobel gradients (`skin_gate` / `smooth_skin_gate`), erasing dynamic target expression folds (crow's feet during smiles, brow furrows, nasolabial creases), whereas `identity_detail` only runs on V2 facesets and defaults `0.0`.
- **Clean-Room Spec:**
  1. **Spatial Region & Landmark Partition:** Using crop-mapped `landmark_2d_106` / `landmark_3d_68` (never raw full-frame coordinates), construct anatomical soft weights `W_expr_zones` for **(a)** periorbital crow's feet, **(b)** glabella/forehead horizontal crease band, and **(c)** nasolabial fold arcs, explicitly zeroing iris, sclera, lips, and nostrils.
  2. **Orthogonal Frequency Split (`YCbCr` Luma Channel `L`):**
     - **Low Band (`sigma = 6.0`):** handled exclusively by MKL skin-masked color & SH light harmonization.
     - **Mid-Band Dynamic Creases (`DoG(sigma=1.2) - DoG(sigma=4.0)`):** compute frame-to-neutral expression delta (`plate_mid_L - swap_mid_L`) masked by `W_expr_zones` and attenuated smoothly near edges so identity bone contour is not overwritten (`strength = hf_wrinkle_preserve_strength`, default `0.30`).
     - **Static Persistent Detail (`> 0.18 cyc/px`):** read V2 `.fsz` `dermal_detail_residual` modulated by target lighting gain inside cheek/bridge zones (zeroing where `W_expr_zones` drives deep transient folds), keeping source moles/scars without blurring dynamic expressions.

### 3.3 MediaPipe + Delaunay Piecewise Warp Fallback
- **Problem Solved:** Rigid 5-pt `SimilarityTransform` (`estimate_norm`) aligns eyes/nose cleanly below `42°` yaw, while legacy `face_analyser.py` profile ear/nose/chin template heuristics previously caused doubled facial features on `b1.mp4`.
- **Clean-Room Spec:**
  1. **Conditioned Activation:** Triggered only when `|yaw| >= config.piecewise_profile_yaw_deg (42.0°)` or high-pitch/jaw articulation skew exceeds affine residual threshold (`reproj_err > 4.5 px`), cleanly inside the **already-cropped padded swap ROI** (not replacing the initial 5-pt swapper input tensor!).
  2. **Fixed-Topology Canonical Mesh:** Run MediaPipe FaceMesh (468/478-pt dense landmarks, bundled locally offline with zero network calls) on both the aligned target plate crop and the restored/swapped crop. Compute the 2D Delaunay triangulation **once on the canonical mean face template + 16 fixed crop-border anchors** (corners, edge midpoints, quarter points) so triangle topology cannot flip frame-to-frame.
  3. **Seamless Piecewise Affine Blending:** Clamp target mesh vertices safely within crop bounds with minimum triangle area guard (`area >= 4.0 px^2` to avoid degenerate slivers on occluded ear/far cheek), warp each swapped triangle via `cv2.warpAffine(..., INTER_LINEAR)` to the target mesh positions, and composite using a cosine falloff border mask so profile jawlines, chins, and nose bridges conform tightly to target head silhouettes with zero doubled inner features.

### 3.4 `.dfm` (DeepFaceLive ONNX) Model Loading
- **Clean-Room Spec:** Implement an offline ONNX-only `.dfm` adapter module (`roop/processors/frame/dfm_swapper.py` or equivalent under `FaceSwapInsightFace`) using standard `onnxruntime` / ONNX protobuf inspection (no external `.dfm` codebase imports, conforming to `TestNoUpstreamCoupling`):
  1. **Header & Signature Discovery:** Load `models/dfm/<name>.dfm` as an ONNX graph via `session_pool` / `create_strictly_accelerated_session`, inspecting input names (`in_face: float32 [1, H, W, 3]` or `[1, 3, H, W]`, optional `morph_value: float32 [1, 1]`) and outputs (`out_face`, `out_face_mask` `[0..1]`, `out_celeb_face`, `out_celeb_face_mask`).
  2. **MaskBundle Integration:** Export `out_celeb_face_mask * out_face_mask` directly into `MaskBundle` via `take_masks()`, intersecting safely with `Mask_RealityUX` / `occlusion_mask` without requiring separate XSeg inference when a user selects native DFM masking.
  3. **Precision & Canary Policy:** Register `.dfm` models in `ModelRegistry` alongside `hyperswap`/`realswap`; subject every TRT build to `PRECISION_POLICY.md` surgical FP32 wrapping of `ReduceMean/Pow/Sqrt/Div` variance ops and `swap_canary` SSIM >= `0.98` verification before admitting TensorRT FP16/mixed execution.

### 3.5 Distributed GOP Chunk Overlap Halos (12-Frame Pre-Roll / Post-Roll)
- **Problem Solved:** `app/roop/distributed_render.py:202-415` cuts chunks strictly at GOP IDR boundaries with zero overlap, restarting Kalman filters, `OneEuro`/Zero-Phase smoothers, `HighFrequencyFlowStabilizer`, `MaskStabilizer`, and temporal tracking cold at every chunk seam, and throws `ValueError` if `keyframes`, `fidelity_ramps`, or `mask_parameters` automation are active (`:393-395`).
- **Clean-Room Spec:**
  1. **Decoder-Level Halo Planning (`plan_chunks`):** For logical output slice `[start_f, end_f)` where `start_f > frame_start`:
     - Set worker decode start to the latest IDR keyframe `idr_pre <= max(frame_start, start_f - 12)`, guaranteeing `pre_roll = start_f - idr_pre >= 12` frames (exact `0` if `start_f == frame_start`).
     - Extend decode end to `decode_end = min(frame_end, end_f + 12)` (`post_roll = decode_end - end_f`, up to `12` frames so bidirectional lookahead/zero-phase smoothers and Stage 2 track stitching see the outgoing shot continuity).
  2. **Logical Trim & Re-Encode Seam Contract:**
     - Inside the child worker, frames `[0, pre_roll)` are decoded and run through detection, tracking, `MaskStabilizer`, `OneEuro` / `ZeroPhase` smoothers, and `HFStabilizer` strictly as warm-up context; **writer emission starts at local `pre_roll` and stops at `pre_roll + (end_f - start_f)`** (`post_roll` frames are never emitted to chunk MP4).
     - **Critical IDR Seam Requirement:** Wait — trimming encoded frames cleanly with `-c:v copy` (`-f concat -c copy`) requires each emitted chunk MP4 (`[start_f, end_f)`) to begin on an IDR keyframe (`start_f` is already constrained to an IDR keyframe in `plan_chunks:252-270`). Because `ProcessMgr` encodes each emitted chunk MP4 cleanly from `local_frame = start_f`, keeping `start_f` (and `end_f`) pinned to IDR indices guarantees lossless `-f concat -c copy` join AND eliminates cold-start temporal pop because the chunk's internal `pre_roll` (`[idr_pre, start_f)`) & `post_roll` (`[end_f, decode_end)`) primed all filters before `start_f`!
  3. **Timecode-Indexed Automation Unlock:** Remove the hard refusal in `_project_for_chunk` (`:393-395`) by offsetting evaluated `keyframes`, `fidelity_ramps`, and `mask_parameters` curves cleanly against global frame index `global_f = start_f + (local_f - pre_roll)` (`chunk.start_frame` offset parity matching existing `lipsync_frame_offset` at `:410-412`).
