"""Content-aware scene cut detection and temporal buffer management.

Provides:
1. Content-aware scene boundary detection using:
   - PySceneDetect (when scenedetect package is available)
   - GPU-accelerated or vectorized multi-channel HSV/RGB histogram-difference thresholds
   - Adaptive rolling-median ratio gating with refractory guards
2. Unified temporal buffer flushing across optical flow, landmark tracking,
   high-frequency texture stabilizers, and occlusion mask caches to prevent
   warp smearing and phantom landmark drift across cut transitions.
"""

from collections import deque
import os
from typing import Any, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np

from roop.degrade import swallowed as _swallowed

# Optional GPU support via PyTorch CUDA
_TORCH_AVAILABLE = False
_TORCH_CUDA_AVAILABLE = False
try:
    import torch
    _TORCH_AVAILABLE = True
    _TORCH_CUDA_AVAILABLE = torch.cuda.is_available()
except Exception as _exc:
    _swallowed("scene_detector.py:import_torch", _exc, "torch unavailable")
    torch = None

# Optional PySceneDetect support
_PYSCENEDETECT_AVAILABLE = False
try:
    import scenedetect
    from scenedetect import ContentDetector, SceneManager, open_video
    _PYSCENEDETECT_AVAILABLE = True
except Exception as _exc:
    _swallowed("scene_detector.py:import_pyscenedetect", _exc, "pyscenedetect unavailable")
    scenedetect = None


def is_pyscenedetect_available() -> bool:
    """Return True if PySceneDetect is installed and importable."""
    return _PYSCENEDETECT_AVAILABLE


def flush_pipeline_temporal_buffers(mgr: Optional[Any] = None) -> Dict[str, bool]:
    """Flush optical flow and landmark tracking buffers across all pipeline stages.

    Called at detected scene boundaries to prevent warp smearing and landmark
    carry-over across cut transitions.
    """
    flushed = {
        'face_swapper_temporal': False,
        'landmark_smoother': False,
        'hf_stabilizer': False,
        'target_appearance': False,
        'occlusion_mask': False,
        'smart_skip_patches': False,
        'temporal_color': False,
        'enhancer_stabilizer': False,
        'face_tracker': False,
    }

    def _flush_manager_engine(attr, name, method):
        if mgr is None:
            return False
        targets = []
        shared = getattr(mgr, attr, None)
        if shared is not None:
            targets.append(shared)
        complete = True
        current_engine = getattr(mgr, '_temporal_engine', None)
        if callable(current_engine):
            try:
                current = current_engine(name)
            except Exception as _exc:
                _swallowed("scene_detector.py:flush_temporal_engine", _exc,
                           "fallback continued")
                complete = False
            else:
                if current is not None and all(current is not item for item in targets):
                    targets.append(current)
        if not targets:
            return False
        for target in targets:
            flush = getattr(target, method, None)
            if not callable(flush):
                complete = False
                continue
            try:
                flush()
            except Exception as _exc:
                _swallowed("scene_detector.py:flush_%s" % name, _exc,
                           "fallback continued")
                complete = False
        return complete

    # 1. Flush face_swapper's global smoother, motion blur, and injected maskers
    try:
        from roop.processors.frame.face_swapper import clear_temporal_state
        clear_temporal_state()
        flushed['face_swapper_temporal'] = True
    except Exception as _exc:
        _swallowed("scene_detector.py:flush_face_swapper", _exc, "fallback continued")

    # 2. Flush Temporal ROI Delta-Skipper warped patch cache
    try:
        from roop.temporal_smart_skip import clear_track_patches
        clear_track_patches()
        flushed['smart_skip_patches'] = True
    except Exception as _exc:
        _swallowed("scene_detector.py:flush_smart_skip", _exc, "fallback continued")

    # 3. Flush active and shared per-track engines so a block clone cannot carry a shot across a cut.
    flushed['landmark_smoother'] = _flush_manager_engine(
        '_landmark_smoother', 'landmark_smoother', 'flush_state')
    flushed['hf_stabilizer'] = _flush_manager_engine(
        '_hf_stabilizer', 'hf_stabilizer', 'flush_state')
    flushed['target_appearance'] = _flush_manager_engine(
        '_target_appearance', 'target_appearance', 'reset')
    flushed['occlusion_mask'] = _flush_manager_engine(
        '_temporal_occlusion', 'temporal_occlusion', 'reset')

    # 4. The colour EMA is keyed per track, so a cut must not blend the previous shot's transform.
    colour = getattr(mgr, '_temporal_color', None) if mgr is not None else None
    if colour is not None:
        try:
            colour.reset()
            flushed['temporal_color'] = True
        except Exception as _exc:
            _swallowed("scene_detector.py:flush_temporal_color", _exc, "fallback continued")

    # 5. Reset enhancer stabilizer (shared and calling thread's clone) so a cut never blends across shots.
    if mgr is not None:
        _enh_targets = []
        _shared_enh = getattr(mgr, 'enh_stabilizer', None)
        if _shared_enh is not None:
            _enh_targets.append(_shared_enh)
        _cur_enh_fn = getattr(mgr, '_cur_enh_stab', None)
        if callable(_cur_enh_fn):
            try:
                _local_enh = _cur_enh_fn()
                if _local_enh is not None and _local_enh is not _shared_enh:
                    _enh_targets.append(_local_enh)
            except Exception as _exc:
                _swallowed("scene_detector.py:flush_cur_enh_stab", _exc, "fallback continued")
        if _enh_targets:
            for _st in _enh_targets:
                try:
                    if hasattr(_st, 'reset'):
                        _st.reset()
                        flushed['enhancer_stabilizer'] = True
                except Exception as _exc:
                    _swallowed("scene_detector.py:flush_enh_stabilizer", _exc, "fallback continued")

    # 6. The live tracker: a track from the last shot must not coast into, or claim a face in, this one.
    dispatch_tracker = getattr(mgr, '_dispatch_tracker', None)
    if callable(dispatch_tracker):
        try:
            tracker, _ = dispatch_tracker()
            if tracker is not None:
                tracker.flush_state()
                flushed['face_tracker'] = True
        except Exception as _exc:
            _swallowed("scene_detector.py:flush_face_tracker", _exc, "fallback continued")

    return flushed


# torch.histc(x / 255.0, bins=32, min=0, max=1) as an integer lookup: bin = floor(x * 32 / 255), 255 -> 31.
# No uint8 value lands within 1/255 of a bin edge, so float32 rounding cannot move one (the test checks all 256
# against torch.histc).
_MARGINAL_BINS = 32
_MARGINAL_LUT = np.minimum(
    (np.arange(256, dtype=np.float32) / np.float32(255.0) * np.float32(_MARGINAL_BINS)).astype(np.intp),
    _MARGINAL_BINS - 1)


def rgb_marginals(frame: np.ndarray) -> np.ndarray:
    """L1-normalised 32-bin per-channel histograms of a ~128 px subsample, float32 (96,).

    The cut metric `ContentAwareSceneDetector` uses whenever CUDA is present. It used to be computed with
    torch on the GPU and read back with `.item()`: an upload, three kernels and a device sync per frame for
    ~9k pixels, on the Stage 2 consumer thread. Measured live (py-spy, 720p Stage 2 scan, 2026-12-07): 16%
    of that thread. The same histogram on the CPU is an integer lookup."""
    h, w = frame.shape[:2]
    stride = max(1, int(max(h, w) / 128))
    small = frame[::stride, ::stride, :3]
    binned = _MARGINAL_LUT[small]
    hist = np.concatenate([np.bincount(binned[:, :, c].ravel(), minlength=_MARGINAL_BINS)
                           for c in range(small.shape[2])]).astype(np.float32)
    return hist / (hist.sum(dtype=np.float32) + np.float32(1e-7))


class ContentAwareSceneDetector:
    """Robust content-aware scene cut detector.

    Combines:
    - 3-channel color histogram difference for content changes: per-channel RGB
      marginals (`rgb_marginals`) where CUDA is present -- the metric the old
      GPU path computed, now on the CPU -- and an HSV histogram elsewhere
    - Adaptive rolling-median thresholding with refractory suppression to avoid
      false cut cascades on motion or camera shake
    - Optional PySceneDetect integration
    """

    DEFAULT_CUT_FLOOR = 0.045
    DEFAULT_CUT_RATIO = 4.5
    DEFAULT_WINDOW = 45
    DEFAULT_REFRACTORY = 3
    DEFAULT_COLD_START = 0.15
    DEFAULT_MIN_BASELINE = 6

    def __init__(
        self,
        cut_floor: Optional[float] = None,
        cut_ratio: Optional[float] = None,
        window: int = DEFAULT_WINDOW,
        refractory_frames: int = DEFAULT_REFRACTORY,
        use_gpu: bool = True,
        use_pyscenedetect: bool = False,
    ):
        self.cut_floor = float(cut_floor if cut_floor is not None
                               else float(os.environ.get('ROOP_CUT_FLOOR', self.DEFAULT_CUT_FLOOR)))
        self.cut_ratio = float(cut_ratio if cut_ratio is not None
                               else float(os.environ.get('ROOP_CUT_RATIO', self.DEFAULT_CUT_RATIO)))
        self.window = int(window)
        self.refractory_frames = int(refractory_frames)
        # Selects the RGB-marginal metric (see `rgb_marginals`); nothing runs on the GPU any more. Still gated
        # on CUDA so every machine keeps the cut metric its thresholds were tuned with.
        self.use_gpu = bool(use_gpu and _TORCH_CUDA_AVAILABLE)
        self.use_pyscenedetect = bool(use_pyscenedetect and _PYSCENEDETECT_AVAILABLE)

        self._diffs: deque = deque(maxlen=self.window)
        self._since_cut: int = 1 << 24
        self._last_hist: Optional[np.ndarray] = None
        self._last_marginals: Optional[np.ndarray] = None
        self.scene_cuts: List[int] = []

    def reset(self) -> None:
        """Reset running detector state."""
        self._diffs.clear()
        self._since_cut = 1 << 24
        self._last_hist = None
        self._last_marginals = None
        self.scene_cuts.clear()

    @staticmethod
    def compute_hsv_hist_cpu(frame: np.ndarray, bins: Tuple[int, int, int] = (16, 8, 8)) -> np.ndarray:
        """Compute normalized 3D HSV histogram on CPU."""
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            return np.zeros(bins, dtype=np.float32)

        # Downsample for high-speed calculation while preserving color semantics
        h, w = frame.shape[:2]
        stride = max(1, int(max(h, w) / 128))
        sample = frame[::stride, ::stride]

        if sample.shape[2] == 4:
            sample = cv2.cvtColor(sample, cv2.COLOR_BGRA2BGR)

        hsv = cv2.cvtColor(sample, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1, 2], None, bins, [0, 180, 0, 256, 0, 256])
        cv2.normalize(hist, hist, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
        return hist.astype(np.float32)

    def calculate_difference(self, frame: np.ndarray) -> float:
        """Calculate content-aware histogram difference against previous frame."""
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            return 0.0

        if self.use_gpu and frame.ndim == 3 and frame.dtype == np.uint8:
            marg = rgb_marginals(frame)
            if self._last_marginals is None or self._last_marginals.shape != marg.shape:
                self._last_marginals = marg
                return 0.0
            diff = float(np.abs(marg - self._last_marginals).sum(dtype=np.float32)) * 0.5
            self._last_marginals = marg
            return diff

        # CPU Vectorized HSV Histogram Bhattacharyya / L1 distance
        hist = self.compute_hsv_hist_cpu(frame)
        if self._last_hist is None:
            self._last_hist = hist
            return 0.0

        # Bhattacharyya distance in [0, 1]
        try:
            bhat = float(cv2.compareHist(self._last_hist, hist, cv2.HISTCMP_BHATTACHARYYA))
            if not np.isfinite(bhat):
                bhat = float(np.mean(np.abs(self._last_hist - hist)))
        except Exception as _exc:
            _swallowed("scene_detector.py:compare_hist", _exc, "fallback continued")
            bhat = float(np.mean(np.abs(self._last_hist - hist)))

        self._last_hist = hist
        return float(bhat)

    def is_cut(self, diff: float) -> bool:
        """Adaptive cut evaluation: absolute floor + rolling-median ratio + refractory guard."""
        if diff < self.cut_floor:
            return False

        if self._since_cut < self.refractory_frames:
            return False

        if len(self._diffs) < self.DEFAULT_MIN_BASELINE:
            # Cold-start period before baseline is formed
            return diff >= self.DEFAULT_COLD_START

        baseline = float(np.median(np.fromiter(self._diffs, dtype=np.float64)))
        threshold = max(self.cut_floor, self.cut_ratio * max(baseline, 1e-4))
        return diff >= threshold

    def observe_frame(self, frame: np.ndarray, frame_idx: int) -> bool:
        """Process one frame observation. Returns True if frame_idx is a cut boundary."""
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            return False

        diff = self.calculate_difference(frame)

        if self._since_cut == 0 and len(self.scene_cuts) > 0 and self.scene_cuts[-1] == frame_idx - 1:
            # Immediate next frame after a cut: register difference to build new shot baseline
            self._since_cut = 1
            self._diffs.append(diff)
            return False

        cut = self.is_cut(diff)
        if cut:
            self.scene_cuts.append(frame_idx)
            self._diffs.clear()
            self._since_cut = 0
        else:
            self._since_cut += 1
            self._diffs.append(diff)

        return cut

    def scan_video(
        self,
        video_path: str,
        max_frames: Optional[int] = None,
        time_budget: Optional[float] = None,
        on_progress: Optional[Any] = None,
    ) -> Set[int]:
        """Scan a video file and return a set of frame indices marking scene cuts."""
        if not video_path or not os.path.isfile(video_path):
            return set()

        # If PySceneDetect is explicitly requested and installed, use it
        if self.use_pyscenedetect and _PYSCENEDETECT_AVAILABLE:
            try:
                cuts = self._scan_pyscenedetect(video_path)
                return cuts
            except Exception as _exc:
                _swallowed("scene_detector.py:scan_pyscenedetect", _exc, "fallback to histogram")

        cuts: Set[int] = set()
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return cuts

        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        limit = min(total, max_frames) if max_frames else total

        idx = 0
        import time
        t0 = time.time()
        self.reset()

        while True:
            if limit and idx >= limit:
                break
            if time_budget and (time.time() - t0) > time_budget:
                break

            ret, frame = cap.read()
            if not ret or frame is None:
                break

            if self.observe_frame(frame, idx):
                cuts.add(idx)

            idx += 1
            if on_progress and idx % 25 == 0:
                on_progress(idx, limit or total)

        cap.release()
        return cuts

    def _scan_pyscenedetect(self, video_path: str) -> Set[int]:
        """Scan using PySceneDetect ContentDetector."""
        video = open_video(video_path)
        scene_manager = SceneManager()
        scene_manager.add_detector(ContentDetector(threshold=27.0, min_scene_len=15))
        scene_manager.detect_scenes(video)
        scene_list = scene_manager.get_scene_list()
        cuts: Set[int] = set()
        for scene in scene_list:
            start_frame = scene[0].get_frames()
            if start_frame > 0:
                cuts.add(start_frame)
        return cuts


class HardwareBitstreamCutDetector:
    """Hardware bitstream and VRAM tensor scene-cut detector.

    Extracts macroblock/coding-unit motion vector statistics (mv0_x, mv0_y, cu_type)
    and QP deltas (qp_luma) from PyNvVideoCodec decode statistics, combined with
    fast GPU L1 downsampled tensor diffs directly in VRAM.
    Populates timeline chapter markers and scene cut intervals automatically.
    """

    DEFAULT_LUMA_CUT_DELTA = 28.0
    DEFAULT_INTRA_RATIO_THRESH = 0.85
    DEFAULT_QP_JUMP_THRESH = 6.0
    DEFAULT_REFRACTORY = 3

    def __init__(
        self,
        luma_cut_delta: float = DEFAULT_LUMA_CUT_DELTA,
        intra_ratio_thresh: float = DEFAULT_INTRA_RATIO_THRESH,
        qp_jump_thresh: float = DEFAULT_QP_JUMP_THRESH,
        refractory_frames: int = DEFAULT_REFRACTORY,
    ):
        self.luma_cut_delta = float(luma_cut_delta)
        self.intra_ratio_thresh = float(intra_ratio_thresh)
        self.qp_jump_thresh = float(qp_jump_thresh)
        self.refractory_frames = int(refractory_frames)
        self._last_luma_tensor: Optional[Any] = None
        self._last_mean_qp: Optional[float] = None
        self._last_cut_frame: int = -999999
        self.scene_cuts: List[int] = []

    def reset(self) -> None:
        self._last_luma_tensor = None
        self._last_mean_qp = None
        self._last_cut_frame = -999999
        self.scene_cuts.clear()

    def observe(self, frame_idx: int, tensor: Any = None, stats: Optional[Dict[str, Any]] = None,
                keyframe: Optional[bool] = None, commit: bool = True) -> bool:
        """Observe a frame's VRAM tensor and/or decode statistics.
        Returns True if a cut transition is detected at frame_idx.

        ``keyframe`` says the observed frame is a true I-frame. Its bitstream statistics carry no scene
        information: an I-frame is ~100% intra coding units (threshold 0.85) and is coded at a lower QP than
        the P-frames around it (threshold 6), on EVERY keyframe. Measured on a 1080p H.264 clip with no cut at
        frames 45 and 105 (luma delta 2.4 / 3.0 against 30-60 at the real cuts): intra_ratio 1.0, QP 6.4 vs
        16 on the P-frames. The keyframe scan samples only I-frames, so with the stats cues applied every
        sampled keyframe was reported as a scene cut. A keyframe is therefore judged on the luma change alone;
        ``None`` (caller does not know) keeps the old behaviour.

        ``commit=False`` is a PROBE of a frame that is not the next one in time (the scan inspects midpoints and
        boundary frames BEFORE the frame that just flagged a cut). A probe returns its verdict but does not become
        the "previous frame": committing one made the next keyframe, in the same shot as the one that flagged the
        cut, get compared with a frame from the shot before it, so every real cut was followed by a false one.
        """
        is_cut = False

        # 1. Macroblock / coding-unit motion vector stats & QP deltas (non-key frames only: see above)
        mean_qp = None
        if stats and isinstance(stats, dict) and not keyframe:
            qp_luma = stats.get('qp_luma')
            if qp_luma:
                mean_qp = float(np.mean(qp_luma))
                if self._last_mean_qp is not None:
                    qp_delta = abs(mean_qp - self._last_mean_qp)
                    if qp_delta >= self.qp_jump_thresh:
                        is_cut = True

            cu_type = stats.get('cu_type')
            if cu_type and frame_idx > 0:
                cu_arr = np.asarray(cu_type)
                intra_ratio = float(np.mean(cu_arr == 0))
                if intra_ratio >= self.intra_ratio_thresh:
                    is_cut = True

            mv0_x = stats.get('mv0_x')
            mv0_y = stats.get('mv0_y')
            if mv0_x and mv0_y and self._last_mean_qp is not None:
                mag = np.mean(np.sqrt(np.asarray(mv0_x, dtype=np.float32)**2 + np.asarray(mv0_y, dtype=np.float32)**2))
                if mag > 35.0:
                    is_cut = True

        # 2. Fast GPU L1 downsampled tensor diff in VRAM
        if tensor is not None:
            luma = self.luma_thumb(tensor)
            if luma is not None:
                if self._last_luma_tensor is not None and self.luma_distance(luma, self._last_luma_tensor) >= self.luma_cut_delta:
                    is_cut = True
                if commit:
                    self._last_luma_tensor = luma

        if not commit:
            return is_cut                          # a probe: decides, but leaves the baseline and the cut list alone

        if mean_qp is not None:
            self._last_mean_qp = mean_qp

        if is_cut:
            if (frame_idx - self._last_cut_frame) < self.refractory_frames:
                is_cut = False
            else:
                self._last_cut_frame = frame_idx
                self.scene_cuts.append(frame_idx)

        return is_cut

    @staticmethod
    def luma_thumb(tensor: Any) -> Optional[Any]:
        """The 36x64 luma thumbnail the cut test compares, or None for anything that is not a CUDA frame tensor."""
        try:
            import torch
            if isinstance(tensor, torch.Tensor) and tensor.is_cuda:
                t = tensor.float()
                if t.ndim == 3:
                    t = t.unsqueeze(0)
                small = torch.nn.functional.adaptive_avg_pool2d(t, (36, 64))[0]
                return 0.299 * small[0] + 0.587 * small[1] + 0.114 * small[2]
        except Exception as exc:
            _swallowed("scene_detector.py:observe_tensor", exc, "tensor diff fallback")
        return None

    @staticmethod
    def luma_distance(a: Any, b: Any) -> float:
        return float(a.sub(b).abs().mean().item())

    def relocate_last_cut(self, frame_idx: int) -> None:
        """The cut just recorded at a sampled frame really happened earlier (bisection found its first frame)."""
        if self.scene_cuts and int(frame_idx) < self.scene_cuts[-1]:
            self.scene_cuts[-1] = int(frame_idx)
            self._last_cut_frame = int(frame_idx)

    def observe_hw_frame(self, hw_frame: Any) -> bool:
        """Helper to observe an HwFrame directly."""
        tensor = getattr(hw_frame, "tensor", None)
        stats = getattr(hw_frame, "decode_stats", None)
        index = getattr(hw_frame, "index", 0)
        return self.observe(index, tensor=tensor, stats=stats, keyframe=getattr(hw_frame, "is_keyframe", None))
