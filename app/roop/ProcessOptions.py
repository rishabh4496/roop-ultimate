from roop.target_selection import normalize_target_selection


STAGE5_FLAGS = ('hdr_cast_shadow_transfer', 'skin_undertone_continuity', 'corneal_catchlight_transfer',
                'inner_mouth_dental_preserve', 'expression_micro_wrinkles', 'camera_lens_grain_match')
STAGE6_FLAGS = ('hair_strand_matting', 'eyeglass_preservation')


class ProcessOptions:

    @property
    def selection_state(self):
        return self._selection_state

    @selection_state.setter
    def selection_state(self, value):
        self._selection_state = value
        # ProcessOptions is also a compatibility object. Several direct callers
        # construct it first and attach the UI selection afterward. Treat that
        # assignment exactly like a constructor argument, while keeping the
        # initial canonical projection from counting as an explicit selection.
        if getattr(self, "_selection_state_initialized", False):
            self.selection_state_provided = True

    def __init__(self, processordefines:dict, face_distance,  blend_ratio, swap_mode, selected_index, masking_text, imagemask, num_steps, subsample_size, show_face_area, restore_original_mouth, show_mask=False, use_3d_recon=False,
                 use_source_bank=False, use_frontalization=False, frontalization_threshold=25.0, swap_model='inswapper',
                 stabilize_face=False, stabilize_method='one_euro', stabilize_min_cutoff=0.05, stabilize_beta=0.02,
                 stabilize_enhancer=False, stabilize_enhancer_strength=0.5,
                 stabilize_mask=False, stabilize_mask_strength=0.5,
                 stabilize_landmarks=True, stabilize_hf_texture=True,
                 stabilize_hf_texture_weight=0.15, selection_state=None,
                 processing_request=None, identity_confidence_threshold=None,
                 live_mode=False, auto_bypass_restorer_native_swap=None,
                 use_3dmm_geometry=None, auto_roll_recovery=None, profile_silhouette_clamp=None,
                 occlusion_weighted_alignment=None, pre_recognition_overlap_isolation=None,
                 pose_gated_far_eye_damping=None, pose_gated_anatomical_restores=None,
                 temporal_trajectory_smooth=None, temporal_flow_mask_lock=None, temporal_hf_detail_carry=None,
                 hair_strand_matting=None, eyeglass_preservation=None):
        self.processors = processordefines
        self.face_distance_threshold = face_distance
        self.blend_ratio = blend_ratio
        self.swap_mode = swap_mode
        self.selected_index = selected_index
        # The API creates one serializable request for preview and render. Keep
        # that snapshot available to ProcessMgr; selection_state remains as a
        # compatibility projection for direct/legacy callers.
        self.processing_request = (
            dict(processing_request)
            if isinstance(processing_request, dict) else None
        )
        # Distinguish a legacy caller that omitted selection_state from a caller
        # that explicitly requested selection_mode="none".  Both normalize to
        # the same canonical shape, but only the former may use the historical
        # selected-mode fallback that swaps every captured person.
        self.selection_state_provided = (
            selection_state is not None
            or (self.processing_request is not None
                and "selection_state" in self.processing_request)
        )
        if self.processing_request and selection_state is None:
            selection_state = self.processing_request.get("selection_state")
        # Canonical target-person selection. This is deliberately separate from
        # selected_index, which is a source-gallery index in the legacy modes.
        # The request's stable person ids are the universe this selection is
        # judged against; without them a "tp_..." id parsed as a missing rank
        # and the whole run swapped nothing (Stage 15 acceptance finding).
        stable_ids = (self.processing_request.get("target_person_ids")
                      if self.processing_request else None)
        self._selection_state = normalize_target_selection(
            selection_state, target_person_ids=stable_ids or None)
        self._selection_state_initialized = True
        self.masking_text = masking_text
        self.imagemask = imagemask
        self.num_swap_steps = num_steps
        self.show_face_area_overlay = show_face_area
        self.show_face_masking = show_mask
        self.subsample_size = subsample_size
        self.restore_original_mouth = restore_original_mouth
        self.max_num_reuse_frame = 15
        # 3D source pose matching
        self.use_3d_recon = use_3d_recon
        # Multi-angle source bank (Option 1)
        self.use_source_bank = use_source_bank
        # Target frontalization (Option 2)
        self.use_frontalization = use_frontalization
        self.frontalization_threshold = frontalization_threshold
        self.swap_model = swap_model
        # One Euro temporal stabilization of face keypoints (video only)
        self.stabilize_face = stabilize_face
        self.stabilize_method = stabilize_method
        self.stabilize_min_cutoff = stabilize_min_cutoff
        self.stabilize_beta = stabilize_beta
        # One Euro temporal smoothing of the enhancer output (anti-flicker)
        self.stabilize_enhancer = stabilize_enhancer
        self.stabilize_enhancer_strength = stabilize_enhancer_strength
        # One Euro temporal smoothing of the mask edge (anti-flicker)
        self.stabilize_mask = stabilize_mask
        self.stabilize_mask_strength = stabilize_mask_strength
        # Dense-landmark smoothing, in step with the kps filter above; and the
        # flow-warped high-frequency carry over the restorer's output.
        self.stabilize_landmarks = stabilize_landmarks
        self.stabilize_hf_texture = stabilize_hf_texture
        self.stabilize_hf_texture_weight = stabilize_hf_texture_weight
        # Dedicated live mode is intentionally explicit so the batch renderer
        # never inherits its low-latency shortcuts.
        self.live_mode = bool(live_mode)
        # 3-D face geometry (roop/geometry), on by default; None = the global setting. Detection (face_util) reads
        # the globals, which these default to, so a caller passing one here overrides only the swap side.
        import roop.globals as _g
        cfg = getattr(_g, 'CFG', None)
        self.temporal_trajectory_smooth = bool(getattr(cfg, 'temporal_trajectory_smooth', True)
                                               if temporal_trajectory_smooth is None else temporal_trajectory_smooth)
        self.temporal_flow_mask_lock = bool(getattr(cfg, 'temporal_flow_mask_lock', True)
                                            if temporal_flow_mask_lock is None else temporal_flow_mask_lock)
        self.temporal_hf_detail_carry = bool(getattr(cfg, 'temporal_hf_detail_carry', True)
                                             if temporal_hf_detail_carry is None else temporal_hf_detail_carry)
        # Stage 5 photometric / lens realism, read by roop/compositor.py through Stage4Layer.options.
        for key in STAGE5_FLAGS:
            setattr(self, key, bool(getattr(cfg, key, True)))
        # Stage 6 hair-strand matting & eyeglass preservation ('auto' | 'on' | 'off' | 'matanyone2')
        _pick = lambda v, k, d: getattr(_g, k, d) if v is None else v  # noqa: E731
        for key, explicit in (('hair_strand_matting', hair_strand_matting),
                              ('eyeglass_preservation', eyeglass_preservation)):
            val = explicit if explicit is not None else (
                getattr(cfg, key, None) if cfg is not None else getattr(_g, key, 'auto'))
            setattr(self, key, str(val if val is not None else 'auto'))
        self.use_3dmm_geometry = bool(getattr(_g, 'use_3dmm_geometry', True) if use_3dmm_geometry is None else use_3dmm_geometry)
        self.auto_roll_recovery = bool(getattr(_g, 'auto_roll_recovery', True) if auto_roll_recovery is None else auto_roll_recovery)
        self.profile_silhouette_clamp = bool(getattr(_g, 'profile_silhouette_clamp', True)
                                             if profile_silhouette_clamp is None else profile_silhouette_clamp)
        # Stage 3 occlusion / interaction / pose-gated restores, on by default; None = the global setting.
        self.occlusion_weighted_alignment = bool(_pick(occlusion_weighted_alignment, 'occlusion_weighted_alignment', True))
        self.pre_recognition_overlap_isolation = str(_pick(pre_recognition_overlap_isolation,
                                                           'pre_recognition_overlap_isolation', 'auto'))
        self.pose_gated_far_eye_damping = bool(_pick(pose_gated_far_eye_damping, 'pose_gated_far_eye_damping', True))
        self.pose_gated_anatomical_restores = bool(_pick(pose_gated_anatomical_restores,
                                                         'pose_gated_anatomical_restores', True))
        import os
        if identity_confidence_threshold is not None:
            self.identity_confidence_threshold = float(identity_confidence_threshold)
        elif self.processing_request and "identity_confidence_threshold" in self.processing_request:
            self.identity_confidence_threshold = float(self.processing_request["identity_confidence_threshold"] or 0.0)
        else:
            try:
                self.identity_confidence_threshold = float(os.environ.get('ROOP_IDENTITY_CONFIDENCE_THRESHOLD', '0.0') or 0.0)
            except (ValueError, TypeError):
                self.identity_confidence_threshold = 0.0
        # Opt OUT of the foreground occluder ProcessMgr.initialize otherwise
        # appends to every swapping chain (see roop/occlusion_mask.py).
        #
        # This is not a user setting -- `enable_occlusion_mask` is. It exists
        # for measurement: `tests/occlusion_ground_truth.py` grades a protected
        # arm against a deliberately UNPROTECTED reference built with no mask
        # engine at all, and injecting an occluder into that reference would
        # protect the thing the reference exists to leave unprotected, quietly
        # collapsing the metric toward "no difference".
        self.disable_occlusion_injection = False
        if auto_bypass_restorer_native_swap is not None:
            self.auto_bypass_restorer_native_swap = bool(auto_bypass_restorer_native_swap)
        elif self.processing_request and "auto_bypass_restorer_native_swap" in self.processing_request:
            self.auto_bypass_restorer_native_swap = bool(self.processing_request["auto_bypass_restorer_native_swap"])
        else:
            env_b = os.environ.get("ROOP_AUTO_BYPASS_RESTORER_NATIVE_SWAP", "").strip().lower()
            self.auto_bypass_restorer_native_swap = env_b in ("1", "true", "yes", "on")
