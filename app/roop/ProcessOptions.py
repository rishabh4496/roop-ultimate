from roop.render_policy import STAGE8A_DEFAULT_MATRIX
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

    def __init__(self, processordefines:dict, face_distance,  blend_ratio, swap_mode, selected_index, masking_text, imagemask, num_steps, subsample_size, show_face_area, restore_original_mouth, show_mask=False,
                 swap_model='inswapper', selection_state=None,
                 processing_request=None, identity_confidence_threshold=None,
                 live_mode=False, auto_bypass_restorer_native_swap=None,
                 active_preset=None, debug_overlay_mode=None,
                 use_3dmm_geometry=None, auto_roll_recovery=None, profile_silhouette_clamp=None,
                 occlusion_weighted_alignment=None, pre_recognition_overlap_isolation=None,
                 pose_gated_far_eye_damping=None, pose_gated_anatomical_restores=None,
                 temporal_trajectory_smooth=None, temporal_flow_mask_lock=None, temporal_hf_detail_carry=None,
                 hdr_cast_shadow_transfer=None, skin_undertone_continuity=None, corneal_catchlight_transfer=None,
                 inner_mouth_dental_preserve=None, expression_micro_wrinkles=None, camera_lens_grain_match=None,
                 hair_strand_matting=None, eyeglass_preservation=None,
                 multiview_identity_blending=None, ultra_diffusion_refiner=None,
                 **deprecated_kwargs):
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
        self.swap_model = swap_model
        # Dedicated live mode is intentionally explicit so the batch renderer
        # never inherits its low-latency shortcuts.
        self.live_mode = bool(live_mode)
        # Stage 8A unified defaults: explicit arg -> roop.globals -> CFG -> STAGE8A_DEFAULT_MATRIX.
        import roop.globals as _g
        cfg = getattr(_g, 'CFG', None)

        def _resolve(key, explicit):
            if explicit is not None:
                return explicit
            sentinel = object()
            g_val = getattr(_g, key, sentinel)
            if g_val is not sentinel and g_val is not None:
                return g_val
            if cfg is not None and hasattr(cfg, key):
                c_val = getattr(cfg, key)
                if c_val is not None:
                    return c_val
            return STAGE8A_DEFAULT_MATRIX[key]

        def _bool_opt(key, explicit):
            return bool(_resolve(key, explicit))

        def _str_opt(key, explicit):
            val = _resolve(key, explicit)
            if isinstance(val, bool):
                return 'auto' if val else 'off'
            return str(val if val is not None else STAGE8A_DEFAULT_MATRIX[key])

        self.active_preset = _str_opt('active_preset', active_preset)
        self.debug_overlay_mode = _str_opt('debug_overlay_mode', debug_overlay_mode)
        self.temporal_trajectory_smooth = _bool_opt('temporal_trajectory_smooth', temporal_trajectory_smooth)
        self.temporal_flow_mask_lock = _bool_opt('temporal_flow_mask_lock', temporal_flow_mask_lock)
        self.temporal_hf_detail_carry = _bool_opt('temporal_hf_detail_carry', temporal_hf_detail_carry)
        # Stage 5 photometric / lens realism, read by roop/compositor.py through Stage4Layer.options.
        s5_explicit = {
            'hdr_cast_shadow_transfer': hdr_cast_shadow_transfer,
            'skin_undertone_continuity': skin_undertone_continuity,
            'corneal_catchlight_transfer': corneal_catchlight_transfer,
            'inner_mouth_dental_preserve': inner_mouth_dental_preserve,
            'expression_micro_wrinkles': expression_micro_wrinkles,
            'camera_lens_grain_match': camera_lens_grain_match,
        }
        for key in STAGE5_FLAGS:
            setattr(self, key, _bool_opt(key, s5_explicit[key]))
        # Stage 6 & 7 hair-strand matting, eyeglass preservation & multiview blending ('auto' | 'on' | 'off' | ...)
        for key, explicit in (('hair_strand_matting', hair_strand_matting),
                              ('eyeglass_preservation', eyeglass_preservation),
                              ('multiview_identity_blending', multiview_identity_blending)):
            setattr(self, key, _str_opt(key, explicit))
        self.ultra_diffusion_refiner = _bool_opt('ultra_diffusion_refiner', ultra_diffusion_refiner)
        self.use_3dmm_geometry = _bool_opt('use_3dmm_geometry', use_3dmm_geometry)
        self.auto_roll_recovery = _str_opt('auto_roll_recovery', auto_roll_recovery)
        self.profile_silhouette_clamp = _bool_opt('profile_silhouette_clamp', profile_silhouette_clamp)
        # Stage 3 occlusion / interaction / pose-gated restores, on by default.
        self.occlusion_weighted_alignment = _bool_opt('occlusion_weighted_alignment', occlusion_weighted_alignment)
        self.pre_recognition_overlap_isolation = _str_opt('pre_recognition_overlap_isolation',
                                                          pre_recognition_overlap_isolation)
        self.pose_gated_far_eye_damping = _bool_opt('pose_gated_far_eye_damping', pose_gated_far_eye_damping)
        self.pose_gated_anatomical_restores = _bool_opt('pose_gated_anatomical_restores',
                                                        pose_gated_anatomical_restores)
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
