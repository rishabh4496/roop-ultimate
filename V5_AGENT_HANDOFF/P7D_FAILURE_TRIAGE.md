# P7D full non-GPU failure index

Generated from the completed pytest summary; this is an index of observed failures, not a diagnosis or acceptance record.

- Failed node IDs: **178**
- Setup error node IDs: **4**
- Source log: worktree docs/audits/2027-v5/evidence/P7D-python-nongpu-final-20261221-resume.log
- Source SHA-256: **631052c214825fd777e8d1e14def6fe426f18ecb07fcc26b5b520a5294a5e1b1**
- Result: 178 failed, 9,579 passed, 140 skipped, 464 deselected, 2 xfailed, 10 warnings, 4 errors; exit 1.

## Counts by test file

| Test file | Failures | Setup errors |
|---|---:|---:|
| **app/tests/test_batch_matrix_queue.py** | 19 | 0 |
| **app/tests/test_queue.py** | 14 | 0 |
| **app/tests/test_update_manager.py** | 11 | 0 |
| **app/tests/test_identity_stage20_routes.py** | 9 | 0 |
| **app/tests/test_project_io_nle.py** | 7 | 0 |
| **app/tests/test_stage14_async_state.py** | 7 | 0 |
| **app/tests/test_output_range_serving.py** | 6 | 0 |
| **app/tests/test_segment_custody.py** | 6 | 0 |
| **app/tests/test_update_lock.py** | 6 | 0 |
| **app/tests/test_bench.py** | 5 | 0 |
| **app/tests/test_identity_lab.py** | 5 | 0 |
| **app/tests/test_queue_segments.py** | 5 | 0 |
| **tests/test_v5_stage_ledger.py** | 5 | 0 |
| **app/tests/test_precommit_scratch_guard.py** | 4 | 0 |
| **app/tests/test_update_manifest_head.py** | 4 | 0 |
| **face_engine/tests/test_pipeline.py** | 0 | 4 |
| **tests/test_ui_v2_api_contract.py** | 4 | 0 |
| **app/tests/test_p7a_consent_revocation.py** | 3 | 0 |
| **app/tests/test_p7a_project_restore_decode_limits.py** | 3 | 0 |
| **app/tests/test_distributed_render.py** | 2 | 0 |
| **app/tests/test_launcher_activation.py** | 2 | 0 |
| **app/tests/test_phase12_settings_streamlining.py** | 2 | 0 |
| **app/tests/test_safe_paths.py** | 2 | 0 |
| **app/tests/test_selected_face_safety.py** | 2 | 0 |
| **app/tests/test_settings_wiring.py** | 2 | 0 |
| **tests/test_benchmark_runner.py** | 2 | 0 |
| **tests/test_nvof_pipeline.py** | 2 | 0 |
| **tests/test_stage22_nle_vfx_provenance.py** | 2 | 0 |
| **app/tests/test_audit_regressions.py** | 1 | 0 |
| **app/tests/test_batcher_mask_exclusion.py** | 1 | 0 |
| **app/tests/test_detector_failure_visibility.py** | 1 | 0 |
| **app/tests/test_exception_visibility.py** | 1 | 0 |
| **app/tests/test_face_reference.py** | 1 | 0 |
| **app/tests/test_fatal_cuda_abort.py** | 1 | 0 |
| **app/tests/test_full_benchmark_e2e.py** | 1 | 0 |
| **app/tests/test_hardware_fallback_surfacing.py** | 1 | 0 |
| **app/tests/test_identity_algebra.py** | 1 | 0 |
| **app/tests/test_kissing_and_bystander_fixes.py** | 1 | 0 |
| **app/tests/test_landmark_symmetry.py** | 1 | 0 |
| **app/tests/test_occlusion_wiring.py** | 1 | 0 |
| **app/tests/test_p1g_asset_privacy.py** | 1 | 0 |
| **app/tests/test_p7a_project_consent.py** | 1 | 0 |
| **app/tests/test_phase_harness_contracts.py** | 1 | 0 |
| **app/tests/test_react_launcher_serves_build.py** | 1 | 0 |
| **app/tests/test_rotated_pass.py** | 1 | 0 |
| **app/tests/test_runtime_hardening.py** | 1 | 0 |
| **app/tests/test_source_portfolio.py** | 1 | 0 |
| **app/tests/test_stage15_identity_audit.py** | 1 | 0 |
| **app/tests/test_stage3_dfm_adapter.py** | 1 | 0 |
| **app/tests/test_stage5b_expression_restorer.py** | 1 | 0 |
| **app/tests/test_stage5b_restorer_chain.py** | 1 | 0 |
| **app/tests/test_stage_telemetry_and_busy.py** | 1 | 0 |
| **app/tests/test_target_media_isolation.py** | 1 | 0 |
| **app/tests/test_target_path_resolution.py** | 1 | 0 |
| **app/tests/test_temporal_identity.py** | 1 | 0 |
| **app/tests/test_ui2_integration.py** | 1 | 0 |
| **face_engine/tests/test_boosted.py** | 1 | 0 |
| **tests/test_interacting_faces_and_occlusions.py** | 1 | 0 |
| **tests/test_recognition_pipeline.py** | 1 | 0 |
| **tests/test_stage0_benchmark.py** | 1 | 0 |
| **tests/test_stage27_preflight_linter_flamegraph_workstation.py** | 1 | 0 |
| **tests/test_stage3_adaptive_detector.py** | 1 | 0 |
| **tests/test_stage6_restore_ultra.py** | 1 | 0 |
| **tests/test_stereo_epipolar_disparity.py** | 1 | 0 |
| **tests/test_ultramax_e2e.py** | 1 | 0 |

## All 178 failed node IDs

- app/tests/test_audit_regressions.py::AuditRegressionTests::test_realswap_suppresses_secondary_band_at_extreme_yaw
- app/tests/test_batch_matrix_queue.py::BatchMatrixQueue::test_cancelling_a_queued_job_does_not_touch_its_neighbours
- app/tests/test_batch_matrix_queue.py::BatchMatrixQueue::test_cancelling_the_running_job_does_not_cancel_the_next_one
- app/tests/test_batch_matrix_queue.py::BatchMatrixEndToEnd::test_a_faceset_removed_and_re_added_is_found_by_id_at_its_new_position
- app/tests/test_batch_matrix_queue.py::BatchMatrixEndToEnd::test_a_job_whose_client_dropped_the_rank_is_refused_not_misrouted
- app/tests/test_batch_matrix_queue.py::BatchMatrixEndToEnd::test_a_rank_beyond_the_active_targets_bank_still_addresses_the_jobs_target
- app/tests/test_batch_matrix_queue.py::BatchMatrixEndToEnd::test_a_target_with_no_captured_people_fails_selected_mode_at_dispatch
- app/tests/test_batch_matrix_queue.py::BatchMatrixEndToEnd::test_grouped_jobs_dispatch_each_groups_mapping_to_each_of_its_targets
- app/tests/test_batch_matrix_queue.py::BatchMatrixEndToEnd::test_per_file_matrix_row_addressing_a_second_person_selects_that_person
- app/tests/test_batch_matrix_queue.py::BatchMatrixEndToEnd::test_per_file_matrix_rows_reach_their_own_targets_people_and_frames
- app/tests/test_batch_matrix_queue.py::BatchMatrixEndToEnd::test_removing_a_non_primary_faceset_mid_queue_becomes_a_silent_skip
- app/tests/test_batch_matrix_queue.py::BatchMatrixEndToEnd::test_removing_every_faceset_fails_each_remaining_job_explicitly
- app/tests/test_batch_matrix_queue.py::BatchMatrixEndToEnd::test_removing_the_primary_faceset_mid_queue_fails_only_the_jobs_that_use_it
- app/tests/test_batch_matrix_queue.py::BatchMatrixEndToEnd::test_sequential_split_reaches_the_swap_with_the_right_faceset_per_target
- app/tests/test_batch_matrix_queue.py::BatchMatrixStagingJSThroughTheQueue::test_grouped_from_the_real_builder
- app/tests/test_batch_matrix_queue.py::BatchMatrixStagingJSThroughTheQueue::test_matrix_rank1_with_a_smaller_active_bank_reaches_the_second_person
- app/tests/test_batch_matrix_queue.py::BatchMatrixStagingJSThroughTheQueue::test_matrix_targets_with_the_same_filename_run_against_their_own_media
- app/tests/test_batch_matrix_queue.py::BatchMatrixStagingJSThroughTheQueue::test_per_file_matrix_defaults_run_every_target_when_only_one_has_captures
- app/tests/test_batch_matrix_queue.py::BatchMatrixStagingJSThroughTheQueue::test_per_file_matrix_from_the_real_builder
- app/tests/test_batch_matrix_queue.py::BatchMatrixStagingJSThroughTheQueue::test_sequential_recipe_from_the_real_builder
- app/tests/test_batcher_mask_exclusion.py::BatcherYieldsToTheMask::test_batcher_is_reachable_on_stabilized_production_path
- app/tests/test_bench.py::CatalogueFollowsTheSettings::test_an_unpooled_enhancer_is_reported_as_unpooled
- app/tests/test_bench.py::CatalogueFollowsTheSettings::test_codeformer_fp16_catalogue_uses_the_fp16_graph
- app/tests/test_bench.py::CatalogueFollowsTheSettings::test_per_face_stages_scale_with_faces_per_frame
- app/tests/test_bench.py::CatalogueFollowsTheSettings::test_pixel_boost_tiles_are_counted_per_face
- app/tests/test_bench.py::CatalogueFollowsTheSettings::test_workload_modes_compose_the_way_the_api_resolves_them
- app/tests/test_detector_failure_visibility.py::DetectorFailureVisibilityTest::test_api_does_not_report_done_when_detector_admission_failure_is_swallowed
- app/tests/test_distributed_render.py::test_plan_gop_boundaries_and_stream_copy
- app/tests/test_distributed_render.py::test_the_seam_check_passes_a_clean_concat_and_catches_a_missing_frame
- app/tests/test_exception_visibility.py::TestProductionFallbackVisibility::test_no_new_silent_broad_handlers
- app/tests/test_face_reference.py::FaceReferenceTest::test_nearest_pose_is_selected_and_boundary_is_blended
- app/tests/test_fatal_cuda_abort.py::TestStage3ProcessMgrFatalAbort::test_run_stab_parallel_reraises_fatal_worker_error
- app/tests/test_full_benchmark_e2e.py::FullJourneyTests::test_decline_then_apply_later_from_history_alone
- app/tests/test_hardware_fallback_surfacing.py::NvofCreateFailureIsRecorded::test_the_swapper_records_it_too
- app/tests/test_identity_algebra.py::WiringTests::test_process_mgr_resolves_and_applies_the_recipe
- app/tests/test_identity_lab.py::RoutesOverTheRealApp::test_a_bug_is_a_500_not_a_400
- app/tests/test_identity_lab.py::RoutesOverTheRealApp::test_bad_requests_are_400_with_a_reason
- app/tests/test_identity_lab.py::RoutesOverTheRealApp::test_candidates_blend_and_save_round_trip
- app/tests/test_identity_lab.py::RoutesOverTheRealApp::test_legacy_archives_are_usable_and_the_detector_runs_only_when_needed
- app/tests/test_identity_lab.py::RoutesOverTheRealApp::test_saving_twice_never_overwrites
- app/tests/test_identity_stage20_routes.py::ExportRouteTests::test_export_applies_deidentification
- app/tests/test_identity_stage20_routes.py::ExportRouteTests::test_export_at_a_frame_reads_the_keyframe_track
- app/tests/test_identity_stage20_routes.py::ExportRouteTests::test_export_refuses_unknown_or_mixed_recipe_namespaces
- app/tests/test_identity_stage20_routes.py::ExportRouteTests::test_nothing_to_export_is_a_400_with_a_reason
- app/tests/test_identity_stage20_routes.py::ExportRouteTests::test_saving_twice_never_overwrites
- app/tests/test_identity_stage20_routes.py::ExportRouteTests::test_the_exported_vector_is_the_slerp_blend
- app/tests/test_identity_stage20_routes.py::MorphLabStage20Tests::test_deidentify_pushes_the_saved_blend_below_the_bound
- app/tests/test_identity_stage20_routes.py::MorphLabStage20Tests::test_mode_is_validated
- app/tests/test_identity_stage20_routes.py::MorphLabStage20Tests::test_saved_five_way_slerp_is_the_spherical_mean
- app/tests/test_kissing_and_bystander_fixes.py::WiringAndAutoAnglesContactGuardTest::test_auto_angles_filters_face_contact_crops
- app/tests/test_landmark_symmetry.py::InpaintTest::test_strong_yaw_is_refused
- app/tests/test_launcher_activation.py::LauncherActivationTests::test_frontend_build_is_lockfile_strict_and_verified_on_every_path
- app/tests/test_launcher_activation.py::LauncherActivationTests::test_update_follows_the_checked_out_branch_not_main
- app/tests/test_occlusion_wiring.py::OcclusionStateIsStampedTest::test_the_stamp_is_confined_to_the_occluder_family
- app/tests/test_output_range_serving.py::ServingTests::test_full_get_carries_validators
- app/tests/test_output_range_serving.py::ServingTests::test_head_range
- app/tests/test_output_range_serving.py::ServingTests::test_if_range_mismatch_serves_the_whole_new_file
- app/tests/test_output_range_serving.py::ServingTests::test_past_eof_is_416
- app/tests/test_output_range_serving.py::ServingTests::test_range_and_suffix
- app/tests/test_output_range_serving.py::ServingTests::test_revalidation_is_304
- app/tests/test_p1g_asset_privacy.py::FacesetUploadAndThumbBoundsTests::test_library_embedding_cache_invalidates_same_stat_file_replacement
- app/tests/test_p7a_consent_revocation.py::TestConsentRouteTests::test_resume_revalidates_without_reusing_the_route_attestation
- app/tests/test_p7a_consent_revocation.py::TestConsentRouteTests::test_queue_resume_revalidates_without_forwarding_route_attestation
- app/tests/test_p7a_consent_revocation.py::TestConsentRouteTests::test_revocation_after_worker_check_cannot_restart_pipeline
- app/tests/test_p7a_project_consent.py::test_existing_project_start_keeps_the_preflight_render_operation
- app/tests/test_p7a_project_restore_decode_limits.py::test_project_load_checks_source_before_face_extraction
- app/tests/test_p7a_project_restore_decode_limits.py::test_project_load_checks_target_before_entry_or_frame_refresh
- app/tests/test_p7a_project_restore_decode_limits.py::test_project_resume_checks_target_before_dispatch
- app/tests/test_phase12_settings_streamlining.py::RunSwapExecutesTheFixedFlags::test_a_payload_asking_for_the_disk_route_still_streams_in_memory
- app/tests/test_phase12_settings_streamlining.py::RunSwapExecutesTheFixedFlags::test_the_internal_channels_reach_the_pipeline
- app/tests/test_phase_harness_contracts.py::TestEveryTestModuleIsActuallyCollected::test_no_module_hides_its_tests_from_unittest
- app/tests/test_precommit_scratch_guard.py::RepositoryIsClean::test_docs_perf_logs_stay_trackable
- app/tests/test_precommit_scratch_guard.py::RepositoryIsClean::test_new_root_scratch_output_is_ignored
- app/tests/test_precommit_scratch_guard.py::RepositoryIsClean::test_no_scratch_output_is_tracked_at_the_root
- app/tests/test_precommit_scratch_guard.py::RepositoryIsClean::test_the_trt_matrix_harness_that_shared_that_commit_is_kept
- app/tests/test_project_io_nle.py::ProjectIoTests::test_render_project_reaches_the_worker
- app/tests/test_project_io_nle.py::ProjectIoTests::test_render_project_rechecks_inputs_after_runtime_init_before_media_load
- app/tests/test_project_io_nle.py::ProjectIoTests::test_render_project_refuses_scope_before_recovery_or_media_loading
- app/tests/test_project_io_nle.py::ProjectIoTests::test_render_project_refuses_terms_before_project_recovery_or_runtime_work
- app/tests/test_project_io_nle.py::ProjectIoTests::test_render_refusal_does_not_recover_or_rewrite_project_journal
- app/tests/test_project_io_nle.py::ProjectIoTests::test_render_rejects_changed_journal_scope_without_persisting_recovery
- app/tests/test_project_io_nle.py::ProjectIoTests::test_resume_by_checkpoint_id_authorizes_then_reaches_worker
- app/tests/test_queue.py::Runner::test_a_job_that_raises_does_not_kill_the_batch
- app/tests/test_queue.py::Runner::test_a_segment_sets_the_targets_trim_range_before_the_run
- app/tests/test_queue.py::Runner::test_a_target_that_is_gone_fails_that_job_only
- app/tests/test_queue.py::Runner::test_current_job_reports_request_then_ack_and_resumes
- app/tests/test_queue.py::Runner::test_finished_jobs_are_skipped_so_a_restart_resumes
- app/tests/test_queue.py::Runner::test_queue_preserves_source_mapping_values_for_canonical_normalization
- app/tests/test_queue.py::Runner::test_rerender_start_runs_when_the_shared_terms_gate_accepts
- app/tests/test_queue.py::Runner::test_start_runs_when_the_shared_terms_gate_accepts
- app/tests/test_queue.py::Runner::test_the_target_is_resolved_by_name_not_by_a_stored_index
- app/tests/test_queue.py::Runner::test_worker_rechecks_terms_between_jobs_and_preserves_pending_work
- app/tests/test_queue.py::Segments::test_each_job_records_the_files_it_produced
- app/tests/test_queue.py::RunnerLifetime::test_the_current_runner_is_not_retired_by_its_own_token
- app/tests/test_queue.py::BenchmarkAndTheQueueDoNotShareTheGpu::test_the_runner_holds_between_jobs_instead_of_dispatching
- app/tests/test_queue.py::CanonicalLifecycle::test_queued_cancel_isolated_from_other_jobs
- app/tests/test_queue_segments.py::SpecAndPersistence::test_processing_is_on_disk_while_the_render_runs
- app/tests/test_queue_segments.py::VideosThroughTheRunner::test_each_queued_video_survives_output_cleanup_and_template_collisions
- app/tests/test_queue_segments.py::SplitThroughTheRunner::test_a_failed_slice_blocks_the_join_and_keeps_the_finished_ones
- app/tests/test_queue_segments.py::SplitThroughTheRunner::test_every_slice_survives_and_the_join_is_added_beside_them
- app/tests/test_queue_segments.py::SplitThroughTheRunner::test_the_status_channel_saw_each_slice_and_the_join
- app/tests/test_react_launcher_serves_build.py::InstallAndUpdateProduceABuild::test_all_launcher_paths_verify_the_v2_build
- app/tests/test_rotated_pass.py::test_partial_miss_retries_only_the_turn_that_failed
- app/tests/test_runtime_hardening.py::StartupFallbackHardeningTest::test_swap_refuses_a_missing_target_before_creating_a_checkpoint
- app/tests/test_safe_paths.py::Endpoints::test_file_serves_output_and_refuses_everything_else
- app/tests/test_safe_paths.py::Endpoints::test_outputs_route_traversal
- app/tests/test_segment_custody.py::Custody::test_a_failed_slice_can_be_redone_and_the_set_then_joins
- app/tests/test_segment_custody.py::Custody::test_a_missing_slice_file_fails_the_join_and_deletes_nothing
- app/tests/test_segment_custody.py::Custody::test_join_now_rebuilds_a_deleted_join_with_the_sources_own_audio_stream
- app/tests/test_segment_custody.py::Custody::test_rerendering_one_slice_touches_only_that_slice_and_rejoins
- app/tests/test_segment_custody.py::Custody::test_the_duration_check_catches_a_join_that_is_the_wrong_length
- app/tests/test_segment_custody.py::Custody::test_the_matrix_reports_every_slice_its_file_and_the_verified_join
- app/tests/test_selected_face_safety.py::SelectedFaceSafetyTests::test_case_1_swap_endpoint_rejects_before_starting_a_project
- app/tests/test_selected_face_safety.py::SelectedFaceSafetyTests::test_case_2_all_faces_endpoint_still_starts_the_existing_path
- app/tests/test_settings_wiring.py::TestPreviewAndRunAgree::test_preview_extras_are_preview_only
- app/tests/test_settings_wiring.py::TestPreviewAndRunAgree::test_run_extras_are_temporal_or_output_only
- app/tests/test_source_portfolio.py::test_route_source_uses_the_trim_offset_and_the_render_target
- app/tests/test_stage14_async_state.py::PreviewResponses::test_preview_swap_receives_the_canonical_selection
- app/tests/test_stage14_async_state.py::DirectRender::test_render_uses_the_selection_frozen_at_post_time_not_later_ui_state
- app/tests/test_stage14_async_state.py::QueueSelection::test_legacy_rank_addressed_job_still_dispatches
- app/tests/test_stage14_async_state.py::QueueSelection::test_mapping_change_after_queueing_does_not_reach_the_job
- app/tests/test_stage14_async_state.py::QueueSelection::test_removed_person_invalidates_the_job_explicitly
- app/tests/test_stage14_async_state.py::QueueSelection::test_removed_source_invalidates_the_job_explicitly
- app/tests/test_stage14_async_state.py::QueueSelection::test_worker_renders_the_queued_selection_after_the_ui_moved_on
- app/tests/test_stage15_identity_audit.py::ProjectSourceIdentitySurvivesRestore::test_restore_reuses_the_recorded_id_for_image_sources
- app/tests/test_stage3_dfm_adapter.py::test_feed_is_bgr_nhwc
- app/tests/test_stage5b_expression_restorer.py::test_the_smoother_damps_jitter_passes_a_blink_and_resets_on_a_gap
- app/tests/test_stage5b_restorer_chain.py::test_the_chain_feeds_restorer_2_restorer_1s_output_and_rescales_to_the_swap_crop
- app/tests/test_stage_telemetry_and_busy.py::DeferredHash::test_finalize_inputs_does_not_hash_a_file_twice
- app/tests/test_target_media_isolation.py::TargetMediaIsolation::test_final_processing_request_is_bound_to_selected_media_context
- app/tests/test_target_path_resolution.py::TargetPathResolution::test_add_path_accepts_a_pinokio_temp_drop
- app/tests/test_temporal_identity.py::TemporalIdentityTest::test_runtime_hooks_are_present_without_changing_default_switches
- app/tests/test_ui2_integration.py::UIIntegration::test_both_ui_entry_points_are_shipped_in_this_checkout
- app/tests/test_update_lock.py::UpdateActivityLeaseTests::test_active_runtime_lease_blocks_source_activation
- app/tests/test_update_lock.py::UpdateActivityLeaseTests::test_direct_render_holds_lease_through_start_and_cleans_project_on_refusal
- app/tests/test_update_lock.py::UpdateActivityLeaseTests::test_direct_render_update_first_refuses_before_project_checkpoint
- app/tests/test_update_lock.py::UpdateActivityLeaseTests::test_job_admission_after_update_preflight_is_fenced
- app/tests/test_update_lock.py::UpdateActivityLeaseTests::test_queue_render_first_fences_update_until_job_status_is_written
- app/tests/test_update_lock.py::UpdateActivityLeaseTests::test_queue_update_first_keeps_job_queued_and_does_not_run
- app/tests/test_update_manager.py::UpdateManagerTests::test_apply_does_not_report_success_before_post_health
- app/tests/test_update_manager.py::UpdateManagerTests::test_apply_refuses_unsigned_candidate_even_when_compatibility_is_safe
- app/tests/test_update_manager.py::UpdateManagerTests::test_apply_stages_and_activates_the_reported_immutable_sha
- app/tests/test_update_manager.py::UpdateManagerTests::test_interrupted_package_mutation_rolls_back_source_but_requires_repair
- app/tests/test_update_manager.py::UpdateManagerTests::test_interrupted_post_activation_transaction_rolls_back_once
- app/tests/test_update_manager.py::UpdateManagerTests::test_non_safe_apply_candidate_emits_failure_marker
- app/tests/test_update_manager.py::UpdateManagerTests::test_package_failure_without_snapshot_persists_recovery_required
- app/tests/test_update_manager.py::UpdateManagerTests::test_pinokio_post_step_failure_emits_marker_and_attempts_rollback
- app/tests/test_update_manager.py::UpdateManagerTests::test_post_update_mutation_marker_is_durable_before_install_step
- app/tests/test_update_manager.py::UpdateManagerTests::test_repair_complete_clears_recovery_only_after_install_and_health_proof
- app/tests/test_update_manager.py::UpdateManagerTests::test_unexpected_post_activation_error_rolls_back_and_emits_failure_marker
- app/tests/test_update_manifest_head.py::HeadManifestTests::test_a_foreign_manifest_is_rejected_against_head_tree
- app/tests/test_update_manifest_head.py::HeadManifestTests::test_every_sensitive_file_hash_matches_head_tree
- app/tests/test_update_manifest_head.py::HeadManifestTests::test_head_manifest_does_not_admit_unsigned_candidate
- app/tests/test_update_manifest_head.py::HeadManifestTests::test_head_manifest_is_committed_and_generated
- tests/test_benchmark_runner.py::test_dry_run_60_frames
- tests/test_benchmark_runner.py::test_subprocess_failure_handling
- tests/test_interacting_faces_and_occlusions.py::TestInteractingFacesAndOcclusion::test_insightface_face_missing_attributes_never_raise_typeerror
- tests/test_nvof_pipeline.py::NvofPipelineTest::test_auto_tier_prefers_nvof_then_cuda_then_dis
- tests/test_nvof_pipeline.py::NvofPipelineTest::test_motion_vectors_are_finite_for_three_frames_in_every_tier
- tests/test_recognition_pipeline.py::TestStructure::test_at_least_one_model_is_installed
- tests/test_stage0_benchmark.py::test_csv_export_schema
- tests/test_stage22_nle_vfx_provenance.py::TestStage22CryptographicProvenance::test_png_metadata_embedding_and_extraction
- tests/test_stage22_nle_vfx_provenance.py::TestStage22CryptographicProvenance::test_zero_external_network_calls
- tests/test_stage27_preflight_linter_flamegraph_workstation.py::TestStage27PreFlightLinter::test_target_faces_info_dimensions
- tests/test_stage3_adaptive_detector.py::TestAdaptiveDetector::test_difficult_face_profile_and_small_face
- tests/test_stage6_restore_ultra.py::TestAdaptiveRestorationStrength::test_profile_yaw_attenuates_eye_clarity
- tests/test_stereo_epipolar_disparity.py::TestEpipolarGeometricCoupling::test_roll_angle_synchronization
- tests/test_ui_v2_api_contract.py::test_history_and_project_reload_markers_facesets_and_restorers[beginning]
- tests/test_ui_v2_api_contract.py::test_history_and_project_reload_markers_facesets_and_restorers[after_first_restorer]
- tests/test_ui_v2_api_contract.py::test_history_and_project_reload_markers_facesets_and_restorers[after_second_restorer]
- tests/test_ui_v2_api_contract.py::test_batch_http_keeps_all_ui_segments_and_joins_audio
- tests/test_ultramax_e2e.py::TestImageQualityMetrics::test_fidelity_sensitivity_to_distortions
- tests/test_v5_stage_ledger.py::test_git_path_reconciliation_includes_dirty_and_untracked_but_omits_ignored
- tests/test_v5_stage_ledger.py::test_ledger_validator_rejects_git_changes_missing_from_receipts
- tests/test_v5_stage_ledger.py::test_receipt_cannot_claim_unchanged_or_nonexistent_git_paths
- tests/test_v5_stage_ledger.py::test_deferred_paths_hash_bind_added_modified_and_deleted_worktree_state
- tests/test_v5_stage_ledger.py::test_deferred_paths_reject_stale_hashes_duplicates_overlap_and_past_owners
- face_engine/tests/test_boosted.py::test_feather_erodes_then_blurs_within_unit_range

## All four setup error node IDs

- face_engine/tests/test_pipeline.py::test_roi_warp_equals_full_frame_warp
- face_engine/tests/test_pipeline.py::test_paste_back_round_trip
- face_engine/tests/test_pipeline.py::test_paste_back_changes_only_where_the_mask_is_on
- face_engine/tests/test_pipeline.py::test_uint8_paste_matches_the_float_path

## Observed setup error

All four setup errors originate from the face_engine/tests/test_pipeline.py module fixture. It calls registry.ensure with scrfd_10g_bnkps. ModelRegistry.ensure rejects the asset because strict-free artifact admission reports P1A disposition BLOCKED_UNKNOWN; strict-free rights are not qualified. This is a rights gate outcome, not proof that detector inference ran or failed. Keep the rights gate intact; classify the test as unavailable only if the playbook and rights record support that disposition.

The full run inherited GIT_CONFIG_* variables. That is a possible explanation for some Git-related failures only; it does not explain the other failures without focused reproduction. Several tests in this broad run differ from their isolated result, including the UI API contract file, so preserve the failure evidence and investigate order/environment interactions.

Do not use this list to edit assertions blindly. Reproduce focused groups, identify the production/test contract, and record each fix or supported UNVERIFIED disposition in the next checkpoint.
