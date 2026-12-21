import json
from pathlib import Path


ROOT = Path(__file__).parents[1]
MANIFEST = ROOT / "docs/audits/2027-v5/evidence/v5-stage-manifest.json"
REGRESSION_BENCHMARK = (
    "python run.py --benchmark --benchmark-mode regression "
    "--benchmark-frames 600 --benchmark-threads 20"
)


def stage(manifest, stage_id):
    return next(item for item in manifest["stages"] if item["id"] == stage_id)


def test_p8_manifest_commands_match_current_paths_and_playbook():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))

    p8b = stage(manifest, "P8B")
    p8b_command = next(item for item in p8b["required_commands"]
                       if item["id"] == "P8B.resource-tests")
    p8b_text = p8b_command["allowed_commands"][0]
    assert "tests/test_stage11_vram_ram_management.py" in p8b_text
    assert "tests/test_stage15_runtime_scheduler.py" in p8b_text
    assert "app/tests/test_stage11_vram_ram_management.py" not in p8b_text
    assert "app/tests/test_stage15_runtime_scheduler.py" not in p8b_text
    for relative_path in (
        "tests/test_stage11_vram_ram_management.py",
        "tests/test_stage15_runtime_scheduler.py",
        "app/tests/test_stage14_trt_vram_queues.py",
        "app/tests/test_hardware_streamer.py",
        "app/tests/test_gpu_stage_locks.py",
        "app/tests/test_gpu_recovery.py",
        "app/tests/test_performance_optimizations.py",
    ):
        assert (ROOT / relative_path).is_file(), relative_path

    for stage_id, command_id, check_ids in (
        ("P8E", "P8E.regression-benchmark",
         ("P8E.counterbalanced-performance", "P8E.pressure-soak-review")),
        ("P8G", "P8G.regression-benchmark",
         ("P8G.production-gates", "P8G.physical-release-matrix")),
    ):
        spec = stage(manifest, stage_id)
        command = next(item for item in spec["required_commands"]
                       if item["id"] == command_id)
        assert command["allowed_commands"] == [REGRESSION_BENCHMARK]
        assert command["mandatory"] is True
        assert command["cwd"] == "repo root"
        for check_id in check_ids:
            check = next(item for item in spec["check_contracts"]
                         if item["id"] == check_id)
            assert command_id in check["required_command_ids"]
            if check_id == "P8E.counterbalanced-performance":
                # Null-control and A/B/BA results remain a separate evidence artifact.
                assert check["evidence_kind"] == "artifact"
