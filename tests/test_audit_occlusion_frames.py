from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "audit_occlusion_frames.py"
spec = importlib.util.spec_from_file_location("audit_occlusion_frames", SCRIPT)
audit = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(audit)


class _NoFaceAnalyzer:
    def __init__(self, _device: str):
        pass

    def detect(self, _frame: np.ndarray) -> list[dict]:
        return []


def test_dry_run_schemas_describe_manifest_and_telemetry():
    schemas = audit._json_schemas()
    assert schemas["cluster_manifest"]["properties"]["schema"]["const"] == audit.CLUSTER_SCHEMA
    assert schemas["cluster_manifest"]["properties"]["clusters"]["additionalProperties"]["properties"]["frames"]
    assert schemas["telemetry"]["properties"]["frames"]["oneOf"]
    assert "frames" not in schemas["cluster_manifest"]["properties"]["clusters"]["additionalProperties"].get("required", [])
    assert schemas["telemetry"]["$defs"]["frame_record"]["allOf"][1]["required"] == ["frame_idx"]
    assert schemas["telemetry"]["$defs"]["track"]["properties"]["output_embedding"]


def test_audited_frame_count_asserts_on_truncation():
    with pytest.raises(AssertionError):
        audit.assert_frame_count([0, 1], 3)


def test_telemetry_jsonl_without_header_keeps_first_frame(tmp_path: Path):
    path = tmp_path / "trace.jsonl"
    path.write_text(json.dumps({"frame_idx": 0, "tracks": {"Cluster_A": {"output_embedding": [1, 0]}}}) + "\n",
                    encoding="utf-8")
    records = audit.load_records(path, audit.TELEMETRY_SCHEMA)
    assert records["_frames"][0]["tracks"]["Cluster_A"]["output_embedding"] == [1, 0]


def test_dropout_detects_unswapped_frame_in_swapped_clip():
    dropped, metrics = audit.identity_dropout([1, 0], [1, 0], [0, 1], [1, 0], 0.2)
    assert dropped
    assert metrics["target_gain"] == 0.0


def test_cross_track_switch_detects_track_a_and_b_embedding_exchange():
    assert audit.cross_track_id_switch(0.2, 0.9)
    assert not audit.cross_track_id_switch(0.9, 0.2)


def test_phase_a_bleed_ignores_threshold_noise_and_two_pixel_boundary():
    source = np.zeros((24, 24, 3), np.uint8)
    output = source.copy()
    bbox = [2, 2, 22, 22]
    output[2:22, 2:22] = 2
    quiet = audit.measure_bleed(source, output, bbox)
    assert quiet["mask_source"] == "bbox_inset_fallback"
    assert quiet["mean_abs_delta"] <= audit.BLEED_LIMIT

    output[2:4, 2:22] = 100  # boundary pixels are excluded by the two-pixel inset
    boundary_only = audit.measure_bleed(source, output, bbox)
    assert boundary_only["mean_abs_delta"] <= audit.BLEED_LIMIT

    output[8:12, 8:12] = 3
    mutated = audit.measure_bleed(source, output, bbox)
    assert mutated["mean_abs_delta"] > audit.BLEED_LIMIT


def test_flicker_and_landmark_jump_detect_injected_spikes():
    source = np.zeros((48, 48, 3), np.uint8)
    out_prev = source.copy()
    out_now = source.copy()
    out_now[12:32, 12:32] = 80
    flicker = audit._flow_flicker(source, source, out_prev, out_now, [8, 8, 40, 40])
    assert flicker is not None and flicker > audit.FLICKER_LIMIT

    before = [[10, 10], [30, 10], [20, 20], [15, 30], [25, 30]]
    after = [[25, 10], [45, 10], [35, 20], [30, 30], [40, 30]]
    jump = audit.landmark_jump_iod(before, after)
    assert jump is not None and jump > audit.LANDMARK_JUMP_LIMIT_IOD
    assert audit.yaw_from_5pt([[10, 10], [30, 10], [25, 20], [12, 30], [28, 30]]) == pytest.approx(30)


def test_ledger_marks_single_unswapped_frame_in_synthetic_clip(tmp_path: Path):
    source, output = tmp_path / "source.avi", tmp_path / "processed.avi"
    frames = [np.full((48, 48, 3), 20, np.uint8) for _ in range(3)]
    out_frames = [frame.copy() for frame in frames]
    out_frames[0][8:30, 8:30] = 70
    out_frames[2][8:30, 8:30] = 70
    for path, sequence in ((source, frames), (output, out_frames)):
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 5.0, (48, 48))
        assert writer.isOpened()
        for frame in sequence:
            writer.write(frame)
        writer.release()
    manifest = {"schema": audit.CLUSTER_SCHEMA,
                "target_embeddings": {"Synth_A": [0, 1]},
                "clusters": {"Cluster_A": {"source_centroid": [1, 0], "frames": {
                    str(idx): {"bbox": [8, 8, 30, 30], "visible": True, "embedding": [1, 0]}
                    for idx in range(3)}},
                             "Cluster_B": {"source_centroid": [0, 1], "frames": {
                    str(idx): {"visible": False} for idx in range(3)}}}}
    telemetry = {"schema": audit.TELEMETRY_SCHEMA,
                 "frames": [{"frame_idx": idx, "tracks": {"Cluster_A": {
                     "output_bbox": [8, 8, 30, 30],
                     "output_embedding": [1, 0] if idx == 1 else [0, 1]}}}
                            for idx in range(3)]}
    manifest_path, telemetry_path = tmp_path / "clusters.json", tmp_path / "telemetry.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    telemetry_path.write_text(json.dumps(telemetry), encoding="utf-8")

    code = audit.main(["--source", str(source), "--output", str(output), "--out-dir", str(tmp_path / "audit"),
                       "--mode", "phase_a", "--cluster-manifest", str(manifest_path),
                       "--telemetry", str(telemetry_path), "--skip-sbs"])

    ledger = json.loads((tmp_path / "audit" / "source.audit.json").read_text(encoding="utf-8"))
    dropout_frames = [row["frame_idx"] for row in ledger["frames"]
                      if any(flag["category"] == "track_or_processing_dropout" for flag in row["flags"])]
    assert code == 2
    assert ledger["audited_frames"] == [0, 1, 2]
    assert dropout_frames == [1]


def _write_png(path: Path, value: int) -> None:
    ok, data = cv2.imencode(".png", np.full((24, 24, 3), value, np.uint8))
    assert ok
    data.tofile(str(path))


def test_batch_excludes_named_file(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(audit, "AppFaceAnalyzer", _NoFaceAnalyzer)
    sources, outputs, out_dir = tmp_path / "sources", tmp_path / "outputs", tmp_path / "audit"
    sources.mkdir()
    outputs.mkdir()
    _write_png(sources / "z1.png", 10)
    _write_png(outputs / "z1.png", 11)
    (sources / "z2.mp4").write_bytes(b"this excluded file must never be opened")
    (outputs / "z2.mp4").write_bytes(b"this output must never be opened")
    code = audit.main(["--source-dir", str(sources), "--output-dir", str(outputs), "--out-dir", str(out_dir),
                       "--mode", "baseline", "--exclude-files", "z2.mp4", "--skip-sbs"])
    assert code == 0
    folder = json.loads((out_dir / "summary_all.json").read_text(encoding="utf-8"))
    assert [Path(item["source"]).name for item in folder["audited_files"]] == ["z1.png"]
    assert "z2.mp4" in folder["excluded_files"]
    assert not (out_dir / "z2.audit.json").exists()


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg tools unavailable")
def test_unicode_video_contact_sheet_sbs_and_audio_parity(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(audit, "AppFaceAnalyzer", _NoFaceAnalyzer)
    source = tmp_path / "portrait_🧪_input.mp4"
    output = tmp_path / "portrait_🧪_processed.mp4"
    out_dir = tmp_path / "audit_🧪"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
                    "testsrc=size=64x48:rate=10:duration=0.6", "-f", "lavfi", "-i",
                    "sine=frequency=440:sample_rate=44100:duration=0.6", "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(source)], check=True)
    shutil.copy2(source, output)

    code = audit.main(["--source", str(source), "--output", str(output), "--out-dir", str(out_dir),
                       "--mode", "baseline", "--max-contact-rows", "4"])

    stem = source.stem
    audit_path = out_dir / f"{stem}.audit.json"
    contact = out_dir / "contact_sheets" / f"{stem}_sheet_01.png"
    sbs = out_dir / "side_by_side" / f"{stem}_sbs.mp4"
    ledger = json.loads(audit_path.read_text(encoding="utf-8"))
    assert code == 0
    assert len(ledger["audited_frames"]) == ledger["summary"]["total_frames"]
    assert ledger["summary"]["media_parity"]["frame_count_match"]
    assert ledger["summary"]["media_parity"]["audio_parity"]
    assert ledger["summary"]["media_parity"]["source_audio_codec"]
    assert contact.is_file() and cv2.imdecode(np.fromfile(str(contact), np.uint8), cv2.IMREAD_COLOR) is not None
    assert sbs.is_file()
    sbs_probe = audit._ffprobe(sbs)
    assert sbs_probe["has_audio"]
    assert sbs_probe["audio_codec"] == audit._ffprobe(source)["audio_codec"]
    assert sbs_probe["frame_count"] == ledger["summary"]["total_frames"]


def test_still_image_audit_has_one_audited_frame(tmp_path: Path):
    source, output = tmp_path / "still_source.png", tmp_path / "still_output.png"
    _write_png(source, 20)
    _write_png(output, 20)
    result = audit.audit_file(source, output, tmp_path / "still_audit", mode="baseline", skip_sbs=True)
    ledger = json.loads((tmp_path / "still_audit" / "still_source.audit.json").read_text(encoding="utf-8"))
    assert result["total_frames"] == 1
    assert ledger["audited_frames"] == [0]
    assert ledger["frames"][0]["frame_idx"] == 0


def test_phase_b_ledger_detects_cross_track_identity_switch():
    source = np.zeros((40, 48, 3), np.uint8)
    telemetry = {"_frames": {0: {"tracks": {
        "Cluster_A": {"output_bbox": [2, 2, 18, 18], "output_embedding": [1, 0]},
        "Cluster_B": {"output_bbox": [28, 2, 44, 18], "output_embedding": [0, 1]}}}}}
    manifest = {"clusters": {"Cluster_A": {"source_centroid": [1, 0]},
                             "Cluster_B": {"source_centroid": [0, 1]}}}
    source_tracks = {"Cluster_A": {"bbox": [2, 2, 18, 18], "embedding": [1, 0]},
                     "Cluster_B": {"bbox": [28, 2, 44, 18], "embedding": [0, 1]}}
    row = audit._metric_row(0, source, source, [], [], source_tracks, manifest, telemetry,
                            "phase_b", np.array([0, 1]), np.array([1, 0]), {})
    switched = [flag["track"] for flag in row["flags"]
                if flag["category"] == "cross_track_id_switch"]
    assert switched == ["Cluster_A", "Cluster_B"]


def test_phase_a_bleed_gate_covers_subject_b_and_every_extra_subject():
    source = np.zeros((40, 60, 3), np.uint8)
    output = source.copy()
    output[2:18, 28:44] = 30
    output[20:36, 28:44] = 30
    manifest = {"clusters": {name: {"source_centroid": [1, 0]} for name in
                              ("Cluster_A", "Cluster_B", "Subject_C")},
                "_frames": {0: {"tracks": {
                    "Cluster_A": {"bbox": [2, 2, 18, 18], "visible": True, "embedding": [1, 0]},
                    "Cluster_B": {"bbox": [28, 2, 44, 18], "visible": True, "embedding": [0, 1]},
                    "Subject_C": {"bbox": [28, 20, 44, 36], "visible": True, "embedding": [1, 0]}}}}}
    row = audit._metric_row(0, source, output, [], [], {}, manifest, {"_frames": {}},
                            "phase_a", None, None, {})
    bleed_tracks = [flag["track"] for flag in row["flags"]
                    if flag["category"] == "phase_a_foreground_bleed"]
    assert bleed_tracks == ["Cluster_B", "Subject_C"]
