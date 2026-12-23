"""Every finished file the app writes into the output folder can be opened, and says truthfully what it is (P7B)."""
import io
import os
import subprocess
import sys
import threading
from pathlib import Path
from unittest.mock import patch

import pytest
from starlette.testclient import TestClient

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "app"))
os.environ.setdefault("ROOP_REACT_CLIENT", "1")

import api  # noqa: E402
import routes_export  # noqa: E402
import roop.globals as roop_globals  # noqa: E402
from roop.provenance_v2 import publish_local_receipt  # noqa: E402

cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")


@pytest.fixture
def app_out(tmp_path, monkeypatch):
    """An output folder and a signing key that are both this test's own."""
    out = tmp_path / "output"
    out.mkdir()
    monkeypatch.setattr(roop_globals, "output_path", str(out))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "keys"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "keys"))
    with patch.object(api, "_terms_refusal", return_value=None):
        yield TestClient(api.app), out


def _png(path):
    cv2.imwrite(str(path), np.full((64, 96, 3), 40, dtype=np.uint8))
    return path


def test_an_extras_result_can_be_opened(app_out):
    client, _ = app_out
    data = cv2.imencode(".png", np.full((64, 96, 3), 40, dtype=np.uint8))[1].tobytes()
    with patch("ui.main.prepare_environment"):
        made = client.post("/api/extras/apply", files={"file": ("plain.png", io.BytesIO(data), "image/png")})
    assert made.status_code == 200, made.text
    got = client.get(made.json()["url"])
    assert got.status_code == 200, got.text
    assert got.headers["X-Roop-Provenance"] == "VERIFIED_TRUSTED_KEY_AND_CONTENT"


def _export(client, source):
    def fake_export(src, dest, w, h):
        _png(Path(dest))
        return True

    with patch.object(routes_export, "export_preset", side_effect=fake_export):
        return client.post("/api/export/apply", json={"source": source, "preset": "square_1x1"})


def test_a_platform_export_can_be_opened(app_out):
    client, out = app_out
    source = _png(out / "swap.png")
    publish_local_receipt(str(source), disclosure="synthetic", generator_version="t")
    made = _export(client, "swap.png")
    assert made.status_code == 200, made.text
    got = client.get(made.json()["url"])
    assert got.status_code == 200, got.text


def test_an_export_does_not_sign_over_a_file_that_fails_its_check(app_out):
    client, out = app_out
    source = _png(out / "swap.png")
    publish_local_receipt(str(source), disclosure="synthetic", generator_version="t")
    with open(source, "ab") as fh:
        fh.write(b"changed")
    made = _export(client, "swap.png")
    assert made.status_code == 409, made.text
    assert sorted(p.name for p in out.iterdir() if p.suffix == ".png") == ["swap.png"]


def _clip(path, frames=10):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (96, 64))
    for i in range(frames):
        writer.write(np.full((64, 96, 3), 20 * i, dtype=np.uint8))
    writer.release()
    publish_local_receipt(str(path), disclosure="synthetic", generator_version="t")
    return path


def _concat(client, out, a, b):
    import routes_queue

    jobs = {"a": {"id": "a", "outputs": [str(a)]}, "b": {"id": "b", "outputs": [str(b)]}}
    with patch.object(routes_queue, "_find", side_effect=jobs.get):
        return client.post("/api/queue/join", json={"ids": ["a", "b"], "name": "both"})


def test_joined_clips_can_be_opened(app_out):
    client, out = app_out
    made = _concat(client, out, _clip(out / "a.mp4"), _clip(out / "b.mp4"))
    assert made.status_code == 200, made.text
    got = client.get(made.json()["url"])
    assert got.status_code == 200, got.text


def test_a_changed_part_is_not_joined_into_a_signed_file(app_out):
    client, out = app_out
    a, b = _clip(out / "a.mp4"), _clip(out / "b.mp4")
    with open(b, "ab") as fh:
        fh.write(b"changed")
    made = _concat(client, out, a, b)
    assert made.status_code == 409, made.text
    assert not (out / "both.mp4").exists()


def test_a_split_render_join_can_be_opened(app_out, monkeypatch):
    import routes_queue
    from roop import segment_output

    client, out = app_out
    paths = [str(_clip(out / "s1.mp4")), str(_clip(out / "s2.mp4"))]
    specs = [segment_output.SegmentSpec("g", i + 1, 2, 1 + 10 * i, 10 + 10 * i) for i in range(2)]
    jobs = [{"id": str(i), "state": "COMPLETED", "target_name": "clip", "payload": {}} for i in range(2)]
    monkeypatch.setattr(routes_queue, "_group_pairs_locked", lambda _g: list(zip(jobs, specs)))
    monkeypatch.setattr(routes_queue, "_segment_path", lambda job, spec: paths[spec.index - 1])
    monkeypatch.setattr(routes_queue, "_target_entry_for", lambda _job: (None, 20, 10.0))
    monkeypatch.setattr(routes_queue, "_save", lambda: None)
    result = routes_queue._join_group("g")
    assert result["ok"], result
    got = client.get("/outputs/" + os.path.basename(result["output"]))
    assert got.status_code == 200, got.text


# ── Receipts and keys ─────────────────────────────────────────────────────

from roop import provenance_v2  # noqa: E402
import routes_output  # noqa: E402


def _signed(out, name="swap.png"):
    path = _png(out / name)
    publish_local_receipt(str(path), disclosure="synthetic", generator_version="t")
    return str(path)


def _status(path):
    return routes_output.verify_output_provenance(path)["status"]


def test_a_truncated_and_a_re_encoded_file_are_both_reported_changed(app_out):
    _, out = app_out
    path = _signed(out)
    data = Path(path).read_bytes()
    Path(path).write_bytes(data[:-5])
    assert _status(path) == "CONTENT_MISMATCH"
    clip = str(_clip(out / "c.mp4"))
    reader = cv2.VideoCapture(clip)
    writer = cv2.VideoWriter(str(out / "again.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (96, 64))
    while True:
        ok, frame = reader.read()
        if not ok:
            break
        writer.write(frame)
    reader.release(), writer.release()
    os.replace(out / "again.mp4", clip)
    assert _status(clip) == "CONTENT_MISMATCH"


def test_a_new_key_keeps_old_files_trusted_and_a_revoked_key_does_not(app_out):
    _, out = app_out
    old = _signed(out, "old.png")
    key = provenance_v2.local_signing_key_path()
    os.replace(key, str(key) + ".backup")               # rotation: move the key aside
    new = _signed(out, "new.png")
    assert key.read_bytes() != Path(str(key) + ".backup").read_bytes()
    assert _status(old) == _status(new) == "VERIFIED_TRUSTED_KEY_AND_CONTENT"
    current = provenance_v2.key_id_for_public_key(provenance_v2.public_key_bytes(key.read_bytes()))
    provenance_v2.revoke_key(current)
    assert _status(new) == "VERIFIED_UNTRUSTED_KEY_CONTENT"
    after = _signed(out, "after.png")                    # a revoked key is not used again
    assert _status(after) == "VERIFIED_TRUSTED_KEY_AND_CONTENT"
    assert _status(old) == "VERIFIED_TRUSTED_KEY_AND_CONTENT" and _status(new) == "VERIFIED_UNTRUSTED_KEY_CONTENT"


def test_a_damaged_key_file_does_not_block_checking(app_out):
    _, out = app_out
    path = _signed(out)
    key = provenance_v2.local_signing_key_path()
    key.write_bytes(b"")
    assert _status(path) == "VERIFIED_TRUSTED_KEY_AND_CONTENT"
    with pytest.raises(ValueError, match="provenance-v2-ed25519.key"):
        _signed(out, "next.png")


def test_a_receipt_with_two_schema_fields_is_not_taken_for_an_old_one(app_out):
    client, out = app_out
    path = _signed(out)
    receipt = Path(path + ".provenance.json")
    text = receipt.read_text(encoding="utf-8").rstrip()[:-1]
    receipt.write_text(text + ', "schema": "roop.provenance.v1"}', encoding="utf-8")
    assert _status(path) == "INVALID_SIGNATURE"
    assert client.get("/outputs/swap.png").status_code == 409


def test_a_job_record_signed_by_another_key_cannot_loop_or_vouch(app_out, monkeypatch):
    _, out = app_out
    path = _signed(out)
    with open(path, "ab") as fh:
        fh.write(b"changed")
    other = provenance_v2.new_signing_key()
    with monkeypatch.context() as patched:
        patched.setattr(provenance_v2, "load_or_create_local_key", lambda *a: other)
        provenance_v2.prepare_local_transaction([path], disclosure="x", generator_version="t")
    before = Path(path + ".provenance.json").read_bytes()
    assert _status(path) != "VERIFIED_TRUSTED_KEY_AND_CONTENT"
    assert _status(path) not in routes_output._VERIFIABLE_OUTPUT_STATUSES
    assert Path(path + ".provenance.json").read_bytes() == before


def test_checking_a_changed_file_leaves_its_receipt_alone(app_out):
    _, out = app_out
    path = str(_png(out / "job.png"))
    provenance_v2.publish_local_transaction([path], disclosure="synthetic", generator_version="t")
    before = Path(path + ".provenance.json").read_bytes()
    with open(path, "ab") as fh:
        fh.write(b"changed")
    assert _status(path) == "CONTENT_MISMATCH"
    assert Path(path + ".provenance.json").read_bytes() == before


def test_a_picture_without_a_watermark_does_not_report_one():
    sys.path.insert(0, str(_ROOT))
    from face_engine.pipeline.provenance import verify_frequency_watermark

    y, x = np.mgrid[0:128, 0:128]
    plain = cv2.merge([np.uint8((np.sin(x / 8.0) + np.cos(y / 8.0) + 2.0) * 50)] * 3)
    noise = np.random.default_rng(1).integers(0, 256, (128, 128, 3), dtype=np.uint8)
    for image in (plain, noise, np.zeros((128, 128, 3), dtype=np.uint8)):
        assert not verify_frequency_watermark(image, b"ROOP_STAGE22_PROVENANCE_HMAC_123")


def test_the_old_record_inside_a_video_is_not_called_valid(tmp_path, monkeypatch):
    sys.path.insert(0, str(_ROOT))
    from face_engine.pipeline import provenance as old

    video = tmp_path / "v.mp4"
    video.write_bytes(b"not really a video")
    manifest = old.create_provenance_manifest("0" * 64, secret_key=b"k" * 32)
    monkeypatch.setattr(old, "_read_video_provenance", lambda _p: manifest)
    valid, _, reason = old.extract_and_verify_file(str(video), secret_key=b"k" * 32)
    assert not valid and "content" in reason


# ── Found by the second review ────────────────────────────────────────────

def _current_key_id():
    return provenance_v2.key_id_for_public_key(
        provenance_v2.public_key_bytes(provenance_v2.local_signing_key_path().read_bytes()))


@pytest.mark.parametrize("damage", ['{"trusted": [', '{"revoked": null}', '[]'])
def test_a_damaged_trust_list_does_not_bring_a_revoked_key_back(app_out, damage):
    _, out = app_out
    path = _signed(out)
    provenance_v2.revoke_key(_current_key_id())
    provenance_v2.local_signing_key_path().with_name("provenance-v2-trusted.json").write_text(damage)
    assert _status(path) == "VERIFIED_UNTRUSTED_KEY_CONTENT"
    with pytest.raises(ValueError, match="provenance-v2-trusted.json"):
        _signed(out, "next.png")


def test_a_revoked_key_does_not_finish_an_interrupted_signing(app_out):
    _, out = app_out
    path = str(_png(out / "job.png"))
    provenance_v2.prepare_local_transaction([path], disclosure="synthetic", generator_version="t")
    provenance_v2.revoke_key(_current_key_id())
    assert _status(path) not in routes_output._CONTENT_VERIFIED_STATUSES
    assert not os.path.exists(path + ".provenance.json")


def test_a_copy_of_a_file_signed_by_an_unknown_key_is_not_signed(app_out, monkeypatch):
    client, out = app_out
    source = _png(out / "swap.png")
    with monkeypatch.context() as patched:
        other = provenance_v2.new_signing_key()
        patched.setattr(provenance_v2, "load_or_create_local_key", lambda *a: other)
        publish_local_receipt(str(source), disclosure="synthetic", generator_version="t")
    assert _status(str(source)) == "VERIFIED_UNTRUSTED_KEY_CONTENT"
    made = _export(client, "swap.png")
    assert made.status_code == 409, made.text


def test_a_part_changed_while_being_joined_is_not_signed_over(app_out, monkeypatch):
    client, out = app_out
    a, b = _clip(out / "a.mp4"), _clip(out / "b.mp4")
    real = subprocess.run

    def change_then_join(cmd, *args, **kwargs):
        if "concat" in cmd:
            with open(b, "ab") as fh:
                fh.write(b"changed")
        return real(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", change_then_join)
    made = _concat(client, out, a, b)
    assert made.status_code == 500 and "b.mp4" in made.json()["message"], made.text
    assert client.get("/outputs/both.mp4").status_code == 409


def test_another_keys_job_record_does_not_replace_a_receipt(app_out, monkeypatch):
    _, out = app_out
    path = _signed(out)
    mine = Path(path + ".provenance.json").read_bytes()
    with open(path, "ab") as fh:
        fh.write(b"changed")
    other = provenance_v2.new_signing_key()
    with monkeypatch.context() as patched:
        patched.setattr(provenance_v2, "load_or_create_local_key", lambda *a: other)
        provenance_v2.publish_local_transaction([path], disclosure="x", generator_version="t")
    Path(path + ".provenance.json").write_bytes(mine)
    assert _status(path) == "CONTENT_MISMATCH"
    assert Path(path + ".provenance.json").read_bytes() == mine


def test_checks_at_the_same_time_all_agree_while_a_receipt_is_restored(app_out):
    _, out = app_out
    path = str(_png(out / "job.png"))
    provenance_v2.publish_local_transaction([path], disclosure="synthetic", generator_version="t")
    seen = []
    for _ in range(30):
        os.remove(path + ".provenance.json")
        threads = [threading.Thread(target=lambda: seen.append(_status(path))) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    assert set(seen) == {"VERIFIED_TRUSTED_KEY_AND_CONTENT"} and len(seen) == 120


def test_a_receipt_someone_is_reading_is_restored_a_moment_later(app_out, monkeypatch):
    """Windows refuses to replace an open file. Two checks at once then reported "verifier unavailable"."""
    _, out = app_out
    path = str(_png(out / "job.png"))
    provenance_v2.publish_local_transaction([path], disclosure="synthetic", generator_version="t")
    os.remove(path + ".provenance.json")
    real, refused = os.replace, []

    def replace(src, dst):
        if str(dst) == path + ".provenance.json" and len(refused) < 3:
            refused.append(dst)
            raise PermissionError(13, "in use", dst)
        return real(src, dst)
    monkeypatch.setattr(os, "replace", replace)
    assert _status(path) == "VERIFIED_TRUSTED_KEY_AND_CONTENT" and len(refused) == 3


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
