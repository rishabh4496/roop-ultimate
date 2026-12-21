import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
for _path in (_ROOT, _ROOT / "app"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from roop import consent_record as cr  # noqa: E402

GRANT = "2027-01-01T00:00:00+00:00"
EXPIRY = "2027-06-01T00:00:00+00:00"
INSIDE = "2027-02-01T00:00:00+00:00"
DIGEST = "a" * 64


def _record(**over):
    args = dict(project_id="proj-1", subject_id="subj-1", target_ids=["t1", "t2"],
                source_mapping={"subj-1": "src-1"}, input_sha256=DIGEST,
                operations=["render"], terms_version="v-abc", granted_at=GRANT, expires_at=EXPIRY)
    args.update(over)
    return cr.create_record(**args)


def _check(record, **over):
    args = dict(project_id="proj-1", target_id="t1", operation="render", terms_version="v-abc",
                subject_id="subj-1", source_mapping={"subj-1": "src-1"},
                input_sha256=DIGEST, now=INSIDE)
    args.update(over)
    return cr.check_job_start(record, **args)


def test_valid_record_allows_job_start():
    assert _check(_record()) == (True, "ok")


def test_missing_record_refused():
    assert _check(None)[0] is False


def test_revocation_stops_job_and_is_kept_earliest():
    rec = _record()
    revoked = cr.revoke(rec, "2027-02-05T00:00:00+00:00")
    assert _check(revoked)[0] is False
    again = cr.revoke(revoked, "2027-03-01T00:00:00+00:00")
    assert again["revoked_at"] == revoked["revoked_at"]


def test_expired_and_not_yet_valid_refused():
    rec = _record()
    assert cr.still_valid(rec, now=EXPIRY) is False
    assert cr.still_valid(rec, now="2026-12-31T23:59:59+00:00") is False


def test_stale_terms_refused():
    assert _check(_record(), terms_version="v-old") == (False, "terms version not accepted")


def test_project_target_operation_scope_refused():
    rec = _record()
    assert _check(rec, project_id="other")[0] is False
    assert _check(rec, target_id="bystander")[0] is False
    assert _check(rec, subject_id="bystander")[0] is False
    assert _check(rec, operation="preview")[0] is False  # not in the record's operations


def test_source_mapping_must_match_exactly():
    rec = _record()
    assert _check(rec, source_mapping={"subj-1": "other-source"}) == (
        False, "source mapping does not match the approved scope")
    assert _check(rec, source_mapping={"subj-1": "src-1", "subj-2": "src-2"})[0] is False


def test_input_digest_must_match_approved_digest():
    rec = _record()
    assert _check(rec, input_sha256="b" * 64)[0] is False
    assert _check(rec, input_sha256="")[0] is False


def test_record_rejects_missing_or_malformed_content_scope():
    for bad in (
        dict(input_sha256=""),
        dict(input_sha256="g" * 64),
        dict(source_mapping={}),
        dict(source_mapping={"subj-1": "../source"}),
        dict(source_mapping={"other-subject": "src-1"}),
    ):
        try:
            _record(**bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted {bad}")


def test_canonical_input_set_digest_binds_exact_target_and_sources():
    sources = {"src-b": "b" * 64, "src-a": "c" * 64}
    digest = cr.input_set_sha256(target_sha256="a" * 64, source_sha256_by_id=sources)
    assert digest == cr.input_set_sha256(
        target_sha256="a" * 64, source_sha256_by_id=dict(reversed(list(sources.items()))))
    assert digest != cr.input_set_sha256(
        target_sha256="d" * 64, source_sha256_by_id=sources)
    assert digest != cr.input_set_sha256(
        target_sha256="a" * 64, source_sha256_by_id={**sources, "src-c": "e" * 64})
    for bad in (None, {}, {"../src": "b" * 64}, {"src": "not-a-digest"}):
        try:
            cr.input_set_sha256(target_sha256="a" * 64, source_sha256_by_id=bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted source digest set {bad}")


def test_record_rejects_broad_or_malformed_input():
    for bad in (
        dict(subject_id="../x"),
        dict(target_ids=[]),
        dict(source_mapping={}),
        dict(input_sha256="nope"),
        dict(operations=["export_everything"]),
        dict(expires_at="2030-01-01T00:00:00+00:00"),
        dict(granted_at="2027-01-01T00:00:00"),  # no timezone
    ):
        try:
            _record(**bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted {bad}")


def test_decode_limits_fail_closed():
    ok = dict(width=1920, height=1080, frames=900, duration_s=30.0, file_bytes=10_000_000)
    assert cr.check_decode_limits(**ok) is None
    assert cr.check_decode_limits(**{**ok, "width": 100_000}) == "frame side exceeds limit"
    assert cr.check_decode_limits(**{**ok, "frames": 10**9}) == "frame count exceeds limit"
    assert cr.check_decode_limits(**{**ok, "width": None}) == "media metadata missing or non-positive"
    assert cr.check_decode_limits(**{**ok, "width": 1920.5}) == "media metadata missing or non-positive"
    assert cr.check_decode_limits(**{**ok, "duration_s": float("nan")}) == "media metadata missing or non-positive"
    assert cr.check_decode_limits(**{**ok, "duration_s": float("inf")}) == "media metadata missing or non-positive"


def test_decode_limits_accept_long_4k_and_large_files():
    # Generous ceilings: 4K, two hours at 60 fps, and a 20 GB phone-camera file are accepted.
    long4k = dict(width=3840, height=2160, frames=2 * 3600 * 60, duration_s=7200.0, file_bytes=20 * 1024 ** 3)
    assert cr.check_decode_limits(**long4k) is None
    assert cr.check_decode_limits(**{**long4k, "file_bytes": 65 * 1024 ** 3}) == "file size exceeds limit"


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
