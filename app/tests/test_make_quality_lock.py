import hashlib
import importlib.util
import json
from pathlib import Path

hashlib_sha256 = lambda data: hashlib.sha256(data).hexdigest()  # noqa: E731

REPO_ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "make_quality_lock", REPO_ROOT / "scripts/verification/make_quality_lock.py")
make_quality_lock = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(make_quality_lock)

EVIDENCE = {"hard_constraints": [], "legal_route": "x", "tests": [], "reviewer": "x",
            "rollback": "x", "unsupported": [], "missing_evidence": []}


def _matrix(tmp_path, hard_failures=(), **change):
    """A complete challenge run of the code in `tmp_path`, unless `change` says otherwise."""
    path = tmp_path / "matrix.json"
    path.write_text(json.dumps({
        "gpu": "RTX", "settings": {"a": 1}, "models": {"m.onnx": "abc"},
        "code": make_quality_lock.locked_digests(tmp_path),
        "scenes": [{"scene": name, "clip_sha256": "x", "hard_failures": list(hard_failures)}
                   for name in sorted(make_quality_lock.REQUIRED_SCENES)],
        **change,
    }), encoding="utf-8")
    return path


def _tree(tmp_path, rels, body=b"x\n"):
    for rel in rels:
        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(body)


def _one_group(monkeypatch, rels):
    monkeypatch.setattr(make_quality_lock, "LOCKED", {"swapper": tuple(rels)})


def test_every_locked_path_exists():
    for group, paths in make_quality_lock.LOCKED.items():
        for rel in paths:
            assert (REPO_ROOT / rel).is_file(), f"{group}: {rel}"


def test_crlf_and_lf_copies_have_the_same_digest(tmp_path):
    crlf, lf = tmp_path / "crlf.py", tmp_path / "lf.py"
    crlf.write_bytes(b"a = 1\r\nb = 2\r\n")
    lf.write_bytes(b"a = 1\nb = 2\n")

    assert make_quality_lock.digest(crlf) == make_quality_lock.digest(lf)
    assert make_quality_lock.digest(lf) == hashlib_sha256(b"a = 1\nb = 2\n")


def test_missing_file_is_unverified_and_reported(tmp_path, monkeypatch):
    _one_group(monkeypatch, ["app/roop/a.py", "app/roop/b.py"])
    _tree(tmp_path, ["app/roop/a.py"])

    lock = make_quality_lock.build_lock(tmp_path, matrix=_matrix(tmp_path), evidence=EVIDENCE)

    assert lock["missing_files"] == ["app/roop/b.py"]
    assert lock["status"] == "UNVERIFIED"


def test_no_matrix_is_unverified(tmp_path, monkeypatch):
    _one_group(monkeypatch, ["app/roop/a.py"])
    _tree(tmp_path, ["app/roop/a.py"])

    assert make_quality_lock.build_lock(tmp_path, evidence=EVIDENCE)["status"] == "UNVERIFIED"


def test_no_evidence_is_unverified(tmp_path, monkeypatch):
    _one_group(monkeypatch, ["app/roop/a.py"])
    _tree(tmp_path, ["app/roop/a.py"])

    assert make_quality_lock.build_lock(tmp_path, matrix=_matrix(tmp_path))["status"] == "UNVERIFIED"


def test_scene_with_hard_failure_is_unverified(tmp_path, monkeypatch):
    _one_group(monkeypatch, ["app/roop/a.py"])
    _tree(tmp_path, ["app/roop/a.py"])

    lock = make_quality_lock.build_lock(tmp_path, matrix=_matrix(tmp_path, ["flicker"]), evidence=EVIDENCE)

    assert lock["status"] == "UNVERIFIED"


def test_a_scene_not_run_or_other_code_is_unverified(tmp_path, monkeypatch):
    _one_group(monkeypatch, ["app/roop/a.py"])
    _tree(tmp_path, ["app/roop/a.py"])
    for change in ({"scenes": [{"scene": "rolls"}]}, {"code": {"app/roop/a.py": "older"}}, {"code": None}):
        lock = make_quality_lock.build_lock(tmp_path, matrix=_matrix(tmp_path, **change), evidence=EVIDENCE)
        assert lock["status"] == "UNVERIFIED", change


def test_check_reports_a_file_that_is_still_missing_and_an_edited_matrix(tmp_path, monkeypatch):
    _one_group(monkeypatch, ["app/roop/a.py", "app/roop/b.py"])
    _tree(tmp_path, ["app/roop/a.py"])
    lock = make_quality_lock.build_lock(tmp_path, matrix=_matrix(tmp_path), evidence=EVIDENCE)
    (tmp_path / "matrix.json").write_text("{}", encoding="utf-8")

    assert make_quality_lock.compare(lock, tmp_path) == {
        "swapper": ["app/roop/b.py"], "challenge matrix": ["matrix.json"]}


def test_full_input_is_pass_with_limits_and_never_pass(tmp_path, monkeypatch):
    _one_group(monkeypatch, ["app/roop/a.py"])
    _tree(tmp_path, ["app/roop/a.py"])

    lock = make_quality_lock.build_lock(tmp_path, matrix=_matrix(tmp_path), evidence=EVIDENCE)

    assert lock["status"] == "PASS_WITH_LIMITS"
    assert lock["files"] == {"swapper": {"app/roop/a.py": hashlib_sha256(b"x\n")}}
    assert lock["challenge"]["scenes"][0] == {"scene": "away", "clip_sha256": "x", "hard_failures": []}
    assert lock["challenge"]["path"] == "matrix.json"
    assert lock["challenge"]["gpu"] == "RTX"
    assert lock["challenge"]["models"] == {"m.onnx": "abc"}
    assert lock["schema"] == "roop.quality_lock" and lock["version"] == 2 and lock["stage"] == "P4C"
    assert lock["missing_files"] == []


def test_one_byte_change_is_reported_under_its_group_and_exits_1(tmp_path, monkeypatch, capsys):
    _one_group(monkeypatch, ["app/roop/a.py"])
    monkeypatch.setattr(make_quality_lock, "REPO_ROOT", tmp_path)
    _tree(tmp_path, ["app/roop/a.py"])
    out = tmp_path / "lock.json"
    assert make_quality_lock.main(["--matrix", str(_matrix(tmp_path)), "--evidence", _evidence_file(tmp_path),
                                   "--out", str(out)]) == 0

    (tmp_path / "app/roop/a.py").write_bytes(b"y\n")

    assert make_quality_lock.main(["--check", "--out", str(out)]) == 1
    printed = capsys.readouterr().out
    assert "swapper: app/roop/a.py" in printed
    assert make_quality_lock.DECISION_SENTENCE in printed


def test_unchanged_tree_exits_0(tmp_path, monkeypatch, capsys):
    _one_group(monkeypatch, ["app/roop/a.py"])
    monkeypatch.setattr(make_quality_lock, "REPO_ROOT", tmp_path)
    _tree(tmp_path, ["app/roop/a.py"])
    out = tmp_path / "lock.json"
    make_quality_lock.main(["--matrix", str(_matrix(tmp_path)), "--evidence", _evidence_file(tmp_path),
                            "--out", str(out)])

    assert make_quality_lock.main(["--check", "--out", str(out)]) == 0
    assert "Quality lock matches the code." in capsys.readouterr().out


def test_missing_lock_file_exits_1(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(make_quality_lock, "REPO_ROOT", tmp_path)

    assert make_quality_lock.main(["--check", "--out", str(tmp_path / "absent.json")]) == 1
    assert "unreadable" in capsys.readouterr().out


def test_unparseable_lock_file_exits_1(tmp_path, monkeypatch):
    monkeypatch.setattr(make_quality_lock, "REPO_ROOT", tmp_path)
    broken = tmp_path / "lock.json"
    broken.write_text("{not json", encoding="utf-8")

    assert make_quality_lock.main(["--check", "--out", str(broken)]) == 1


def _evidence_file(tmp_path):
    path = tmp_path / "evidence.json"
    path.write_text(json.dumps(EVIDENCE), encoding="utf-8")
    return str(path)


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
