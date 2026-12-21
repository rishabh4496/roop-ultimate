"""P1B route-level negative tests for DeepFaceLab .dfm upload admission."""

from __future__ import annotations

import io
from unittest import mock

import pytest
from starlette.datastructures import UploadFile

import routes_dfm
from roop import model_integrity
from roop.processors.frame import dfm_swapper


def test_dfm_import_denies_default_blocked_upload_before_part_or_ort(tmp_path, monkeypatch):
    monkeypatch.setattr(routes_dfm, "models_dir", lambda: str(tmp_path))
    create = mock.Mock()
    monkeypatch.setattr(routes_dfm, "create_strictly_accelerated_session", create)
    upload = UploadFile(filename="sample.dfm", file=io.BytesIO(b"synthetic-dfm"))

    response = routes_dfm.dfm_import(upload)

    assert response.status_code == 403
    assert b"not qualified" in response.body
    assert not (tmp_path / "dfm" / "sample.dfm.part").exists()
    assert not (tmp_path / "dfm" / "sample.dfm").exists()
    create.assert_not_called()


def test_dfm_import_denies_unadmitted_part_before_ort_even_when_rights_mocked(tmp_path, monkeypatch):
    monkeypatch.setattr(routes_dfm, "models_dir", lambda: str(tmp_path))
    monkeypatch.setattr(dfm_swapper, "rights_qualified", lambda: True)
    create = mock.Mock()
    monkeypatch.setattr(routes_dfm, "create_strictly_accelerated_session", create)
    monkeypatch.setattr(
        model_integrity,
        "require_admitted_model_file",
        mock.Mock(side_effect=RuntimeError("model path is not uniquely admitted for STRICT_FREE use")),
    )
    upload = UploadFile(filename="sample.dfm", file=io.BytesIO(b"synthetic-dfm"))

    response = routes_dfm.dfm_import(upload)

    assert response.status_code == 403
    assert b"not uniquely admitted" in response.body
    assert not (tmp_path / "dfm" / "sample.dfm.part").exists()
    assert not (tmp_path / "dfm" / "sample.dfm").exists()
    create.assert_not_called()


def test_dfm_import_rejects_oversized_stream_before_exceeding_cap_or_ort(tmp_path, monkeypatch):
    monkeypatch.setattr(routes_dfm, "models_dir", lambda: str(tmp_path))
    monkeypatch.setattr(routes_dfm, "MAX_DFM_BYTES", 8)
    monkeypatch.setattr(dfm_swapper, "rights_qualified", lambda: True)
    create = mock.Mock()
    monkeypatch.setattr(routes_dfm, "create_strictly_accelerated_session", create)
    upload = UploadFile(filename="big.dfm", file=io.BytesIO(b"0123456789abcdef"))

    response = routes_dfm.dfm_import(upload)

    assert response.status_code == 400
    assert b"larger than 8 bytes" in response.body
    assert not (tmp_path / "dfm" / "big.dfm.part").exists()
    assert not (tmp_path / "dfm" / "big.dfm").exists()
    create.assert_not_called()


def test_dfm_inspect_blocks_directly_when_rights_unqualified(tmp_path, monkeypatch):
    part = tmp_path / "sample.dfm.part"
    part.write_bytes(b"synthetic")
    create = mock.Mock()
    monkeypatch.setattr(routes_dfm, "create_strictly_accelerated_session", create)

    with pytest.raises(PermissionError, match="not qualified"):
        routes_dfm._inspect(str(part))

    create.assert_not_called()


def test_dfm_import_preserves_preexisting_part_on_excl_collision(tmp_path, monkeypatch):
    monkeypatch.setattr(routes_dfm, "models_dir", lambda: str(tmp_path))
    monkeypatch.setattr(dfm_swapper, "rights_qualified", lambda: True)
    create = mock.Mock()
    monkeypatch.setattr(routes_dfm, "create_strictly_accelerated_session", create)
    dfm_dir = tmp_path / "dfm"
    dfm_dir.mkdir(parents=True)
    part = dfm_dir / "sample.dfm.part"
    part.write_bytes(b"preexisting-part")
    upload = UploadFile(filename="sample.dfm", file=io.BytesIO(b"new-upload"))

    with pytest.raises(FileExistsError):
        routes_dfm.dfm_import(upload)

    assert part.exists()
    assert part.read_bytes() == b"preexisting-part"
    assert not (dfm_dir / "sample.dfm").exists()
    create.assert_not_called()


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
