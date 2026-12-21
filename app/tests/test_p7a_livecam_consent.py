"""Live-camera consent is enforced before opening capture devices."""

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

_ROOT = Path(__file__).resolve().parents[2]
for _path in (_ROOT, _ROOT / "app"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import api
import routes_livecam
import roop


def _call(payload, virtualcam):
    with patch.object(api, "_terms_refusal", return_value=None), \
            patch.object(routes_livecam, "_progress", {"processing": False}), \
            patch.object(roop, "virtualcam", virtualcam, create=True):
        return routes_livecam.livecam_start(payload)


def test_live_camera_refuses_missing_or_false_attestation_before_device_start():
    camera = SimpleNamespace(cam_active=False, start_live_camera=Mock())
    for payload in ({"source_type": "webcam"},
                    {"source_type": "webcam", "consent_attested": False}):
        response = _call(payload, camera)
        assert response.status_code == 403
        assert response.body and b"consent_required" in response.body
    camera.start_live_camera.assert_not_called()


def test_live_camera_strips_attestation_before_engine_call():
    camera = SimpleNamespace(cam_active=False, start_live_camera=Mock())
    response = _call({"source_type": "webcam", "consent_attested": True}, camera)
    assert response["starting"] is True
    sent = camera.start_live_camera.call_args.args[0]
    assert sent["source_type"] == "webcam"
    assert "consent_attested" not in sent


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
