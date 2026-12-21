"""Live camera preview endpoints.

Split out of api.py; handler bodies are unchanged, only the decorator moved
from @app to @router. Registered via app.include_router() in api.py, which is
safe here because every /api route is a literal path with no path parameters,
so declaration order cannot change which handler matches.
"""
from roop.degrade import swallowed as _swallowed

from fastapi import APIRouter, Body
import traceback

import cv2
from fastapi.responses import JSONResponse, Response

import ui.globals as ui_globals


router = APIRouter()

# ── Injected by api.py at import time ────────────────────────────────────
# Verified to be mutated in place and never rebound in api.py, so binding the
# same object here keeps one shared value rather than two that drift.
_progress = None


@router.get("/api/livecam/status")
def livecam_status():
    try:
        from roop import virtualcam
        status = virtualcam.live_camera_status()
        if status.get("active"):
            from routes_diagnostics import _vram_stats
            vram = _vram_stats()
            status["vram"] = {"used_gb": vram.get("vram_used"), "total_gb": vram.get("vram_total")}
        return status
    except Exception as _degrade_error:
        _swallowed("routes_livecam.py:31", _degrade_error, "fallback continued")
        return {"active": False, "error": str(_degrade_error)}


@router.get("/api/livecam/sources")
def livecam_sources():
    try:
        from roop.desktop_capture import get_desktop_capture_provider
        prov = get_desktop_capture_provider()
        monitors = prov.enumerate_monitors()
        windows = prov.enumerate_windows()
        webcams = [
            {"id": "webcam:0", "kind": "webcam", "index": 0, "name": "Default Camera (Device 0)"},
            {"id": "webcam:1", "kind": "webcam", "index": 1, "name": "Secondary Camera (Device 1)"},
        ]
        return {"webcams": webcams, "monitors": monitors, "windows": windows}
    except Exception as _degrade_error:
        _swallowed("routes_livecam.py:sources", _degrade_error, "fallback sources")
        return {"webcams": [], "monitors": [], "windows": []}


@router.get("/api/livecam/windows")
def livecam_windows():
    try:
        from roop.desktop_capture import get_desktop_capture_provider
        return {"windows": get_desktop_capture_provider().enumerate_windows()}
    except Exception as _degrade_error:
        _swallowed("routes_livecam.py:windows", _degrade_error, "empty windows list")
        return {"windows": []}


@router.get("/api/livecam/monitors")
def livecam_monitors():
    try:
        from roop.desktop_capture import get_desktop_capture_provider
        return {"monitors": get_desktop_capture_provider().enumerate_monitors()}
    except Exception as _degrade_error:
        _swallowed("routes_livecam.py:monitors", _degrade_error, "empty monitors list")
        return {"monitors": []}


@router.get("/api/livecam/audio/devices")
def livecam_audio_devices():
    try:
        from roop import virtualcam
        return {"devices": virtualcam.audio_devices()}
    except Exception as _degrade_error:
        _swallowed("routes_livecam.py:audio_devices", _degrade_error, "audio unavailable")
        return {"devices": [], "error": str(_degrade_error)}


@router.post("/api/livecam/start")
def livecam_start(payload: dict = Body(...)):
    # Resolve at request time because api.py imports this router before its
    # routes and shared intended-use helper are fully initialized.
    from api import _terms_refusal
    refused = _terms_refusal()
    if refused is not None:
        return refused
    if not isinstance(payload, dict) or payload.get("consent_attested") is not True:
        return JSONResponse(status_code=403, content={
            "message": "Confirm rights and informed consent before starting live face swapping.",
            "consent_required": True})
    if _progress["processing"]:
        return JSONResponse(status_code=409, content={"message": "busy processing"})
    try:
        from roop import virtualcam
    except Exception as e:
        _swallowed("routes_livecam.py:40", e, "fallback continued")
        return JSONResponse(status_code=500,
                            content={"message": f"live camera support unavailable: {e}"})
    if virtualcam.cam_active:
        return {"active": True}
    try:
        payload = dict(payload or {})
        payload.pop("consent_attested", None)
        payload["cam_number"] = int(payload.get("cam_number", 0))
        payload["detector_interval"] = max(1, min(30, int(payload.get("detector_interval", 6))))
        resolution = str(payload.get("resolution", "1280x720"))
        if "x" not in resolution.lower():
            payload["resolution"] = "1280x720"
        virtualcam.start_live_camera(payload)
    except Exception as e:
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"message": f"could not start live camera: {e}"})
    return {"starting": True, "detector_interval": payload["detector_interval"], "buffer_size": 1}


@router.post("/api/livecam/stop")
def livecam_stop():
    try:
        from roop import virtualcam
        virtualcam.stop_virtual_cam()
    except Exception:
        traceback.print_exc()
    return {"active": False}

@router.get("/api/livecam/frame")
def livecam_frame():
    frame = getattr(ui_globals, "ui_camera_frame", None)
    if frame is None:
        return JSONResponse(status_code=404, content={"message": "no frame yet"})
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    if not ok:
        return JSONResponse(status_code=500, content={"message": "encode failed"})
    return Response(content=buf.tobytes(), media_type="image/jpeg",
                    headers={"Cache-Control": "no-store"})
