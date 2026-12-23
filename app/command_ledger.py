"""A command the client had to send twice (a lost answer, a second click, a restart in between) runs once.

A client puts `command_id` in the body and sends the same id again when it never got an answer. Without an id nothing
changes. Only ids, a hash of the command and the remembered answer fields are stored, never the command itself.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path

from fastapi.responses import JSONResponse

from install_state import atomic_write_json
from roop.degrade import swallowed as _swallowed
from roop.job_contract import JobContractError, _canonical

KEEP = 200
# New on every rebuild of the same command, so not part of what it asks for.
_VOLATILE = ("command_id", "request_id", "consent_attested")


def _without_volatile(value):
    if isinstance(value, dict):
        return {key: _without_volatile(item) for key, item in value.items() if key not in _VOLATILE}
    if isinstance(value, list):
        return [_without_volatile(item) for item in value]
    return value


def _refuse(status, message, **extra):
    return JSONResponse(status_code=status, content={"message": message, **extra})


class CommandLedger:
    def __init__(self, path):
        self.path = Path(path)
        self._lock = threading.Lock()
        self._running = {}      # key -> fingerprint; a crash ends the command too, so this is not stored
        self._done = None

    def _load(self):
        if self._done is not None:
            return
        try:
            with open(self.path, encoding="utf-8") as handle:
                stored = json.load(handle)
            entries = [(key, entry) for key, entry in stored.items()
                       if isinstance(entry["fingerprint"], str) and isinstance(entry["answer"], dict)]
            self._done = dict(sorted(entries, key=lambda item: float(item[1]["at"])))
        except FileNotFoundError:
            self._done = {}
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
            _swallowed("command_ledger.py:_load", exc, "starting an empty command ledger")
            self._done = {}

    def _save(self):
        try:
            atomic_write_json(self.path, self._done)
        except OSError as exc:
            _swallowed("command_ledger.py:_save", exc, "a repeat is only recognised until the app restarts")

    def run(self, action, payload, execute, *, remember=()):
        """`execute(payload)` once per (action, command_id). A dict answer counts as done; anything else may be retried."""
        payload = dict(payload)
        if "command_id" not in payload:
            return execute(payload)
        command_id = payload.pop("command_id")
        if not isinstance(command_id, str) or not command_id.strip() or command_id != command_id.strip() or len(command_id) > 128:
            return _refuse(400, "command_id must be 1 to 128 characters without surrounding spaces")
        try:
            content = json.dumps(_canonical(_without_volatile(payload)), ensure_ascii=False, separators=(",", ":"))
        except JobContractError as exc:
            return _refuse(400, str(exc))
        fingerprint = hashlib.sha256(content.encode("utf-8", "surrogatepass")).hexdigest()
        key = f"{action}:{command_id}"
        with self._lock:
            self._load()
            known = self._running.get(key) or self._done.get(key, {}).get("fingerprint")
            if known and known != fingerprint:
                return _refuse(409, "this command id was already used for a different request", command_conflict=True)
            if key in self._running:
                return _refuse(409, "this request is still being handled", command_pending=True)
            if known:
                return {**self._done[key]["answer"], "replayed": True}
            self._running[key] = fingerprint
        answer = None
        try:
            answer = execute(payload)
            return answer
        finally:
            with self._lock:
                del self._running[key]
                if isinstance(answer, dict):
                    self._done[key] = {"fingerprint": fingerprint, "at": time.time(),
                                       "answer": {field: answer.get(field) for field in remember}}
                    while len(self._done) > KEEP:
                        del self._done[next(iter(self._done))]
                    self._save()


ledger = CommandLedger(os.path.join(os.path.dirname(os.path.abspath(__file__)), "command_ledger.json"))
