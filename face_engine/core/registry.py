"""Declarative model registry with offline, rights-aware local adoption."""
from __future__ import annotations

import importlib.util
import os
import threading
from collections.abc import Iterable, Iterator
from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from face_engine.utils.downloads import verify_file

Shape = tuple[object, ...]  # ints for fixed dims, str for symbolic ones

# The three precisions the app's TensorRT policy knows (roop/precision_policy.py
# PRECISIONS). "mixed" is TensorRT's FP16 build with FP32 kept where it must be.
PRECISIONS = ("fp32", "fp16", "mixed")


class ModelTask(str, Enum):
    """Pipeline stage a model serves."""

    DETECTION = "detection"
    LANDMARKS = "landmarks"
    EMBEDDING = "embedding"
    SWAP = "swap"
    OCCLUSION = "occlusion"
    PARSING = "parsing"
    RESTORATION = "restoration"
    EXPRESSION = "expression"


class RegistryError(KeyError):
    """Unknown model name or duplicate registration."""


class ModelUnavailableError(RuntimeError):
    """The model is missing, unverified, or not admitted for this profile."""


class ModelSpec(BaseModel):
    """Immutable declaration of one model file.

    Attributes:
        name: Registry key.
        task: Pipeline stage.
        filename: File name under the models directory.
        urls: Mirror URLs serving identical bytes, tried in order.
        sha256: Lower-case hex digest, or None when unpinned/unavailable.
        size: Exact byte size, or None.
        inputs: ``input name -> shape`` as exported (symbolic dims are str).
        native_resolution: Native square resolution in pixels (e.g. 128, 256, 512).
        parameters_schema: Schema describing UI sliders (range, step, default).
        dynamic_axes: True when any input dimension is symbolic.
        description: Human-readable summary.
        license: Upstream license identifier or note.
        default_precision: Precision the app runs this model at by default, or None
            when it simply follows the global ``trt_precision`` setting. It is a
            declaration of what ``roop.precision_policy`` does, not a control:
            changing it here changes nothing at runtime, and
            ``app/tests/test_model_registry_precision.py`` fails when the two disagree.
        notes: Provenance and caveats.
    """

    model_config = ConfigDict(frozen=True)

    name: str = Field(min_length=1)
    task: ModelTask
    filename: str = Field(min_length=1)
    urls: tuple[str, ...] = ()
    sha256: str | None = None
    size: int | None = Field(default=None, gt=0)
    inputs: dict[str, Shape] = Field(default_factory=dict)
    native_resolution: int | None = None
    parameters_schema: dict[str, Any] = Field(default_factory=dict)
    description: str = ""
    license: str = "unknown"
    default_precision: str | None = None
    notes: str = ""

    @field_validator("default_precision")
    @classmethod
    def _check_precision(cls, value: str | None) -> str | None:
        if value is not None and value not in PRECISIONS:
            raise ValueError(f"default_precision must be one of {PRECISIONS}, got {value!r}")
        return value

    @field_validator("sha256")
    @classmethod
    def _check_sha(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.lower()
        if len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
            raise ValueError("sha256 must be 64 hex characters")
        return value

    @field_validator("filename")
    @classmethod
    def _check_filename(cls, value: str) -> str:
        if Path(value).name != value:
            raise ValueError("filename must be a bare file name")
        return value

    @property
    def dynamic_axes(self) -> bool:
        return any(not isinstance(d, int) or d <= 0
                   for shape in self.inputs.values() for d in shape)

    @property
    def downloadable(self) -> bool:
        return bool(self.urls)

    @property
    def pinned(self) -> bool:
        return self.sha256 is not None and self.size is not None


class ModelRegistry:
    """Name -> :class:`ModelSpec` map with offline, admitted local resolution."""

    def __init__(self, models_dir: Path, specs: Iterable[ModelSpec] = ()) -> None:
        self.models_dir = Path(models_dir).expanduser().resolve()
        self._specs: dict[str, ModelSpec] = {}
        self._lock = threading.Lock()
        self._fetch_locks: dict[str, threading.Lock] = {}
        for spec in specs:
            self.register(spec)

    def register(self, spec: ModelSpec, *, replace: bool = False) -> None:
        """Add a spec. Raises :class:`RegistryError` on a duplicate unless ``replace``."""
        with self._lock:
            if spec.name in self._specs and not replace:
                raise RegistryError(f"model {spec.name!r} already registered")
            self._specs[spec.name] = spec

    def get(self, name: str) -> ModelSpec:
        try:
            return self._specs[name]
        except KeyError:
            raise RegistryError(f"unknown model {name!r}; known: {sorted(self._specs)}") from None

    def __contains__(self, name: object) -> bool:
        return name in self._specs

    def __iter__(self) -> Iterator[ModelSpec]:
        return iter(list(self._specs.values()))

    def __len__(self) -> int:
        return len(self._specs)

    def by_task(self, task: ModelTask) -> list[ModelSpec]:
        """Specs serving ``task``, in registration order."""
        return [s for s in self._specs.values() if s.task is task]

    def local_path(self, name: str) -> Path:
        """Where ``name`` lives (whether or not it exists yet)."""
        return self.models_dir / self.get(name).filename

    def is_present(self, name: str) -> bool:
        return self.local_path(name).is_file()

    def verify(self, name: str) -> bool:
        """True when the local file exists and matches the declared size/hash."""
        spec = self.get(name)
        path = self.local_path(name)
        try:
            if os.path.normcase(str(path.absolute())) != os.path.normcase(str(path.resolve())):
                return False
            return verify_file(path, spec.sha256, spec.size)
        except (OSError, RuntimeError):
            return False

    @staticmethod
    def _strict_free_admission(spec: ModelSpec) -> tuple[bool, str]:
        """Bind the zoo declaration to the exact P1A artifact and rights record."""
        if spec.sha256 is None or spec.size is None:
            return False, "the model has no exact size and SHA-256 pin"
        registry_dir = Path(__file__).resolve().parents[2] / "app" / "roop"
        registry_path = registry_dir.parent / "artifact_registry.json"
        module_path = registry_dir / "artifact_registry.py"
        try:
            import json

            module_spec = importlib.util.spec_from_file_location(
                "_roop_artifact_registry", module_path)
            if module_spec is None or module_spec.loader is None:
                return False, "the artifact rights registry helper is unavailable"
            module = importlib.util.module_from_spec(module_spec)
            module_spec.loader.exec_module(module)
            if module.owner_local_approved(spec.sha256, spec.size) is not None:
                return True, ""                       # the owner approved these exact bytes, locally
            data = json.loads(registry_path.read_text(encoding="utf-8"))
            records = module.validate_registry(data)
        except (ImportError, OSError, ValueError) as exc:
            return False, f"the artifact rights registry is unavailable or invalid: {exc}"

        alias = f"zoo:{spec.name}"
        matches = [record for record in records.values() if alias in record["aliases"]]
        if len(matches) != 1:
            return False, f"no unique P1A record admits {alias}"
        record = matches[0]
        if record["sha256"] != spec.sha256 or record["expected_size_bytes"] != spec.size:
            return False, "the P1A digest or size does not match the model declaration"
        if not module.is_admitted(record["id"], registry_data=data):
            return False, f"P1A disposition is {record['disposition']}; strict-free rights are not qualified"
        return True, ""

    def ensure(self, name: str, *, show_progress: bool = True) -> Path:
        """Return a verified local path; never fetch implicitly.

        Missing or invalid local assets raise :class:`ModelUnavailableError`.
        Explicit acquisition is currently unavailable through this registry
        interface; obtain assets through the managed offline installation flow.
        """
        spec = self.get(name)
        path = self.local_path(name)
        admitted, reason = self._strict_free_admission(spec)
        if not admitted:
            raise ModelUnavailableError(f"{name}: blocked by strict-free artifact admission: {reason}")
        with self._lock:
            lock = self._fetch_locks.setdefault(name, threading.Lock())
        with lock:
            if verify_file(path, spec.sha256, spec.size):
                return path
            raise ModelUnavailableError(
                f"{name}: admitted model bytes are missing or invalid at {path}. "
                "Registry.ensure is offline; use the managed acquisition flow. "
                f"{spec.notes}".strip())

    def status(self) -> list[dict[str, object]]:
        """Show on-disk presence, byte integrity, rights admission, and readiness separately."""
        rows = []
        for spec in self._specs.values():
            path = self.local_path(spec.name)
            admitted, reason = self._strict_free_admission(spec)
            verified = self.verify(spec.name) if admitted else None
            rows.append({"name": spec.name, "task": spec.task.value, "file": spec.filename,
                         "native_resolution": spec.native_resolution,
                         "parameters_schema": spec.parameters_schema,
                         "present": path.is_file(), "integrity_verified": verified,
                         "rights_admitted": admitted, "ready": admitted and verified is True,
                         "block_reason": reason or (None if verified else
                                                      "admitted file is missing or fails size/SHA-256"),
                         "pinned": spec.pinned,
                         "source_declared": spec.downloadable, "downloadable": False})
        return rows

    def catalog(self) -> dict[str, dict[str, Any]]:
        """Structured dictionary for React UI and API consumers."""
        statuses = {row["name"]: row for row in self.status()}
        return {
            spec.name: {
                **statuses[spec.name],
                "filename": spec.filename,
                "description": spec.description,
                "sha256": spec.sha256,
                "size": spec.size,
                "license": spec.license,
                "default_precision": spec.default_precision,
                "inputs": {k: list(v) for k, v in spec.inputs.items()},
            }
            for spec in self._specs.values()
        }
