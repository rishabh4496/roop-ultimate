"""Face-recognition model registry and local strict-admission resolver.

One table says, for every recogniser the app can load: its provenance URL, expected
SHA-256, and how a crop must be preprocessed (colour order, mean/std, input size,
output width). Runtime use is gated by the artifact rights overlay and exact local
bytes. This module does not acquire models or import onnxruntime.

Provenance rule: an entry exists ONLY if its URL answered and its hash was taken from
the host's own metadata (Hugging Face LFS oid / git-LFS pointer) and re-checked by
downloading it. A registry full of guessed hashes fails at first use with a
"mismatch" that reads like corruption, so MagFace, CosFace and GhostFaceNet are
deliberately NOT registered: no ONNX export of any of them could be found (MagFace
and CosFace ship PyTorch checkpoints, GhostFaceNet Keras ones). Add them here once
an export exists and its hash has been measured -- ``RecognitionModelSpec`` already
carries ``extract_quality_score`` for the MagFace case.

Two registry facts that are easy to miss:
  * ``antelopev2`` and ``glintr100`` are the SAME network. The antelopev2 pack's
    recogniser is ``glintr100.onnx``; there is no separate "glacr100". Both keys
    resolve to one file on disk and share one rights record.
  * ``default`` resolves to ``buffalo_l/w600k_r50.onnx`` -- the path the rest of the
    app already reads. Its file is usable only when the rights overlay admits that
    exact path and its bytes.
"""

import hashlib
import json
import os
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List, Tuple

from roop import artifact_registry


@dataclass(frozen=True)
class RecognitionModelSpec:
    name: str                                   # unique registry key
    display_name: str                           # human-readable UI title
    url: str                                    # provenance reference; not fetched here
    filename: str                               # path under models_dir ('/' allowed)
    sha256: str                                 # lowercase hex digest of the file
    input_size: Tuple[int, int] = (112, 112)    # (height, width)
    color_space: str = "RGB"                    # channel order the network expects
    mean: Tuple[float, float, float] = (127.5, 127.5, 127.5)   # per-channel, 0-255 scale
    std: Tuple[float, float, float] = (127.5, 127.5, 127.5)
    output_dim: int = 512
    extract_quality_score: bool = False         # True: embedding norm is a quality score
    description: str = ""                      # one or two plain sentences for the UI
    alignment_mode: str = "arcface_112_v2"

    @property
    def embedding_space_id(self) -> str:
        """Stable identity for the exact weights and embedding-affecting contract."""
        contract = {
            "weights_sha256": self.sha256,
            "alignment_mode": self.alignment_mode,
            "input_size": self.input_size,
            "color_space": self.color_space,
            "mean": self.mean,
            "std": self.std,
            "output_dim": self.output_dim,
            "extract_quality_score": self.extract_quality_score,
            "output_dtype": "float32",
            "output_normalization": "unit_l2",
        }
        payload = json.dumps(contract, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


_HF = "https://huggingface.co"

RECOGNITION_REGISTRY: Dict[str, RecognitionModelSpec] = {
    # InsightFace buffalo_l recogniser. The same bytes feed the swapper's identity
    # vector, so this entry is also a statement of what "the" w600k file is.
    "default": RecognitionModelSpec(
        name="default",
        display_name="ArcFace ResNet-50 (w600k_r50)",
        description='InsightFace buffalo_l ResNet-50 trained on WebFace600K. Its vector also drives the swapper, so it is the reference identity space.',
        url=f"{_HF}/immich-app/buffalo_l/resolve/main/recognition/model.onnx",
        filename="buffalo_l/w600k_r50.onnx",
        sha256="4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43",
        color_space="RGB",
    ),
    # Same file recognizer_adaface.py loads (WebFace4M; the 12M weights are
    # non-commercial). BGR in, (x/255 - 0.5)/0.5; output is NOT unit-norm.
    "adaface": RecognitionModelSpec(
        name="adaface",
        display_name="AdaFace IR-101 (WebFace4M)",
        description='AdaFace IR-101 trained on WebFace4M; a quality-adaptive margin makes it steadier on blurred and low-light faces. It has its own distance scale: do not reuse w600k thresholds.',
        url=f"{_HF}/Evn9172/cvlface_adaface_ir101_webface4m_onnx/resolve/main/adaface_ir101.onnx",
        filename="adaface_ir101.onnx",
        sha256="d177da5864546e761579af1a91e308d7c868a32670f37e7b8b04628a78d7e5b5",
        color_space="BGR",
    ),
    "glintr100": RecognitionModelSpec(
        name="glintr100",
        display_name="ArcFace Glint-R100 (Glint360k)",
        description="ArcFace ResNet-100 trained on Glint360K, the largest backbone offered here and the recogniser in InsightFace's antelopev2 pack.",
        url=f"{_HF}/DIAMONIK7777/antelopev2/resolve/main/glintr100.onnx",
        filename="glintr100.onnx",
        sha256="4ab1d6435d639628a6f3e5008dd4f929edf4c4124b1a7169e1048f9fef534cdf",
        color_space="RGB",
    ),
    # Alias of glintr100 -- see the module docstring. Same file, same hash.
    "antelopev2": RecognitionModelSpec(
        name="antelopev2",
        display_name="Antelopev2 (Glint-R100)",
        description="The antelopev2 pack's recogniser. It is the same file as Glint-R100 and is listed under both names.",
        url=f"{_HF}/DIAMONIK7777/antelopev2/resolve/main/glintr100.onnx",
        filename="glintr100.onnx",
        sha256="4ab1d6435d639628a6f3e5008dd4f929edf4c4124b1a7169e1048f9fef534cdf",
        color_space="RGB",
    ),
    # buffalo_s recogniser.
    "mobilefacenet": RecognitionModelSpec(
        name="mobilefacenet",
        display_name="MobileFaceNet (w600k_mbf)",
        description='MobileFaceNet trained on WebFace600K (InsightFace buffalo_s). The smallest backbone and the one to prefer on CPU-only machines.',
        url=f"{_HF}/immich-app/buffalo_s/resolve/main/recognition/model.onnx",
        filename="w600k_mbf.onnx",
        sha256="9cc6e4a75f0e2bf0b1aed94578f144d15175f357bdc05e815e5c4a02b319eb4f",
        color_space="RGB",
    ),
    # OpenCV's FaceRecognizerSF takes a raw 0-255 BGR crop (no mean/std) and
    # returns a 128-d feature.
    "facerecognizersf": RecognitionModelSpec(
        name="facerecognizersf",
        display_name="OpenCV FaceRecognizerSF (SFace)",
        description='OpenCV Zoo SFace (2021 Dec): 128-d features from raw BGR 112x112 crops. The graph has a fixed batch of 1.',
        url=("https://github.com/opencv/opencv_zoo/raw/main/models/"
             "face_recognition_sface/face_recognition_sface_2021dec.onnx"),
        filename="face_recognition_sface_2021dec.onnx",
        sha256="0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
        color_space="BGR",
        mean=(0.0, 0.0, 0.0),
        std=(1.0, 1.0, 1.0),
        output_dim=128,
    ),
}


def get_registered_models() -> List[str]:
    """Keys of every supported recognition model."""
    return list(RECOGNITION_REGISTRY)


def get_model_spec(model_name: str) -> RecognitionModelSpec:
    """Specification for one model key; ValueError names the valid keys."""
    try:
        return RECOGNITION_REGISTRY[model_name]
    except KeyError:
        raise ValueError(
            f"Unsupported recognition model: '{model_name}'. "
            f"Valid options: {get_registered_models()}"
        ) from None


def compute_file_sha256(filepath: str, block_size: int = 1 << 20) -> str:
    """SHA-256 of a local file, lowercase hex."""
    digest = hashlib.sha256()
    with open(filepath, "rb") as f:
        for block in iter(lambda: f.read(block_size), b""):
            digest.update(block)
    return digest.hexdigest()


def _artifact_record(spec: RecognitionModelSpec, destination: str):
    """The unique rights record whose exact path and digest match this spec."""
    root = Path(__file__).resolve().parents[2]
    candidate = Path(os.path.abspath(destination))
    try:
        resolved = candidate.resolve(strict=False)
        relative = resolved.relative_to(root).as_posix()
    except (OSError, RuntimeError, ValueError) as exc:
        raise RuntimeError(
            f"Recognition model {spec.name!r} is unavailable: its path is outside the repository "
            "or traverses a link; no network request was made.") from exc
    if os.path.normcase(str(candidate)) != os.path.normcase(str(resolved)):
        raise RuntimeError(
            f"Recognition model {spec.name!r} is unavailable: its path traverses a link; "
            "no network request was made.")

    try:
        records = artifact_registry.load_registry()
    except artifact_registry.RegistryError as exc:
        raise RuntimeError(
            f"Recognition model {spec.name!r} is unavailable: the artifact rights registry "
            "could not be validated; no network request was made.") from exc
    path_key = os.path.normcase(relative)
    matches = [record for record in records.values()
               if isinstance(record.get("path"), str)
               and os.path.normcase(record["path"].replace(chr(92), "/")) == path_key]
    if len(matches) != 1:
        raise RuntimeError(
            f"Recognition model {spec.name!r} is unavailable: no unique exact-path rights "
            "record exists; no network request was made.")
    record = matches[0]
    registry_snapshot = {"schema_version": "2.0.0", "artifacts": list(records.values())}
    if record["disposition"] != "STRICT_FREE":
        raise RuntimeError(
            f"Recognition model {spec.name!r} is blocked by rights status "
            f"{record['disposition']}; no network request was made.")
    if not artifact_registry.is_admitted_path(destination, registry_data=registry_snapshot):
        raise RuntimeError(
            f"Recognition model {spec.name!r} is unavailable: its strict-free record does not "
            "satisfy the complete rights and dependency admission check; no network request was made.")
    if (record["hash_status"] != "VERIFIED" or record["sha256"] != spec.sha256.lower()
            or record["size_status"] != "VERIFIED"
            or type(record["expected_size_bytes"]) is not int
            or record["expected_size_bytes"] <= 0):
        raise RuntimeError(
            f"Recognition model {spec.name!r} is unavailable: its rights record does not bind "
            "the exact expected size and SHA-256; no network request was made.")
    return record


def _path_status(spec: RecognitionModelSpec, models_dir: str) -> dict:
    destination = os.path.abspath(os.path.join(models_dir, spec.filename))
    record = _artifact_record(spec, destination)
    expected_size = record["expected_size_bytes"]
    status = {
        "status": "missing",
        "reason": "Admitted artifact is not installed; add it through an explicitly reviewed, pinned setup flow.",
        "rights_profile": "STRICT_FREE",
        "artifact_id": record["id"],
        "expected_size_bytes": expected_size,
        "installed_size_bytes": None,
    }
    try:
        info = os.lstat(destination)
    except FileNotFoundError:
        return status
    if not os.path.isfile(destination) or os.path.islink(destination):
        status.update(status="corrupt", reason="Installed path is not a regular model file; it was not loaded.")
        return status
    status["installed_size_bytes"] = info.st_size
    if info.st_size != expected_size:
        status.update(status="corrupt", reason="Installed model size does not match the admitted artifact; it was not loaded.")
    elif compute_file_sha256(destination) != record["sha256"]:
        status.update(status="corrupt", reason="Installed model SHA-256 does not match the admitted artifact; it was not loaded.")
    else:
        status.update(status="ready", reason="Exact artifact rights, size, and SHA-256 are admitted and verified.")
    return status


def model_status(model_name: str, models_dir: str) -> dict:
    """Return truthful admission and byte status without any network access."""
    spec = get_model_spec(model_name)
    try:
        return _path_status(spec, models_dir)
    except (OSError, RuntimeError) as exc:
        return {
            "status": "blocked",
            "reason": str(exc),
            "rights_profile": "STRICT_FREE",
            "artifact_id": None,
            "expected_size_bytes": None,
            "installed_size_bytes": None,
        }


def resolve_model_path(model_name: str, models_dir: str) -> str:
    """Return only an exact, admitted local ONNX; acquisition is never implicit."""
    spec = get_model_spec(model_name)
    destination = os.path.abspath(os.path.join(models_dir, spec.filename))
    status = _path_status(spec, models_dir)
    if status["status"] != "ready":
        raise RuntimeError(f"Recognition model {model_name!r} is unavailable: {status['reason']}")
    return destination
