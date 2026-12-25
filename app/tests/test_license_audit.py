"""Nothing the app installs or downloads may come without a licence, or with a non-commercial one that nobody noted."""
import json
import re
from importlib import metadata
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
# not every "noncommercial": the GPL uses the word for a right it gives, OpenSSL is free "for commercial and non-commercial use"
NON_COMMERCIAL = re.compile(r"\bCC[- ]BY[- ]NC|Attribution-NonCommercial|(?<!commercial and )non[- ]?commercial (use|usage|research|purpose|licen[cs]e)", re.I)
PERMISSIVE = {"Apache-2.0", "MIT", "BSD-3-Clause"}
#: Older than the tracking work and without a `license` entry. This list may only get shorter.
NOT_NOTED = {"inswapper_128.onnx", "retinaface_r50.onnx", "GPEN-BFR-512.onnx", "gpen_bfr_256.onnx", "resnet18.onnx",
             "CodeFormer/codeformer.fp16.onnx", "xseg.onnx"}
TRACKING = {"sam2/sam2.1_hiera_tiny.pt": "SAM 2", "tapnextpp_512.ckpt": "TAPNext++", "bootstapnext.pth": "BootsTAPNext",
            "neuflow_mixed.onnx": "NeuFlow v2"}


def load_tests(loader, tests, pattern):
    from tests.unittest_shim import load_tests_for
    return load_tests_for(globals())


def manifest():
    return {m["file"]: m for m in json.loads((ROOT / "app/model_manifest.json").read_text(encoding="utf-8"))["models"]}


def packages():
    """What requirements.txt and the installer's own `pip install` lines name."""
    lines = (ROOT / "app/requirements.txt").read_text(encoding="utf-8").splitlines()
    named = [m.group(0) for m in (re.match(r"[A-Za-z0-9._-]+", line) for line in lines) if m]
    for some in re.findall(r"uv pip install --no-deps ([^\"]+)\"", (ROOT / "install.js").read_text(encoding="utf-8")):
        named += [re.split(r"[=<>]", re.sub(r"^git\+.*/([\w-]+)\.git@.*$", r"\1", word))[0] for word in some.split()]
    return sorted(set(named))


def licence(dist):
    """(what it calls its licence, the texts it ships)"""
    meta = dist.metadata
    said = [meta.get("License-Expression") or "", (meta.get("License") or "")[:200],
            *(c for c in meta.get_all("Classifier") or [] if c.startswith("License"))]
    texts = [f.locate() for f in dist.files or [] if re.search(r"(licen[cs]e|copying)[^/]*$", str(f), re.I)]
    return " ".join(said).strip(), [t for t in texts if Path(t).is_file()]


def test_every_model_says_its_licence_and_no_new_one_is_non_commercial():
    models = manifest()
    assert {f for f, m in models.items() if not m.get("license")} <= NOT_NOTED
    assert NON_COMMERCIAL.search("CC-BY-NC-SA-4.0") and NON_COMMERCIAL.search("for non-commercial research purposes only")
    assert not NON_COMMERCIAL.search("free for commercial and non-commercial use")
    assert not [f for f, m in models.items() if NON_COMMERCIAL.search(m.get("license", "")) or m.get("license") == "none"]
    assert {models[f]["license"] for f in TRACKING} <= PERMISSIVE


def test_the_notice_names_the_tracking_models():
    notice = (ROOT / "NOTICE.md").read_text(encoding="utf-8")
    assert not [name for name in TRACKING.values() if name not in notice]


def test_the_package_list_is_read():
    assert {"scipy", "einops", "tapnet", "sam2", "numpy"} <= set(packages())


@pytest.mark.parametrize("name", packages())
def test_a_package_has_a_licence_that_allows_commercial_use(name):
    try:
        said, texts = licence(metadata.distribution(name))
    except metadata.PackageNotFoundError:
        pytest.skip("not installed here")
    assert said or texts, name + " comes without a licence"
    assert not NON_COMMERCIAL.search(said), said
    assert not [t for t in texts if NON_COMMERCIAL.search(Path(t).read_text(encoding="utf-8", errors="replace"))], texts
