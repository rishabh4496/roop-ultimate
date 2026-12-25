"""Where the tracking weights live. The only way to get a path to one of them.

Always `app/models/`, always hashed first. TAPNext++'s `TAPNextPP.from_checkpoint` takes the path given here; its
upstream demo `tapnet.tapnextpp.votsp2026.tracker` must not be imported, because it downloads to `~/.cache/tapnextpp`
with no check at all.

NeuFlow v2 takes BGR float input scaled to 0..1 (see `input` in model_manifest.json). 0..255 input does
not fail: it returns flow that is wrong by thousands of pixels.
"""
import os

from roop import model_integrity

TAPNEXTPP = "tapnextpp_512.ckpt"
BOOTSTAPNEXT = "bootstapnext.pth"
NEUFLOW = "neuflow_mixed.onnx"


def weight_path(filename: str) -> str:
    """The verified local path of one weight; fetched once if it is missing and its rights record admits it.

    Raises model_integrity.DownloadError when the bytes are wrong or the rights registry blocks the file.
    """
    path = os.path.join(model_integrity.DEFAULT_MODELS_DIR, filename)
    if not os.path.isfile(path):
        entry = model_integrity.lookup(path)
        if entry is None:
            raise model_integrity.DownloadError("%s is not in the model manifest" % filename)
        model_integrity.fetch_entry(entry, model_integrity.DEFAULT_MODELS_DIR)
    return model_integrity.require_admitted_model_file(path)
