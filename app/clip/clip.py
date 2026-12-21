import os
import warnings
from pathlib import Path
from typing import Any, Union, List

import torch
from PIL import Image
from torchvision.transforms import Compose, Resize, CenterCrop, ToTensor, Normalize

from .model import build_model
from .simple_tokenizer import SimpleTokenizer as _Tokenizer
from roop.artifact_registry import is_admitted, is_admitted_path, load_registry

try:
    from torchvision.transforms import InterpolationMode
    BICUBIC = InterpolationMode.BICUBIC
except ImportError:
    BICUBIC = Image.BICUBIC



__all__ = ["available_models", "load", "tokenize"]
_tokenizer = _Tokenizer()

_MODELS = {
    "RN50": "https://openaipublic.azureedge.net/clip/models/afeb0e10f9e5a86da6080e35cf09123aca3b358a0c3e3b6c78a7b63bc04b6762/RN50.pt",
    "RN101": "https://openaipublic.azureedge.net/clip/models/8fa8567bab74a42d41c5915025a8e4538c3bdbe8804a470a72f30b0d94fab599/RN101.pt",
    "RN50x4": "https://openaipublic.azureedge.net/clip/models/7e526bd135e493cef0776de27d5f42653e6b4c8bf9e0f653bb11773263205fdd/RN50x4.pt",
    "RN50x16": "https://openaipublic.azureedge.net/clip/models/52378b407f34354e150460fe41077663dd5b39c54cd0bfd2b27167a4a06ec9aa/RN50x16.pt",
    "RN50x64": "https://openaipublic.azureedge.net/clip/models/be1cfb55d75a9666199fb2206c106743da0f6468c9d327f3e0d0a543a9919d9c/RN50x64.pt",
    "ViT-B/32": "https://openaipublic.azureedge.net/clip/models/40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af/ViT-B-32.pt",
    "ViT-B/16": "https://openaipublic.azureedge.net/clip/models/5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f/ViT-B-16.pt",
    "ViT-L/14": "https://openaipublic.azureedge.net/clip/models/b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836/ViT-L-14.pt",
    "ViT-L/14@336px": "https://openaipublic.azureedge.net/clip/models/3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02/ViT-L-14-336px.pt",
}
_ARTIFACT_IDS = {
    "RN50": "clip-rn50",
    "RN101": "clip-rn101",
    "RN50x4": "clip-rn50x4",
    "RN50x16": "clip-rn50x16",
    "RN50x64": "clip-rn50x64",
    "ViT-B/32": "clip-vit-b-32",
    "ViT-B/16": "clip-vit-b-16",
    "ViT-L/14": "clip-vit-l-14",
    "ViT-L/14@336px": "clip-vit-l-14-336px",
}


def _record_for_id(artifact_id: str):
    records = load_registry()
    record = records.get(artifact_id)
    if (record is None or not is_admitted(artifact_id)
            or not isinstance(record.get("path"), str)
            or type(record.get("expected_size_bytes")) is not int
            or record["expected_size_bytes"] <= 0
            or not isinstance(record.get("sha256"), str)):
        raise RuntimeError(f"CLIP artifact {artifact_id!r} lacks exact admitted path, size, and digest")
    return record


def _record_for_path(path: str):
    if not is_admitted_path(path):
        raise RuntimeError("Local CLIP checkpoint is not admitted for strict-free use")
    candidate = Path(path).resolve(strict=False)
    repo_root = Path(__file__).resolve().parents[2]
    try:
        relative = candidate.relative_to(repo_root).as_posix()
    except ValueError as exc:
        raise RuntimeError("Local CLIP checkpoint is outside the admitted repository path") from exc
    matches = [record for record in load_registry().values() if record.get("path") == relative]
    if len(matches) != 1:
        raise RuntimeError("Local CLIP checkpoint has no unique admitted artifact record")
    return matches[0]


def verify_admitted_file(path: str, artifact_id: str | None = None):
    """Require an exact STRICT_FREE path and verify the bytes before any load."""
    record = _record_for_id(artifact_id) if artifact_id is not None else _record_for_path(path)
    if artifact_id is not None:
        expected = (Path(__file__).resolve().parents[2] / record["path"]).resolve(strict=False)
        if Path(path).resolve(strict=False) != expected:
            raise RuntimeError("CLIP checkpoint is not at its exact admitted repository path")
        if not is_admitted_path(path):
            raise RuntimeError("CLIP checkpoint path is not admitted for strict-free use")
    from roop.model_integrity import require_admitted_model_file
    return require_admitted_model_file(path)


def _download(url: str, root: str | None = None, *, allow_network: bool = False):
    """Verify a cached CLIP file or acquire it only through explicit shared transport."""
    model_name = next((name for name, known_url in _MODELS.items() if known_url == url), None)
    if model_name is None:
        raise RuntimeError("CLIP download URL is not in the model registry")
    record = _record_for_id(_ARTIFACT_IDS[model_name])
    if url not in record["acquisition_urls"]:
        raise RuntimeError("CLIP URL is not an admitted acquisition source")
    destination = Path(__file__).resolve().parents[2] / record["path"]
    if not is_admitted_path(destination):
        raise RuntimeError("CLIP checkpoint path is not admitted for strict-free use")
    if root is not None:
        requested = (Path(root).expanduser().resolve(strict=False) / os.path.basename(url))
        if requested != destination.resolve(strict=False):
            raise RuntimeError("CLIP download root differs from the exact admitted artifact path")
    from roop.model_integrity import download_resumable, require_admitted_model_file
    if destination.exists():
        return require_admitted_model_file(str(destination))
    if not allow_network:
        raise RuntimeError(
            "CLIP checkpoint is missing from the admitted local path; runtime network acquisition is disabled")
    return download_resumable(
        url,
        str(destination),
        expected_size=record["expected_size_bytes"],
        expected_sha256=record["sha256"],
    )


def _convert_image_to_rgb(image):
    return image.convert("RGB")


def _transform(n_px):
    return Compose([
        Resize(n_px, interpolation=BICUBIC),
        CenterCrop(n_px),
        _convert_image_to_rgb,
        ToTensor(),
        Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
    ])


def available_models() -> List[str]:
    """Returns the names of available CLIP models"""
    return list(_MODELS.keys())


def load(name: str, device: Union[str, torch.device] = "cuda" if torch.cuda.is_available() else "cpu", jit: bool = False, download_root: str = None):
    """Load a CLIP model

    Parameters
    ----------
    name : str
        A model name listed by `clip.available_models()`, or the path to a model checkpoint containing the state_dict

    device : Union[str, torch.device]
        The device to put the loaded model

    jit : bool
        Whether to load the optimized JIT model or more hackable non-JIT model (default).

    download_root: str
        optional directory, accepted only when it resolves to the exact
        admitted repository model path. Runtime acquisition is disabled by default.

    Returns
    -------
    model : torch.nn.Module
        The CLIP model

    preprocess : Callable[[PIL.Image], torch.Tensor]
        A torchvision transform that converts a PIL image into a tensor that the returned model can take as its input
    """
    if name in _MODELS:
        record = _record_for_id(_ARTIFACT_IDS[name])
        model_path = _download(_MODELS[name], download_root)
    elif os.path.isfile(name):
        record = _record_for_path(name)
        model_path = name
    else:
        raise RuntimeError(f"Model {name} not found; available models = {available_models()}")

    verify_admitted_file(model_path, record["id"])
    with open(model_path, 'rb') as opened_file:
        try:
            # loading JIT archive
            model = torch.jit.load(opened_file, map_location=device if jit else "cpu").eval()
            state_dict = None
        except RuntimeError:
            # loading saved state dict
            opened_file.seek(0)
            if jit:
                warnings.warn(f"File {model_path} is not a JIT archive. Loading as a state dict instead")
                jit = False
            state_dict = torch.load(opened_file, map_location="cpu", weights_only=True)

    if not jit:
        model = build_model(state_dict or model.state_dict()).to(device)
        if str(device) == "cpu":
            model.float()
        return model, _transform(model.visual.input_resolution)

    # patch the device names
    device_holder = torch.jit.trace(lambda: torch.ones([]).to(torch.device(device)), example_inputs=[])
    device_node = [n for n in device_holder.graph.findAllNodes("prim::Constant") if "Device" in repr(n)][-1]

    def _node_get(node: torch._C.Node, key: str):
        """Gets attributes of a node which is polymorphic over return type.
        
        From https://github.com/pytorch/pytorch/pull/82628
        """
        sel = node.kindOf(key)
        return getattr(node, sel)(key)

    def patch_device(module):
        try:
            graphs = [module.graph] if hasattr(module, "graph") else []
        except RuntimeError:
            graphs = []

        if hasattr(module, "forward1"):
            graphs.append(module.forward1.graph)

        for graph in graphs:
            for node in graph.findAllNodes("prim::Constant"):
                if "value" in node.attributeNames() and str(_node_get(node, "value")).startswith("cuda"):
                    node.copyAttributes(device_node)

    model.apply(patch_device)
    patch_device(model.encode_image)
    patch_device(model.encode_text)

    # patch dtype to float32 on CPU
    if str(device) == "cpu":
        float_holder = torch.jit.trace(lambda: torch.ones([]).float(), example_inputs=[])
        float_input = list(float_holder.graph.findNode("aten::to").inputs())[1]
        float_node = float_input.node()

        def patch_float(module):
            try:
                graphs = [module.graph] if hasattr(module, "graph") else []
            except RuntimeError:
                graphs = []

            if hasattr(module, "forward1"):
                graphs.append(module.forward1.graph)

            for graph in graphs:
                for node in graph.findAllNodes("aten::to"):
                    inputs = list(node.inputs())
                    for i in [1, 2]:  # dtype can be the second or third argument to aten::to()
                        if _node_get(inputs[i].node(), "value") == 5:
                            inputs[i].node().copyAttributes(float_node)

        model.apply(patch_float)
        patch_float(model.encode_image)
        patch_float(model.encode_text)

        model.float()

    return model, _transform(model.input_resolution.item())


def tokenize(texts: Union[str, List[str]], context_length: int = 77, truncate: bool = False) -> Union[torch.IntTensor, torch.LongTensor]:
    """
    Returns the tokenized representation of given input string(s)

    Parameters
    ----------
    texts : Union[str, List[str]]
        An input string or a list of input strings to tokenize

    context_length : int
        The context length to use; all CLIP models use 77 as the context length

    truncate: bool
        Whether to truncate the text in case its encoding is longer than the context length

    Returns
    -------
    A two-dimensional tensor containing the resulting tokens, shape = [number of input strings, context_length].
    We return LongTensor when torch version is <1.8.0, since older index_select requires indices to be long.
    """
    if isinstance(texts, str):
        texts = [texts]

    sot_token = _tokenizer.encoder["<|startoftext|>"]
    eot_token = _tokenizer.encoder["<|endoftext|>"]
    all_tokens = [[sot_token] + _tokenizer.encode(text) + [eot_token] for text in texts]
    #if packaging.version.parse(torch.__version__) < packaging.version.parse("1.8.0"):
    #    result = torch.zeros(len(all_tokens), context_length, dtype=torch.long)
    #else:
    result = torch.zeros(len(all_tokens), context_length, dtype=torch.int)

    for i, tokens in enumerate(all_tokens):
        if len(tokens) > context_length:
            if truncate:
                tokens = tokens[:context_length]
                tokens[-1] = eot_token
            else:
                raise RuntimeError(f"Input {texts[i]} is too long for context length {context_length}")
        result[i, :len(tokens)] = torch.tensor(tokens)

    return result
