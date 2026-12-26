# OSDFace sidecar

Standalone, localhost-only OSDFace face restoration at `POST /enhance`. The API accepts one 512×512 BGR PNG crop and returns a 512×512 BGR PNG. Requests run one at a time. A fixed per-request VAE generator seed makes identical crops repeatable.

Install from the repository root with Python 3.10:

```powershell
py -3.10 app/sidecar_osdface/setup_sidecar.py
```

Start after install:

```powershell
app/sidecar_osdface/.venv/Scripts/python.exe app/sidecar_osdface/server.py
```

`GET /health` reports readiness, device and precision. The server binds only to `127.0.0.1` (default port 8022). `POST /enhance` returns PNG bytes or HTTP 500 for invalid/non-finite output.

## Sources, artifacts and rights

The code is pinned to [jkwang28/OSDFace](https://github.com/jkwang28/OSDFace) commit `36114e227583d9ec06be047dede166112327e696`. Its `git archive` snapshot is 46,950,400 B (SHA-256 `e3c41a4f9376f7fbc2db7d7dbcb48a734f22210c103822195136fe238f96cd40`). The pinned [README](https://github.com/jkwang28/OSDFace/blob/36114e227583d9ec06be047dede166112327e696/README.md) links the OSDFace files below to the authors' public Google Drive folder. The official author-owned Hugging Face OSDFace repository currently has no weights (only README and `.gitattributes`).

| Artifact | Source | Size | SHA-256 |
|---|---|---:|---|
| OSDFace encoder checkpoint | [authors' Drive file](https://drive.google.com/uc?export=download&id=1ZY1CT9uEWv_1Lhp4a9a595yI_OhlJp0C) | 1,874,023,023 B | `d51ff7f0ddb0bd84b20b75b261ef01618ca6c3fded63f7b612be9e2d38257b23` |
| Prompt projection | [authors' Drive file](https://drive.google.com/uc?export=download&id=1FIB-Pmh2XKbcKE-t-78pVTOPcxLzTjT3) | 1,580,312 B | `3b13ab83fed678ed15cdc5acdf36a948630ea197a0d3bfcd693c040dd4d59876` |
| LoRA safetensors | [authors' Drive file](https://drive.google.com/uc?export=download&id=1fQd4HmKy30d5u3Xgkz3q6yxrC5086nFB) | 67,853,416 B | `bf7095b4d79f3e991eb6b27774e44e23cbee73998e1e5afa0bfab5e8cb9c834e` |
| SD 2.1 scheduler config | [pinned ModelScope file](https://modelscope.cn/models/stabilityai/stable-diffusion-2-1-base/resolve/967325ddb7b8149b35a10c8a147f79a77ece7472/scheduler/scheduler_config.json) | 346 B | `11ac5627d7df0fa344b875c4b5722b1767a8a2aa1684c2cf8b4d614300127234` |
| SD 2.1 base UNet config | [pinned ModelScope file](https://modelscope.cn/models/stabilityai/stable-diffusion-2-1-base/resolve/967325ddb7b8149b35a10c8a147f79a77ece7472/unet/config.json) | 911 B | `ce0c6d379e3b1d3e1f79338de70c80a1e36f17a6372439a8249b6fb0dfa1b608` |
| SD 2.1 base UNet FP16 safetensors | [pinned ModelScope file](https://modelscope.cn/models/stabilityai/stable-diffusion-2-1-base/resolve/967325ddb7b8149b35a10c8a147f79a77ece7472/unet/diffusion_pytorch_model.fp16.safetensors) | 1,731,904,736 B | `28ec9cf3b239c0751c201b1f6fb46b551df5862731b30a37aa1360101cb3fbab` |
| SD 2.1 VAE config | [pinned ModelScope file](https://modelscope.cn/models/stabilityai/stable-diffusion-2-1-base/resolve/967325ddb7b8149b35a10c8a147f79a77ece7472/vae/config.json) | 553 B | `424117cb534ce03497c41305ed868980123917b2b6abba4bbaa615e968772903` |
| SD 2.1 base VAE FP16 safetensors | [pinned ModelScope file](https://modelscope.cn/models/stabilityai/stable-diffusion-2-1-base/resolve/967325ddb7b8149b35a10c8a147f79a77ece7472/vae/diffusion_pytorch_model.fp16.safetensors) | 167,335,342 B | `3e4c08995484ee61270175e9e7a072b66a6e4eeb5f0c266667fe1f45b90daf9a` |

Only the SD scheduler and UNet/VAE config files needed by inference are downloaded besides those two weights; their sizes and SHA-256 values are pinned in `setup_sidecar.py`. The selected base model snapshot is ModelScope revision `967325ddb7b8149b35a10c8a147f79a77ece7472`; the official Stability AI Hugging Face repository returned HTTP 401 without authentication. No login or terms acceptance was attempted. The OSDFace authors explicitly point to this ModelScope repository in their README as the SD 2.1 alternative. Its model uploader is listed as `Cherrytest`, so it is an author-referenced mirror, not an independently verified Stability AI upload.

The pinned OSDFace [license](https://github.com/jkwang28/OSDFace/blob/36114e227583d9ec06be047dede166112327e696/LICENSE) is **OSDFace Non-Commercial Academic Research License 1.0**: it permits non-commercial academic research, education and scientific experimentation, and prohibits commercial product/service use without written permission. Its copyright year and holder are still literal placeholders, so the licensor identity is unverified. The base model card identifies [CreativeML Open RAIL++-M](https://huggingface.co/stabilityai/stable-diffusion-2/blob/main/LICENSE-MODEL). Check both licenses before use beyond evaluation.

Upstream `lq_embed/inference.py` loads the encoder `.ckpt` with pickle enabled. Setup applies a checked one-line patch to use PyTorch `weights_only=True`. The checkpoint includes a `ModelCheckpoint` metadata object; the server allowlists a local empty class for this metadata only and still uses the restricted weights-only unpickler for its tensor state. The projection `.pth` is also loaded with `weights_only=True`, and the base model/LoRA use safetensors. It does not run upstream `infer.py`, training code, or remote model code. Model inference itself remains pending GPU validation.
