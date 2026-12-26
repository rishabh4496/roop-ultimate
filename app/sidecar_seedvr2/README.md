# SeedVR2 3B sidecar (whole-video finishing)

Isolated sidecar for [ByteDance-Seed SeedVR2 3B](https://huggingface.co/ByteDance-Seed/SeedVR2-3B)
one-step video restoration, using the standalone CLI in
[`numz/ComfyUI-SeedVR2_VideoUpscaler`](https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler)
with `.safetensors` weights from [`numz/SeedVR2_comfyUI`](https://huggingface.co/numz/SeedVR2_comfyUI).
Follows the isolation pattern of `app/sidecar_keep/`: own `.venv`, never touches `app/env`.

## Why this source was picked

| Source | Format / Contents | License | Decision |
|---|---|---|---|
| `numz/ComfyUI-SeedVR2_VideoUpscaler` + `numz/SeedVR2_comfyUI` | Standalone `inference_cli.py` (no ComfyUI needed), BlockSwap, streaming chunks, tiled VAE; 3B fp8/fp16 `.safetensors` + shared fp16 VAE | Apache-2.0 | **Picked** — smallest Windows/12GB path without ComfyUI or Linux `apex` |
| `Comfy-Org/SeedVR2` | Native ComfyUI repackaged `.safetensors` (adds int8/nvfp4/mxfp8; identical VAE SHA-256; 3B fp16 embeds `pos_emb`/`neg_emb` so +1.25 MB) | Apache-2.0 | Rejected for standalone CLI: `numz` CLI expects separate `pos_emb.pt`/`neg_emb.pt` and `numz/SeedVR2_comfyUI` hashes |
| `ByteDance-Seed/SeedVR` + `ByteDance-Seed/SeedVR2-3B` | Raw `.pth` (13.57 GB fp32 3B, 1.00 GB VAE), Linux-only `apex` wheels, no BlockSwap/tiling CLI | Apache-2.0 | Rejected for Windows 12GB |

Note: `numz/ComfyUI-SeedVR2_VideoUpscaler` README marks the repo in maintenance mode in favor of
native ComfyUI integration (v0.28.0+), so the commit and file revisions are pinned below.

## Pinned revisions, sizes, SHA-256, and licenses

- **Code:** `https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler` @ `f7362118d67db1045f4374428a0f5c814c7d0b7a` (Apache-2.0)
  - `LICENSE`: 11,535 B, `fa62fea050d25dbb5915b80cbb0a27b43317fe3c3fc614c0142b7d7429b24a3c`
  - `pos_emb.pt`: 595,100 B, `fa07a14844314772266b66c3b95deb0027696d8fe7065721263db5176f45d799` (matches `ByteDance-Seed/SeedVR2-3B`)
  - `neg_emb.pt`: 656,540 B, `6a43e5800ef2354f1c156d27535834da055cbec8248298b8923492bba2076581` (matches `ByteDance-Seed/SeedVR2-3B`)
- **Weights:** `https://huggingface.co/numz/SeedVR2_comfyUI` @ `09ced71023636e9bc8cdf9cdecfb2625d1e691e8` (Apache-2.0)
  - `seedvr2_ema_3b_fp8_e4m3fn.safetensors`: 3,391,544,696 B, `3bf1e43ebedd570e7e7a0b1b60d6a02e105978f505c8128a241cde99a8240cff`
  - `seedvr2_ema_3b_fp16.safetensors`: 6,783,018,808 B, `2fd0e03a3dad24e07086750360727ca437de4ecd456f769856e960ae93e2b304`
  - `ema_vae_fp16.safetensors`: 501,324,814 B, `20678548f420d98d26f11442d3528f8b8c94e57ee046ef93dbb7633da8612ca1` (identical to `Comfy-Org/SeedVR2`)

## Security audit summary

- `torch.load` in `src/core/generation_utils.py:537-538` (`pos_emb.pt`/`neg_emb.pt`) and `src/core/model_loader.py:149` uses `weights_only=True`.
- Main model/VAE weights load via `safetensors.torch.load_file`.
- No `pickle`, `trust_remote_code`, `exec`, or HTTP server/socket listeners.
- Note: `src/common/config.py:25` registers `OmegaConf.register_new_resolver("eval", eval)` for arithmetic expressions in bundled `configs_3b/main.yaml:18,32-34`; do not pass untrusted YAML or dotlist overrides to `load_config`.
- Only `subprocess` call is `FFMPEGVideoWriter` invoking `ffmpeg` without `shell=True`.
- Only network code is `src/utils/downloads.py` (bypassed when `setup_sidecar.py` pre-populates `weights/` and `.validation_cache.json`).

## Layout

```text
app/sidecar_seedvr2/
├── README.md
├── requirements.txt
├── setup_sidecar.py
├── run_seedvr2.py
├── .venv/                              (gitignored)
├── ComfyUI-SeedVR2_VideoUpscaler/      (gitignored)
└── weights/                            (gitignored)
```

## Install & Usage

```powershell
python app\sidecar_seedvr2\setup_sidecar.py
python app\sidecar_seedvr2\run_seedvr2.py input.mp4 output.mp4 1080
python app\sidecar_seedvr2\run_seedvr2.py input.png output.png 1080 --model fp16
```

Defaults are 12GB-safe: `--model fp8`, `--blocks-to-swap 24` (`32` for `fp16`),
`--swap_io_components`, CPU offload, tiled VAE (`512` px, `64` px overlap),
`--chunk-size 33`, `--temporal-overlap 3`, fixed `--seed 42`, `--color-correction lab`.
The native CLI drops audio; `run_seedvr2.py` muxes the original audio back with `ffmpeg`
unless `--no-audio` is passed.

SeedVR2 is a **video** model: feed it a whole finished clip (not single face crops) to keep
temporal consistency.
