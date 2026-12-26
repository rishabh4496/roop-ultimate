"""OSDFace localhost sidecar. Run with this directory's isolated Python."""

import json
import os
import sys
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
REPO = HERE / "OSDFace"
WEIGHTS = HERE / "weights" / "OSDFace"
BASE_MODEL = HERE / "weights" / "stable-diffusion-2-1-base"
_model = None
_device = "cpu"
_precision = "float32"
_inference_lock = threading.Lock()


def _load_model():
    global _model, _device, _precision
    if _model is not None:
        return _model

    import torch
    from diffusers import AutoencoderKL, DDIMScheduler, StableDiffusionPipeline, UNet2DConditionModel

    loader_source = (REPO / "lq_embed" / "inference.py").read_text(encoding="utf-8")
    if 'torch.load(args.img_encoder_weight, weights_only=True, map_location="cpu")' not in loader_source:
        raise RuntimeError("OSDFace encoder loader is not using weights_only=True; run setup_sidecar.py")

    sys.path.insert(0, str(REPO))
    from lq_embed import TwoLayerConv1x1, vqvae_encoder

    _device = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if _device.startswith("cuda") else torch.float32
    _precision = "float16" if dtype == torch.float16 else "float32"

    scheduler = DDIMScheduler.from_pretrained(str(BASE_MODEL), subfolder="scheduler")
    vae = AutoencoderKL.from_pretrained(
        str(BASE_MODEL), subfolder="vae", torch_dtype=dtype,
        variant="fp16", use_safetensors=True,
    ).to(_device).eval()
    unet = UNet2DConditionModel.from_pretrained(
        str(BASE_MODEL), subfolder="unet", torch_dtype=dtype,
        variant="fp16", use_safetensors=True,
    ).to(_device).eval()

    # The official checkpoint is safetensors; no remote code or pickle loading.
    pipe = StableDiffusionPipeline(vae, None, None, unet, scheduler, None, None)
    pipe.load_lora_weights(
        str(WEIGHTS), weight_name="pytorch_lora_weights.safetensors", adapter_name="osdface"
    )
    unet = pipe.unet.eval()
    del pipe

    args = SimpleNamespace(
        cat_prompt_embedding=False,
        use_att_pool=False,
        use_pos_embedding=False,
        learnable_pos_emb=False,
        img_encoder_weight=str(WEIGHTS / "associate_2.ckpt"),
    )
    # The checkpoint contains inert Lightning callback metadata beside its tensor state.
    checkpoint_metadata = type(
        "ModelCheckpoint", (), {"__module__": "pytorch_lightning.callbacks.model_checkpoint"}
    )
    torch.serialization.add_safe_globals([checkpoint_metadata])
    img_encoder = vqvae_encoder(args).to(device=_device, dtype=dtype).eval()

    embedding_change = TwoLayerConv1x1(512, 1024)
    state = torch.load(
        WEIGHTS / "embedding_change_weights.pth", map_location="cpu", weights_only=True
    )
    embedding_change.load_state_dict(state)
    embedding_change = embedding_change.to(device=_device, dtype=dtype).eval()

    alphas = scheduler.alphas_cumprod.to(device=_device, dtype=torch.float64)
    _model = (torch, vae, unet, img_encoder, embedding_change, alphas, dtype)
    return _model


def _enhance(png_bytes: bytes) -> bytes:
    import cv2
    import numpy as np

    if not png_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("expected PNG input")
    bgr = cv2.imdecode(np.frombuffer(png_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None or bgr.shape != (512, 512, 3):
        raise ValueError("expected a decodable 512x512 PNG face crop")
    torch, vae, unet, img_encoder, embedding_change, alphas, dtype = _load_model()

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    image = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device=_device, dtype=dtype)
    image = image * 2.0 - 1.0
    with torch.inference_mode():
        prompt = embedding_change(img_encoder(image)).reshape(1, 77, -1)
        generator = torch.Generator(device=_device).manual_seed(0)
        latent = vae.encode(image).latent_dist.sample(generator=generator) * vae.config.scaling_factor
        timestep = 399
        prediction = unet(latent, timestep, encoder_hidden_states=prompt).sample
        sample = latent.double()
        predicted_noise = prediction.double()
        alpha = alphas[timestep]
        beta = 1.0 - alpha
        restored_latent = (sample - beta.sqrt() * predicted_noise) / alpha.sqrt()
        restored = vae.decode(restored_latent.to(dtype) / vae.config.scaling_factor).sample
        if not torch.isfinite(restored).all().item():
            raise RuntimeError("OSDFace produced non-finite output")
        restored = ((restored.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)[0]
        output_rgb = restored.permute(1, 2, 0).cpu().numpy()

    ok, encoded = cv2.imencode(".png", cv2.cvtColor(output_rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise RuntimeError("could not encode enhanced PNG")
    return encoded.tobytes()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_args):
        pass

    def _send(self, status, body, content_type="application/json"):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path != "/health":
            self._send(404, b'{"error":"not found"}')
            return
        self._send(200, json.dumps({
            "ok": True, "model": "OSDFace", "device": _device, "precision": _precision
        }).encode())

    def do_POST(self):
        if self.path != "/enhance":
            self._send(404, b'{"error":"not found"}')
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if size <= 0 or size > 16 * 1024 * 1024:
                raise ValueError("invalid PNG request size")
            data = self.rfile.read(size)
            if len(data) != size:
                raise ValueError("incomplete request body")
            with _inference_lock:
                result = _enhance(data)
            self._send(200, result, "image/png")
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            self._send(500, json.dumps({"error": str(exc)}).encode())


def main():
    port = int(sys.argv[1] if len(sys.argv) > 1 else os.environ.get("OSDFACE_SIDECAR_PORT", "8022"))
    try:
        _load_model()
    except Exception:
        traceback.print_exc()
        raise SystemExit("OSDFace model failed to load")
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"[OSDFace sidecar] ready on 127.0.0.1:{port} ({_device}, {_precision})", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
