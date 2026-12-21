"""InStyleSwapper256 A/B/C and CSCS — the wiring, and the trap CSCS exposed.

Both models come from VisoMaster (GPL-3.0). Two things about them are not
guessable from the spec table and were measured instead; the numbers live in the
comments beside the entries. What this file guards is the WIRING, plus the one
place where adding CSCS proved an existing rule wrong.

THE TRAP: `model_has_mask` was `len(outputs) > 1`, on the reasoning that whether
a net emits a mask is a property of the file rather than a hand-kept flag. That
reasoning is right and the test was still wrong — CSCS's export leaks nine
internal attribute tensors next to the image, the first being (1, 1024, 2, 2).
Counting outputs reads that as a mask and the pipeline composites a
1024-channel feature map. A mask is a SINGLE-CHANNEL map the size of the output,
so the check asks for that shape.
"""

import os
import re
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE = os.path.dirname(os.path.abspath(__file__))
APP = os.path.dirname(HERE)
REPO = os.path.dirname(APP)
if APP not in sys.path:
    sys.path.insert(0, APP)
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from roop.processors.FaceSwapInsightFace import (          # noqa: E402
    FaceSwapInsightFace, SWAP_MODELS)

NEW = ["instyleswapper_a", "instyleswapper_b", "instyleswapper_c", "cscs"]
API_SRC = open(os.path.join(APP, 'api.py'), encoding='utf-8').read()
FU_SRC = open(os.path.join(APP, 'roop', 'face_util.py'), encoding='utf-8').read()


class _Out:
    def __init__(self, shape):
        self.shape = shape


class _Sess:
    def __init__(self, *shapes):
        self._o = [_Out(s) for s in shapes]

    def get_outputs(self):
        return self._o


class Registry(unittest.TestCase):

    def test_the_new_models_are_registered(self):
        for k in NEW:
            self.assertIn(k, SWAP_MODELS)

    def test_every_spec_is_complete(self):
        """A missing key here is an AttributeError three hours into a render."""
        required = ("file", "url", "output_size", "mean", "standard_deviation",
                    "denormalize", "embedding", "template")
        for k in NEW:
            for field in required:
                self.assertIn(field, SWAP_MODELS[k], f"{k} has no {field}")

    def test_instyleswapper_uses_the_inswapper_identity_path(self):
        """It carries its own emap, so no crossface converter is involved."""
        for k in NEW[:3]:
            s = SWAP_MODELS[k]
            self.assertEqual(s["embedding"], "normed_emap")
            self.assertNotIn("converter_url", s)
            self.assertEqual(s["output_size"], 256)

    def test_instyleswapper_normalization_is_the_measured_one(self):
        """[-1,1] returns NaN from these exports — this is the only one that runs."""
        for k in NEW[:3]:
            s = SWAP_MODELS[k]
            self.assertEqual(s["mean"], [0.0, 0.0, 0.0])
            self.assertEqual(s["standard_deviation"], [1.0, 1.0, 1.0])
            self.assertFalse(s["denormalize"])

    def test_the_three_variants_differ_only_by_checkpoint(self):
        """Same architecture, three trainings. If one drifts, that is a typo."""
        a, b, c = (SWAP_MODELS[k] for k in NEW[:3])
        for field in ("output_size", "mean", "standard_deviation", "denormalize",
                      "embedding", "template"):
            self.assertEqual(a[field], b[field], field)
            self.assertEqual(a[field], c[field], field)
        self.assertEqual(len({a["file"], b["file"], c["file"]}), 3)

    def test_cscs_declares_its_own_identity_pair(self):
        """CSCS does NOT reuse buffalo_l's embedding — that is the whole point of
        it, and a missing url here would silently leave the sessions unbuilt."""
        s = SWAP_MODELS["cscs"]
        self.assertEqual(s["embedding"], "cscs_dual")
        for field in ("recognizer_file", "recognizer_url",
                      "id_adapter_file", "id_adapter_url", "source_crop_key"):
            self.assertIn(field, s)
        self.assertTrue(s["denormalize"])
        self.assertEqual(s["mean"], [0.5, 0.5, 0.5])

    def test_every_source_crop_key_is_actually_attached(self):
        """A spec naming a crop face_util never builds gives a swapper with no
        identity at all — and _compute_latent can only return None for it."""
        for key, spec in SWAP_MODELS.items():
            crop_key = spec.get("source_crop_key")
            if crop_key:
                self.assertIn(f"'{crop_key}'", FU_SRC,
                              f"{key} wants {crop_key}, which _attach_source_crops "
                              f"does not create")

    def test_every_registered_model_is_offered_in_the_ui(self):
        """A model the dropdown cannot reach is a model nobody runs."""
        m = re.search(r'"swap_models":\s*\[(.*?)\]', API_SRC, re.S)
        self.assertIsNotNone(m, "could not find swap_models in api.py")
        offered = set(re.findall(r'"([a-z0-9_]+)"', m.group(1)))
        missing = sorted(set(SWAP_MODELS) - offered)
        self.assertEqual(missing, [], f"registered but not selectable: {missing}")

    def test_the_ui_offers_nothing_that_does_not_exist(self):
        m = re.search(r'"swap_models":\s*\[(.*?)\]', API_SRC, re.S)
        offered = set(re.findall(r'"([a-z0-9_]+)"', m.group(1)))
        unknown = sorted(offered - set(SWAP_MODELS))
        self.assertEqual(unknown, [], f"offered but not registered: {unknown}")


class MaskDetection(unittest.TestCase):
    """`_graph_emits_mask` — shape, not output count."""

    def setUp(self):
        self.f = FaceSwapInsightFace._graph_emits_mask

    def test_a_real_mask_is_detected(self):
        self.assertTrue(self.f(_Sess([1, 3, 256, 256], [1, 1, 256, 256]), 256))

    def test_a_rank3_mask_is_detected(self):
        self.assertTrue(self.f(_Sess([1, 3, 256, 256], [1, 256, 256]), 256))

    def test_cscs_leaked_feature_tensors_are_NOT_a_mask(self):
        """The exact shape CSCS emits as output[1], plus the rest of its nine."""
        s = _Sess([1, 3, 256, 256], [1, 1024, 2, 2], [1, 2048, 4, 4],
                  [1, 1024, 8, 8], [1, 512, 16, 16], [1, 256, 32, 32],
                  [1, 128, 64, 64], [1, 64, 128, 128], [1, 64, 256, 256], [1])
        self.assertFalse(self.f(s, 256))

    def test_a_single_output_net_has_no_mask(self):
        self.assertFalse(self.f(_Sess([1, 3, 256, 256]), 256))

    def test_a_wrong_sized_single_channel_output_is_not_a_mask(self):
        self.assertFalse(self.f(_Sess([1, 3, 256, 256], [1, 1, 64, 64]), 256))

    def test_symbolic_spatial_dims_are_tolerated(self):
        """A dynamic export still declares its CHANNEL count, which is the part
        that separates a mask from a leaked feature map."""
        self.assertTrue(self.f(_Sess([1, 3, 256, 256], [1, 1, 'h', 'w']), 256))
        self.assertFalse(self.f(_Sess([1, 3, 256, 256], [1, 64, 'h', 'w']), 256))

    def test_odd_ranks_are_not_a_mask(self):
        self.assertFalse(self.f(_Sess([1, 3, 256, 256], [1]), 256))
        self.assertFalse(self.f(_Sess([1, 3, 256, 256], [1, 512]), 256))


class CscsLatent(unittest.TestCase):

    def test_a_missing_source_crop_returns_None_not_a_wrong_embedding(self):
        """Falling back to buffalo_l's vector would be worse than useless: it is
        a different space, so the swap would confidently render nobody."""
        p = object.__new__(FaceSwapInsightFace)
        p.embedding_mode = "cscs_dual"
        p.loaded_model_key = "cscs"
        p.source_crop_key = "_src_crop_ffhq_112"

        class _Face(dict):
            pass

        self.assertIsNone(p._compute_latent(_Face()))


class P1BArtifactAdmission(unittest.TestCase):
    """Direct model loaders must reject unadmitted artifacts before I/O."""

    def test_generic_clip_loader_checks_admission_before_download(self):
        from clip import clip as clip_module

        with patch.object(clip_module, "is_admitted", return_value=False), \
                patch.object(clip_module, "_download") as download:
            with self.assertRaisesRegex(RuntimeError, "lacks exact admitted path"):
                clip_module.load("ViT-B/16", device="cpu")
        download.assert_not_called()

    def test_generic_clip_loader_rejects_unadmitted_local_checkpoint_before_torch_load(self):
        from clip import clip as clip_module

        with tempfile.NamedTemporaryFile(suffix=".pt") as checkpoint, \
                patch.object(clip_module, "is_admitted_path", return_value=False), \
                patch.object(clip_module.torch.jit, "load") as jit_load, \
                patch.object(clip_module.torch, "load") as state_load:
            with self.assertRaisesRegex(RuntimeError, "Local CLIP checkpoint is not admitted"):
                clip_module.load(checkpoint.name, device="cpu")
        jit_load.assert_not_called()
        state_load.assert_not_called()

    def test_clip_private_downloader_uses_admission_before_shared_transport(self):
        from clip import clip as clip_module
        from roop import model_integrity

        with patch.object(model_integrity, "download_resumable") as transport:
            with self.assertRaisesRegex(RuntimeError, "lacks exact admitted path"):
                clip_module._download(clip_module._MODELS["ViT-B/16"])
        transport.assert_not_called()

    def test_admitted_clip_private_downloader_uses_shared_verified_transport(self):
        import hashlib
        from pathlib import Path
        from clip import clip as clip_module
        from roop import model_integrity

        url = clip_module._MODELS["ViT-B/16"]
        record = {
            "id": "clip-vit-b-16",
            "path": "models/CLIP/ViT-B-16.pt",
            "expected_size_bytes": 4,
            "sha256": hashlib.sha256(b"test").hexdigest(),
            "acquisition_urls": [url],
        }
        destination = Path(clip_module.__file__).resolve().parents[2] / record["path"]
        with patch.object(clip_module, "load_registry", return_value={record["id"]: record}), \
                patch.object(clip_module, "is_admitted", return_value=True), \
                patch.object(clip_module, "is_admitted_path", return_value=True), \
                patch.object(model_integrity, "download_resumable", return_value=str(destination)) as transport:
            result = clip_module._download(url, allow_network=True)
        self.assertEqual(result, str(destination))
        transport.assert_called_once_with(
            url, str(destination), expected_size=4,
            expected_sha256=hashlib.sha256(b"test").hexdigest(),
        )

    def test_clip_local_artifact_bytes_are_checked_before_any_model_load(self):
        from clip import clip as clip_module
        from roop import model_integrity

        with tempfile.TemporaryDirectory() as root:
            checkpoint = os.path.join(root, "checkpoint.pt")
            with open(checkpoint, "wb") as output:
                output.write(b"evil")
            with patch.object(clip_module, "_record_for_path", return_value={"id": "test"}), \
                    patch.object(model_integrity, "require_admitted_model_file",
                                 side_effect=RuntimeError("model bytes changed or do not match the admitted SHA256")) as verify, \
                    patch.object(clip_module.torch.jit, "load") as jit_load, \
                    patch.object(clip_module.torch, "load") as state_load:
                with self.assertRaisesRegex(RuntimeError, "do not match the admitted SHA256"):
                    clip_module.verify_admitted_file(checkpoint)
            verify.assert_called_once_with(checkpoint)
            jit_load.assert_not_called()
            state_load.assert_not_called()

    def test_clipseg_rejects_pipeline_before_model_construction(self):
        from roop.processors import Mask_Clip2Seg as mask_module

        processor = mask_module.Mask_Clip2Seg()
        self.assertFalse(mask_module.is_admitted("clipseg-pipeline"))
        with patch.object(mask_module, "CLIPDensePredT") as constructor:
            with self.assertRaisesRegex(RuntimeError, "CLIPSeg is blocked"):
                processor.Initialize({"devicename": "cpu"})
        constructor.assert_not_called()

    def test_clipseg_direct_checkpoint_helper_rejects_before_download(self):
        from clip import clip as clip_module
        from clip import clipseg

        self.assertFalse(clip_module.is_admitted("clip-vit-b-16"))
        with patch.object(clip_module, "_download") as download:
            with self.assertRaisesRegex(RuntimeError, "CLIP ViT-B/16 is blocked"):
                clipseg.clip_load_untrained("ViT-B/16")
        download.assert_not_called()

    def test_clipseg_checkpoint_and_optional_shift_are_denied_at_load_seam(self):
        from clip.clipseg import load_admitted_checkpoint

        for path, artifact_id in (
                ("unverified-rd64-uni-refined.pth", "prewarm-clip-rd64-uni-refined"),
                ("unverified-shift-text-to-vis.pth", "clipseg-shift-text-to-vis")):
            with self.subTest(artifact_id=artifact_id), patch("torch.load") as load:
                with self.assertRaisesRegex(RuntimeError, "lacks exact admitted path"):
                    load_admitted_checkpoint(path, artifact_id)
            load.assert_not_called()

    def test_musetalk_rejects_pipeline_before_model_import(self):
        from roop.processors import Lipsync_MuseTalk as module

        processor = module.Lipsync_MuseTalk()
        self.assertFalse(module.is_admitted("musetalk-v15-pipeline"))
        with self.assertRaisesRegex(RuntimeError, "MuseTalk is blocked"):
            processor.Initialize({"devicename": "cpu"})

    def test_musetalk_cache_load_never_retries_with_network_enabled(self):
        from roop.processors import Lipsync_MuseTalk as module

        calls = []

        def local_loader(*args, **kwargs):
            calls.append((args, kwargs))
            raise FileNotFoundError("cache miss")

        with self.assertRaisesRegex(RuntimeError, "automatic network acquisition is disabled"):
            module._load_local_only(local_loader, "model/repo", cache_dir="cache")
        self.assertEqual(len(calls), 1)
        self.assertTrue(calls[0][1]["local_files_only"])

    def test_musetalk_verifies_every_cached_snapshot_file_before_model_load(self):
        from roop.processors import Lipsync_MuseTalk as module
        from roop import model_integrity

        with tempfile.TemporaryDirectory() as root:
            config = os.path.join(root, "config.json")
            weights = os.path.join(root, "weights.safetensors")
            for path in (config, weights):
                with open(path, "wb") as output:
                    output.write(b"local fixture")
            with patch.object(model_integrity, "require_admitted_model_file",
                              side_effect=lambda path: path) as verify:
                self.assertEqual(module._verify_local_snapshot(root), root)
            self.assertEqual({call.args[0] for call in verify.call_args_list}, {config, weights})

            with patch.object(model_integrity, "require_admitted_model_file",
                              side_effect=RuntimeError("unlisted snapshot file")) as verify:
                with self.assertRaisesRegex(RuntimeError, "unlisted snapshot file"):
                    module._verify_local_snapshot(root)
            self.assertEqual(verify.call_count, 1)

    def test_wav2lip_existing_checkpoint_is_denied_before_ort_session(self):
        import builtins
        from roop.processors import Lipsync_Wav2Lip as module

        with tempfile.TemporaryDirectory() as root:
            checkpoint = os.path.join(root, module._WAV2LIP_FILE)
            with open(checkpoint, "wb") as output:
                output.write(b"unverified checkpoint")
            original_import = builtins.__import__

            def reject_onnxruntime(name, *args, **kwargs):
                if name == "onnxruntime":
                    raise AssertionError("Wav2Lip must check rights and bytes before ORT import")
                return original_import(name, *args, **kwargs)

            processor = module.Lipsync_Wav2Lip()
            with patch.object(module, "resolve_relative_path", return_value=root), \
                    patch.object(module, "is_admitted", return_value=False), \
                    patch("builtins.__import__", side_effect=reject_onnxruntime):
                processor.Initialize()
            self.assertIsNone(processor.session)
            self.assertTrue(processor._ready)

    def test_adaface_download_route_denies_unregistered_artifact_before_network(self):
        from roop import model_integrity
        from roop import recognizer_adaface as module

        with patch.object(model_integrity, "download_resumable") as download:
            with self.assertRaisesRegex(RuntimeError, "no approved size and SHA256|blocked by rights status"):
                module.download()
        download.assert_not_called()

    def test_keep_setup_rejects_before_creating_or_installing_sidecar(self):
        import sidecar_keep.setup_sidecar as setup
        import urllib.request

        self.assertFalse(setup.is_admitted("keep-sidecar-runtime"))
        with patch.object(setup, "run") as run, \
                patch.object(setup, "venv_python") as venv_python, \
                patch.object(urllib.request, "urlretrieve") as urlretrieve:
            with self.assertRaisesRegex(RuntimeError, "KEEP setup is blocked"):
                setup.main()
        run.assert_not_called()
        venv_python.assert_not_called()
        urlretrieve.assert_not_called()

    def test_keep_setup_command_helper_also_fails_closed(self):
        import sidecar_keep.setup_sidecar as setup

        with patch.object(setup.subprocess, "run") as subprocess_run:
            with self.assertRaisesRegex(RuntimeError, "KEEP setup is blocked"):
                setup.run(["git", "clone", setup.REPO_URL, setup.REPO])
        subprocess_run.assert_not_called()

    def test_keep_weight_loader_denies_before_shared_transport(self):
        import sidecar_keep.setup_sidecar as setup
        from roop import model_integrity

        with patch.object(model_integrity, "download_resumable") as transport:
            with self.assertRaisesRegex(RuntimeError, "KEEP checkpoint is blocked"):
                setup._download_weight(setup.WEIGHT_URLS[0],
                                       os.path.join(setup.WEIGHTS, "KEEP-b76feb75.pth"))
        transport.assert_not_called()

    def test_admitted_keep_weight_uses_shared_verified_transport(self):
        import hashlib
        import sidecar_keep.setup_sidecar as setup
        from pathlib import Path
        from roop import model_integrity

        url = setup.WEIGHT_URLS[0]
        record = {
            "id": "keep-b76feb75",
            "path": "app/sidecar_keep/weights/KEEP-b76feb75.pth",
            "expected_size_bytes": 4,
            "sha256": hashlib.sha256(b"test").hexdigest(),
            "acquisition_urls": [url],
        }
        destination = os.path.join(setup.WEIGHTS, "KEEP-b76feb75.pth")
        with patch.object(setup, "load_registry", return_value={record["id"]: record}), \
                patch.object(setup, "is_admitted", return_value=True), \
                patch.object(setup, "is_admitted_path", return_value=True), \
                patch.object(model_integrity, "download_resumable", return_value=destination) as transport:
            result = setup._download_weight(url, destination)
        self.assertEqual(result, destination)
        transport.assert_called_once_with(
            url,
            str(Path(destination).resolve(strict=False)),
            expected_size=4,
            expected_sha256=hashlib.sha256(b"test").hexdigest(),
        )

    def test_existing_keep_sidecar_rejects_checkpoint_before_torch_import(self):
        import builtins
        import sidecar_keep.server as server

        self.assertFalse(server.is_admitted("keep-sidecar-runtime"))
        original_import = builtins.__import__

        def reject_torch(name, *args, **kwargs):
            if name == "torch":
                raise AssertionError("KEEP must reject before importing its runtime")
            return original_import(name, *args, **kwargs)

        with patch.object(server, "_model", None), patch("builtins.__import__", side_effect=reject_torch):
            with self.assertRaisesRegex(RuntimeError, "KEEP sidecar is blocked"):
                server._load_model()

    def test_existing_keep_sidecar_rechecks_admission_before_reusing_model(self):
        import sidecar_keep.server as server

        cached_model = object()
        with patch.object(server, "_model", cached_model), \
                patch.object(server, "is_admitted", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "KEEP sidecar is blocked"):
                server._load_model()

    def test_existing_keep_sidecar_verifies_exact_checkpoint_before_torch(self):
        import builtins
        from roop import model_integrity
        import sidecar_keep.server as server

        original_import = builtins.__import__

        def reject_torch(name, *args, **kwargs):
            if name == "torch":
                raise AssertionError("KEEP must verify exact checkpoint bytes before importing torch")
            return original_import(name, *args, **kwargs)

        with patch.object(server, "_model", None), \
                patch.object(server, "is_admitted", return_value=True), \
                patch.object(server, "is_admitted_path", return_value=True), \
                patch.object(model_integrity, "require_admitted_model_file",
                             side_effect=RuntimeError("synthetic exact-byte denial")) as verify, \
                patch("builtins.__import__", side_effect=reject_torch):
            with self.assertRaisesRegex(RuntimeError, "synthetic exact-byte denial"):
                server._load_model()
        verify.assert_called_once_with(server.WEIGHT)

    def test_keep_sidecar_does_not_start_health_server_when_model_is_blocked(self):
        import sidecar_keep.server as server

        with patch.object(server, "_load_model", side_effect=RuntimeError("blocked")), \
                patch.object(server, "ThreadingHTTPServer") as http_server, \
                patch.object(server.traceback, "print_exc"), \
                patch.object(server.sys, "argv", ["keep-sidecar"]):
            with self.assertRaises(SystemExit) as exit_result:
                server.main()
        self.assertEqual(exit_result.exception.code, 1)
        http_server.assert_not_called()

    def test_tile_diffusion_rejects_unadmitted_local_pipeline(self):
        from roop import tile_diffusion as module

        class _Cuda:
            @staticmethod
            def is_available():
                return False

        class _Torch:
            cuda = _Cuda()

        engine = module.TileDiffusionEngine(device="cpu", model_name="unverified-test-bundle")
        with patch.object(module, "_get_torch", return_value=_Torch()), \
                patch.object(module.os.path, "exists", return_value=True):
            self.assertFalse(module.is_admitted("tile-diffusion-local-pipeline"))
            with self.assertRaisesRegex(RuntimeError, "Tile Diffusion checkpoint is blocked"):
                engine.initialize()
        self.assertFalse(engine.is_initialized)

    def test_tile_diffusion_discards_cached_pipeline_after_admission_revocation(self):
        from roop import tile_diffusion as module

        engine = module.TileDiffusionEngine(device="cpu")
        engine.pipeline = object()
        engine.is_initialized = True
        with patch.object(module, "is_admitted", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "Tile Diffusion checkpoint is blocked"):
                engine.initialize()
        self.assertIsNone(engine.pipeline)
        self.assertFalse(engine.is_initialized)

    def test_tile_diffusion_verifies_each_checkpoint_file_and_stops_before_pipeline_load(self):
        import types
        from roop import tile_diffusion as module
        from roop import model_integrity
        from unittest.mock import Mock

        with tempfile.TemporaryDirectory() as root:
            config = os.path.join(root, "model_index.json")
            weights = os.path.join(root, "unet", "diffusion_pytorch_model.safetensors")
            os.makedirs(os.path.dirname(weights))
            for path in (config, weights):
                with open(path, "wb") as output:
                    output.write(b"local fixture")
            with patch.object(model_integrity, "require_admitted_model_file",
                              side_effect=lambda path: path) as verify:
                self.assertEqual(module._verify_local_checkpoint_tree(root), root)
            self.assertEqual({call.args[0] for call in verify.call_args_list}, {config, weights})

            fake_pipeline = type("FakePipeline", (), {"from_pretrained": Mock()})
            fake_diffusers = types.ModuleType("diffusers")
            fake_diffusers.AutoPipelineForImage2Image = fake_pipeline
            with patch.object(module, "_verify_local_checkpoint_tree",
                              side_effect=RuntimeError("unlisted checkpoint file")), \
                    patch.object(module, "is_admitted", return_value=True), \
                    patch.object(module.os.path, "exists", return_value=True), \
                    patch.object(module, "_get_torch", return_value=type(
                        "Torch", (), {"cuda": type("Cuda", (), {"is_available": staticmethod(lambda: False)})()})()), \
                    patch.dict(sys.modules, {"diffusers": fake_diffusers}):
                engine = module.TileDiffusionEngine(device="cpu", model_name="synthetic")
                with self.assertRaisesRegex(RuntimeError, "unlisted checkpoint file"):
                    engine.initialize()
            fake_pipeline.from_pretrained.assert_not_called()

    def test_tile_diffusion_load_is_local_only_and_selected_failure_is_not_fallback_success(self):
        import types
        from unittest.mock import Mock
        from roop import tile_diffusion as module

        fake_torch = type(
            "Torch", (), {"cuda": type("Cuda", (), {"is_available": staticmethod(lambda: False)})(),
                          "float16": "fp16", "float32": "fp32"})()
        fake_diffusers = types.ModuleType("diffusers")
        loaded_pipeline = type("Pipeline", (), {"enable_attention_slicing": lambda self: None,
                                                  "to": lambda self, device: self})()
        fake_diffusers.AutoPipelineForImage2Image = type(
            "AutoPipeline", (), {"from_pretrained": Mock(return_value=loaded_pipeline)})
        engine = module.TileDiffusionEngine(device="cpu", model_name="synthetic")
        with patch.object(module, "is_admitted", return_value=True), \
                patch.object(module.os.path, "exists", return_value=True), \
                patch.object(module, "_verify_local_checkpoint_tree", return_value="verified-local-dir"), \
                patch.object(module, "_get_torch", return_value=fake_torch), \
                patch.dict(sys.modules, {"diffusers": fake_diffusers}):
            engine.initialize()
        fake_diffusers.AutoPipelineForImage2Image.from_pretrained.assert_called_once()
        self.assertTrue(fake_diffusers.AutoPipelineForImage2Image.from_pretrained.call_args.kwargs["local_files_only"])
        self.assertTrue(engine.is_initialized)
        self.assertIs(engine.pipeline, loaded_pipeline)

        failed_pipeline = type("AutoPipeline", (), {
            "from_pretrained": Mock(side_effect=OSError("local files incomplete"))})
        fake_diffusers.AutoPipelineForImage2Image = failed_pipeline
        retry = module.TileDiffusionEngine(device="cpu", model_name="synthetic")
        with patch.object(module, "is_admitted", return_value=True), \
                patch.object(module.os.path, "exists", return_value=True), \
                patch.object(module, "_verify_local_checkpoint_tree", return_value="verified-local-dir"), \
                patch.object(module, "_get_torch", return_value=fake_torch), \
                patch.dict(sys.modules, {"diffusers": fake_diffusers}):
            with self.assertRaisesRegex(RuntimeError, "selected admitted Tile Diffusion checkpoint could not be loaded locally"):
                retry.initialize()
        self.assertIsNone(retry.pipeline)
        self.assertFalse(retry.is_initialized)
        self.assertTrue(failed_pipeline.from_pretrained.call_args.kwargs["local_files_only"])

    def test_trt_builder_rejects_unadmitted_model_before_file_or_network(self):
        import tools.build_trt_engines as builder

        artifact_id = builder._BUILDER_ARTIFACT_IDS["inswapper_128.onnx"]
        self.assertFalse(builder.is_admitted(artifact_id))
        with tempfile.TemporaryDirectory() as root, \
                patch("roop.model_integrity.download_resumable") as transport:
            destination = os.path.join(root, "inswapper_128.onnx")
            with self.assertRaisesRegex(RuntimeError, "not admitted"):
                builder.download_file("https://example.invalid/model.onnx", destination)
            transport.assert_not_called()
            self.assertFalse(os.path.exists(destination))


class RegistryContractParity(unittest.TestCase):
    """Every registry-backed swapper has a contract built from SWAP_MODELS.

    The reverse (every contract key has a registry name) is not an invariant:
    SWAP_MODELS also holds swappers that run outside the registry.
    """

    def test_every_registry_name_has_a_spec_and_a_contract(self):
        from roop.processors.frame.model_registry import DEFAULT_REGISTRY
        from roop.swapper_contract import contract_for
        names = DEFAULT_REGISTRY.names()
        self.assertTrue(names)
        for name in names:
            key = DEFAULT_REGISTRY.spec_key(name)
            self.assertIsNotNone(key, f"{name} has no SWAP_MODELS key")
            self.assertIn(key, SWAP_MODELS, f"{name} -> {key} is not in SWAP_MODELS")
            self.assertEqual(contract_for(key, SWAP_MODELS[key]).key, key)


if __name__ == '__main__':
    unittest.main()
