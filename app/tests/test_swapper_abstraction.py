"""The swap_model flag -> SWAP_MODELS key routing (roop.swapper_contract)."""
from pathlib import Path

import pytest

from roop import swapper_contract as sc

APP_DIR = Path(__file__).resolve().parents[1]

# ── swap_model flag routing: zero breaking changes ────────────────────────────

KNOWN = ("inswapper", "reswapper", "hyperswap", "hyperswap_1b", "hyperswap_1c",
         "hififace", "realswap", "simswap", "ghost_1")


class TestFlagRouting:
    @pytest.mark.parametrize("key", KNOWN)
    def test_existing_keys_pass_through(self, key):
        assert sc.canonical_swap_model(key) == key
        assert sc.resolve_swap_model_key(key, KNOWN) == key

    @pytest.mark.parametrize("name, key", [
        ("hififace_256", "hififace"), ("hyperswap_1a_256", "hyperswap"),
        ("hyperswap_1b_256", "hyperswap_1b"), ("hyperswap_1c_256", "hyperswap_1c"),
    ])
    def test_new_names_route_to_spec_keys(self, name, key):
        assert sc.resolve_swap_model_key(name, KNOWN) == key

    @pytest.mark.parametrize("junk", [None, "", "not_a_model", 7])
    def test_unknown_falls_back_like_before(self, junk):
        assert sc.canonical_swap_model(junk) == junk      # untouched
        assert sc.resolve_swap_model_key(junk, KNOWN) == "inswapper"

    def test_against_the_real_table(self):
        pytest.importorskip("onnx")
        from roop.processors.FaceSwapInsightFace import SWAP_MODELS
        for key in SWAP_MODELS:
            assert sc.resolve_swap_model_key(key, SWAP_MODELS) == key
        for name in sc.SWAP_MODEL_ALIASES:
            assert sc.resolve_swap_model_key(name, SWAP_MODELS) in SWAP_MODELS

    def test_initialize_routes_through_the_alias_table(self):
        # The processor must resolve its flag with the alias table, not its own
        # `in SWAP_MODELS` check (which would send hififace_256 to inswapper).
        src = (APP_DIR / "roop" / "processors" / "FaceSwapInsightFace.py").read_text(encoding="utf-8")
        body = src[src.index("    def Initialize(self, plugin_options: dict):"):]
        body = body[:body.index("spec = SWAP_MODELS[swap_model]")]
        assert "resolve_swap_model_key(" in body
        assert "if swap_model not in SWAP_MODELS" not in body

    def test_get_processing_plugins(self):
        pytest.importorskip("torch")
        import roop.globals
        from roop.core import get_processing_plugins
        old = roop.globals.selected_enhancer
        roop.globals.selected_enhancer = "None"
        try:
            for flag, want in (("hififace_256", "hififace"), ("hyperswap_1b_256", "hyperswap_1b"),
                               ("realswap", "realswap"), ("inswapper", "inswapper")):
                plugins = get_processing_plugins(None, swap_model=flag)
                assert plugins["faceswap"]["swap_model"] == want
        finally:
            roop.globals.selected_enhancer = old


    def test_aliases_ignore_case_and_padding(self):
        assert sc.canonical_swap_model(" HiFiFace_256 ") == "hififace"
        assert sc.canonical_swap_model("HyperSwap") == "hyperswap"
