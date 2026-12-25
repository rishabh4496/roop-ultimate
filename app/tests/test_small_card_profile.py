"""The settings profile of a graphics card under 7 GB (RTX 3060 Laptop class), and that no other card gets it."""
import os
import sys

import pytest
import yaml

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if APP not in sys.path:
    sys.path.insert(0, APP)

import settings as settings_mod  # noqa: E402

# What the shipped default_config.yaml (a 12 GB desktop's) says.
DESKTOP = {'provider': 'tensorrt', 'perf_batch_swap': 'on', 'perf_nvdec': 'on', 'perf_trt_pool': '2',
           'auto_thread_selection': False, 'perf_encoder_preset': 'p5', 'perf_detmask_pool': '2', 'perf_detector_pool': '2', 'perf_expr_pool': 'auto',
           'selected_enhancer': 'Restore Ultra', 'swap_model': 'hyperswap'}
SMALL = {'gpu': 'NVIDIA GeForce RTX 3060 Laptop GPU', 'vram_gb': 6.0, 'ram_gb': 16}
OTHERS = [{'gpu': '', 'vram_gb': 0.0, 'ram_gb': 16},
          {'gpu': 'NVIDIA GeForce RTX 4060 Laptop GPU', 'vram_gb': 8.0, 'ram_gb': 16},
          {'gpu': 'NVIDIA GeForce RTX 3060', 'vram_gb': 12.0, 'ram_gb': 16},
          {'gpu': 'NVIDIA GeForce RTX 4070', 'vram_gb': 12.0, 'ram_gb': 32},
          {'gpu': 'NVIDIA GeForce RTX 4090 Laptop GPU', 'vram_gb': 16.0, 'ram_gb': 64}]


def _load(tmp_path, monkeypatch, hw):
    monkeypatch.setattr(settings_mod, 'detect_hardware', lambda: dict(hw))
    return settings_mod.Settings(str(tmp_path / 'config.yaml'))


def _saved(tmp_path):
    return yaml.safe_load((tmp_path / 'config.yaml').read_text(encoding='utf-8'))


def test_small_card_gets_its_own_values_and_keeps_the_look():
    cfg = settings_mod.apply_hardware_profile(DESKTOP, SMALL)
    assert (cfg['provider'], cfg['perf_batch_swap'], cfg['perf_nvdec']) == ('cuda', 'off', 'auto')
    assert {cfg[k] for k in cfg if k.endswith('_pool')} == {'auto'}
    assert (cfg['selected_enhancer'], cfg['swap_model']) == ('Restore Ultra', 'hyperswap')
    env = {}
    settings_mod.apply_env(cfg, env)
    assert env['ROOP_BATCH_SWAP'] == '0'
    assert (cfg['auto_thread_selection'], cfg['perf_encoder_preset']) == (True, 'auto')
    assert not {'ROOP_NVDEC', 'ROOP_TRT_POOL', 'ROOP_DETMASK_POOL', 'ROOP_DETECTOR_POOL'} & set(env)


@pytest.mark.parametrize('hw', OTHERS, ids=lambda hw: f"{hw['vram_gb']:g}GB")
def test_every_other_card_is_untouched(hw):
    assert settings_mod.apply_hardware_profile(DESKTOP, hw) == DESKTOP


def test_a_chosen_cpu_provider_is_kept():
    assert settings_mod.apply_hardware_profile({'provider': 'cpu'}, SMALL)['provider'] == 'cpu'


def test_applied_once_then_the_users_choice_sticks(tmp_path, monkeypatch):
    (tmp_path / 'config.yaml').write_text(yaml.safe_dump(DESKTOP), encoding='utf-8')
    s = _load(tmp_path, monkeypatch, SMALL)
    assert s.perf_batch_swap == 'off'
    assert _saved(tmp_path)['perf_batch_swap'] == 'off'     # written back, so the next start agrees
    s.perf_batch_swap = 'on'
    s.save()
    assert _load(tmp_path, monkeypatch, SMALL).perf_batch_swap == 'on'
    assert settings_mod.apply_hardware_profile(_saved(tmp_path), SMALL)['perf_batch_swap'] == 'on'


def test_first_start_of_a_new_install_uses_it(tmp_path, monkeypatch):
    (tmp_path / 'default_config.yaml').write_text(yaml.safe_dump(DESKTOP), encoding='utf-8')
    s = _load(tmp_path, monkeypatch, SMALL)
    assert (s.provider, s.perf_batch_swap, s.perf_nvdec) == ('cuda', 'off', 'auto')


def test_it_does_not_travel_to_a_bigger_card(tmp_path, monkeypatch):
    (tmp_path / 'config.yaml').write_text(yaml.safe_dump(DESKTOP), encoding='utf-8')
    _load(tmp_path, monkeypatch, SMALL)
    s = _load(tmp_path, monkeypatch, OTHERS[3])
    assert s.perf_batch_swap == 'auto'
    s.save()
    assert not _saved(tmp_path)['_hardware_profile']


def test_start_up_exports_the_profile_before_the_engine_is_imported():
    source = open(os.path.join(APP, 'run.py'), encoding='utf-8').read()
    assert source.index('apply_hardware_profile(cfg') < source.index('RuntimeOptimizer(settings=cfg)')

def test_the_enhancer_note_cannot_fail_a_finished_render(monkeypatch):
    api = pytest.importorskip('api')
    from roop import runtime_optimizer
    monkeypatch.setattr(runtime_optimizer, 'shared_hardware_profile', lambda *_: (_ for _ in ()).throw(RuntimeError('driver gone')))
    assert api._enhancer_dropped('Restore Ultra') == ''


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
