"""The root conftest drops a test's save of the real app/config.yaml, and only that one."""
import os

import pytest

import settings


def test_a_save_to_the_real_settings_file_is_dropped():
    path = os.path.join(os.path.dirname(os.path.abspath(settings.__file__)), "config.yaml")
    before = open(path, "rb").read() if os.path.isfile(path) else None
    cfg = settings.Settings.__new__(settings.Settings)      # loading a file from another PC needs OpenCV; CI has none
    cfg.config_file = path
    with pytest.warns(UserWarning, match="real app/config.yaml"):
        cfg.save()
    assert (open(path, "rb").read() if os.path.isfile(path) else None) == before


def test_a_save_elsewhere_still_works(tmp_path):
    settings.Settings(str(tmp_path / "config.yaml")).save()
    assert (tmp_path / "config.yaml").is_file()


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
