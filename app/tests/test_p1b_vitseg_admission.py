"""P1B guard for the dormant ViTSeg condition-checkpoint loader."""

from unittest import mock

import pytest

from clip import vitseg
from roop import model_integrity


def test_vitseg_condition_requires_admitted_bytes_before_deserialization():
    with mock.patch.object(
        model_integrity,
        "require_admitted_model_file",
        side_effect=RuntimeError("model path is not uniquely admitted"),
    ) as admit, mock.patch.object(vitseg.torch, "load") as load:
        with pytest.raises(RuntimeError, match="not uniquely admitted"):
            vitseg._load_admitted_condition("synthetic-condition.pth")

    admit.assert_called_once_with("synthetic-condition.pth")
    load.assert_not_called()


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
