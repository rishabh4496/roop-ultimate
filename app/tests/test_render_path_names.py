"""Every global name the render path loads must exist.

`batch_process` read `defer_provenance` and `swap_model`, which only its caller had, so every render
failed at its last step. No unit test reached that line.
"""
import builtins
import dis
import os
import sys
import types
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import roop.core                                                   # noqa: E402
import roop.globals                                                # noqa: E402
import roop.oral_cavity                                           # noqa: E402
import roop.procmgr_masking                                       # noqa: E402
import roop.ProcessMgr                                            # noqa: E402


def _missing(module):
    with open(module.__file__, encoding='utf-8') as handle:
        code = compile(handle.read(), module.__file__, 'exec')
    todo, stored, loaded = [code], set(vars(module)) | set(dir(builtins)), {}
    while todo:
        block = todo.pop()
        todo += [c for c in block.co_consts if isinstance(c, types.CodeType)]
        for op in dis.get_instructions(block):
            if op.opname == 'STORE_GLOBAL':
                stored.add(op.argval)
            elif op.opname == 'LOAD_GLOBAL':
                loaded.setdefault(op.argval, block.co_name)
    return {name: where for name, where in loaded.items() if name not in stored}


class RenderPathNames(unittest.TestCase):
    def test_no_undefined_globals(self):
        for module in (roop.core, roop.ProcessMgr, roop.procmgr_masking, roop.oral_cavity):
            with self.subTest(module.__name__):
                self.assertEqual(_missing(module), {})


class TheSignedModelNameIsTheOneInUse(unittest.TestCase):
    """The name goes into the provenance of the output, whichever batch entry point started the render."""

    def test_a_render_started_with_options_records_its_own_model(self):
        manager = types.SimpleNamespace(initialize=lambda *args: None)
        seen = []
        with (patch.object(roop.core, 'process_mgr', manager), patch.object(roop.core, 'release_resources'),
              patch.object(roop.core, 'limit_resources'),
              patch.object(roop.globals, '_batch_swap_model', 'inswapper', create=True),
              patch.object(roop.core, 'batch_process', lambda *args: seen.append(roop.globals._batch_swap_model))):
            roop.core.batch_process_with_options([], types.SimpleNamespace(swap_model='hyperswap_1a_256'), lambda *args: None)
        self.assertEqual(seen, ['hyperswap_1a_256'])


if __name__ == '__main__':
    unittest.main()
