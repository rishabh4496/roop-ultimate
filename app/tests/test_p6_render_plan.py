"""P6A render plan: resolver, canonical hash, migration refusal, command idempotency."""
import os
import sys
import unittest
from dataclasses import FrozenInstanceError

APP = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, APP)

from roop import render_plan as rp  # noqa: E402

SHA = "a" * 64


def _project(**over):
    doc = {"revision": 3, "settings": {"fps": 24}, "sources": [{"sha256": SHA}], "target": {"sha256": SHA},
           "target_mapping": {"t1": "f1"}, "timeline": {"start": 0, "end": 10}, "provider": "cpu",
           "output": {"codec": "libx264"}, "artifacts": {}}
    doc.update(over)
    return doc


class RenderPlanTests(unittest.TestCase):
    def test_same_project_same_hash_and_frozen(self):
        a = rp.resolve_render_plan(_project())
        b = rp.resolve_render_plan(_project())
        self.assertEqual(a.plan_hash, b.plan_hash)
        with self.assertRaises(FrozenInstanceError):
            a.provider = "x"

    def test_output_affecting_change_changes_hash(self):
        base = rp.resolve_render_plan(_project()).plan_hash
        self.assertNotEqual(base, rp.resolve_render_plan(_project(settings={"fps": 25})).plan_hash)
        self.assertNotEqual(base, rp.resolve_render_plan(_project(output={"codec": "libx265"})).plan_hash)

    def test_a_new_revision_of_the_same_picture_keeps_the_hash(self):
        self.assertEqual(rp.resolve_render_plan(_project()).plan_hash,
                         rp.resolve_render_plan(_project(revision=4)).plan_hash)

    def test_volatile_keys_excluded_at_depth(self):
        base = rp.resolve_render_plan(_project()).plan_hash
        cosmetic = rp.resolve_render_plan(_project(settings={"fps": 24, "ui_state": {"zoom": 2}})).plan_hash
        self.assertEqual(base, cosmetic)

    def test_refuses_missing_bad_digest_and_nonfinite(self):
        doc = _project()
        del doc["provider"]
        with self.assertRaises(ValueError):
            rp.resolve_render_plan(doc)
        with self.assertRaises(ValueError):
            rp.resolve_render_plan(_project(sources=[{"sha256": "XYZ"}]))
        with self.assertRaises(ValueError):
            rp.resolve_render_plan(_project(settings={"fps": float("nan")}))
        with self.assertRaises(ValueError):
            rp.resolve_render_plan(_project(revision=True))

    def test_snapshot_hash_needs_version(self):
        with self.assertRaises(ValueError):
            rp.snapshot_hash({"a": 1})
        self.assertEqual(len(rp.snapshot_hash({"version": 1, "a": 1})), 64)


class MigrationTests(unittest.TestCase):
    def test_current_version_kept_and_unknown_keys_preserved(self):
        doc = {"project_version": 1, "future_optional": {"x": 1}}
        out = rp.migrate_project(doc)
        self.assertEqual(out["future_optional"], {"x": 1})

    def test_newer_version_refused(self):
        with self.assertRaises(ValueError):
            rp.migrate_project({"project_version": rp.PROJECT_VERSION + 1})

    def test_missing_migration_refused(self):
        with self.assertRaises(ValueError):
            rp.migrate_project({"project_version": 1}, current=2)

    def test_registered_migration_applied(self):
        rp.MIGRATIONS[1] = lambda d: {**d, "upgraded": True}
        try:
            out = rp.migrate_project({"project_version": 1}, current=2)
            self.assertEqual((out["project_version"], out["upgraded"]), (2, True))
        finally:
            del rp.MIGRATIONS[1]


class IdempotencyTests(unittest.TestCase):
    def test_key_is_scoped(self):
        self.assertEqual(rp.command_key("u", "p", "j", "k"), "u|p|j|k")
        self.assertNotEqual(rp.command_key("u", "p", "j", "k"), rp.command_key("v", "p", "j", "k"))

    def test_decide(self):
        self.assertEqual(rp.decide_command(3, 3, "op1", frozenset()), "accept")
        self.assertEqual(rp.decide_command(3, 3, "op1", frozenset({"op1"})), "duplicate")
        self.assertEqual(rp.decide_command(3, 2, "op2", frozenset()), "stale")




class LoadProjectMigrationTests(unittest.TestCase):
    """load_project runs every file through render_plan.migrate_project (v0 is stamp-only to v1)."""

    def _write(self, tmp, doc):
        import json
        path = os.path.join(tmp, "p.roop")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(doc, fh)
        return path

    def test_v0_file_is_stamped_and_current_file_loads(self):
        import tempfile
        from roop import project_io
        with tempfile.TemporaryDirectory() as tmp:
            for doc in ({"format": project_io.PROJECT_FORMAT, "settings": {}},
                        {"format": project_io.PROJECT_FORMAT, "settings": {}, "project_version": 1}):
                got = project_io.load_project(self._write(tmp, doc), recover=False)
                self.assertEqual(got["project_version"], 1)

    def test_newer_file_is_still_refused(self):
        import tempfile
        from roop import project_io
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write(tmp, {"format": project_io.PROJECT_FORMAT, "project_version": 2})
            with self.assertRaises(ValueError):
                project_io.load_project(path, recover=False)


if __name__ == "__main__":
    unittest.main()
