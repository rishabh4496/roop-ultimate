"""Non-destructive publication rules for the manual faceset converter."""

import importlib.util
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch


SCRIPT = Path(__file__).with_name("convert_faceset_library_v2.py")
SPEC = importlib.util.spec_from_file_location("faceset_v2_converter", SCRIPT)
converter = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(converter)


def _write_synthetic_archive(path, label):
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("metadata.json", f'{{"synthetic":"{label}"}}')


def _synthetic_archive_label(path):
    with zipfile.ZipFile(path, "r") as archive:
        return archive.read("metadata.json").decode("utf-8")


class ConverterSafetyTests(unittest.TestCase):
    def test_apply_cli_requires_explicit_output_directory(self):
        with patch.object(sys, "argv", [str(SCRIPT), "--apply"]):
            with self.assertRaises(SystemExit) as raised:
                converter.main()
        self.assertEqual(raised.exception.code, 2)

    def test_output_directory_must_not_overlap_source_library(self):
        with tempfile.TemporaryDirectory() as root:
            library = Path(root) / "facesets"
            nested = library / "converted"
            library.mkdir()

            for destination in (None, str(library), str(nested), root):
                with self.subTest(destination=destination):
                    with self.assertRaises(ValueError):
                        converter.validate_output_dir(destination, str(library))

    def test_destination_is_explicit_and_does_not_alias_source(self):
        with tempfile.TemporaryDirectory() as root:
            library = Path(root) / "facesets"
            output = Path(root) / "converted"
            library.mkdir()
            output.mkdir()
            source = library / "portrait.fsz"
            _write_synthetic_archive(source, "source")

            destination = converter.destination_path("portrait", str(output), str(source))
            self.assertEqual(Path(destination), output / "portrait.fsz")
            _write_synthetic_archive(Path(destination), "existing destination")
            with self.assertRaises(FileExistsError):
                converter.destination_path("portrait", str(output), str(source))
            with self.assertRaises(ValueError):
                converter.destination_path("..\\portrait", str(output), str(source))

    def test_publish_preserves_source_and_refuses_to_replace_existing_output(self):
        with tempfile.TemporaryDirectory() as root:
            source = Path(root) / "source.fsz"
            candidate = Path(root) / ".candidate.v2-pending"
            destination = Path(root) / "converted.fsz"
            _write_synthetic_archive(source, "original")
            _write_synthetic_archive(candidate, "verified conversion")

            converter.publish_new_file(str(candidate), str(destination))

            self.assertEqual(_synthetic_archive_label(source), '{"synthetic":"original"}')
            self.assertEqual(_synthetic_archive_label(destination), '{"synthetic":"verified conversion"}')
            self.assertFalse(candidate.exists())

            replacement = Path(root) / ".replacement.v2-pending"
            _write_synthetic_archive(replacement, "must not replace")
            with self.assertRaises(FileExistsError):
                converter.publish_new_file(str(replacement), str(destination))
            self.assertEqual(_synthetic_archive_label(destination), '{"synthetic":"verified conversion"}')
            self.assertEqual(_synthetic_archive_label(replacement), '{"synthetic":"must not replace"}')


if __name__ == "__main__":
    unittest.main()
