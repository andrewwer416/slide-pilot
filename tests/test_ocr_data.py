"""Exercise the packaging image's English OCR lookup without host language data."""

import os
import sys
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import Mock, patch


@unittest.skipUnless(find_spec("cv2"), "requires the visual indexing dependencies")
class EnglishDataTests(unittest.TestCase):
    def setUp(self):
        from layout_review import captions

        self.captions = captions
        self.binding = Mock()
        for change in (
            patch.dict(sys.modules, tesserocr=self.binding),
            patch.dict(os.environ, TESSDATA_PREFIX=""),
        ):
            change.start()
            self.addCleanup(change.stop)

    def test_system_data_directories(self):
        for directory in (
            "/usr/share/tesseract/tessdata",
            "/usr/share/tesseract-ocr/5/tessdata",
            "/usr/share/tessdata",
        ):
            model = Path(directory) / "eng.traineddata"
            with self.subTest(directory=directory), patch.object(
                Path, "is_file", lambda path: path == model
            ):
                self.binding.reset_mock()
                self.captions.require_verifier()
                self.binding.PyTessBaseAPI.assert_called_once_with(
                    path=directory, lang="eng", psm=self.binding.PSM.SINGLE_LINE
                )

    def test_override_first_and_broken_model_falls_back(self):
        os.environ["TESSDATA_PREFIX"] = "/custom/ocr"
        open_api = self.binding.PyTessBaseAPI
        with patch.object(Path, "is_file", return_value=True):
            self.captions.require_verifier()
            self.assertEqual(open_api.call_args.kwargs["path"], "/custom/ocr")
            open_api.side_effect = [RuntimeError("bad data"), open_api.return_value]
            self.assertIs(self.captions.verifier(), open_api.return_value)
            self.assertNotEqual(open_api.call_args.kwargs["path"], "/custom/ocr")

    def test_missing_binding_data_and_unusable_model_are_distinct(self):
        with patch.dict(sys.modules, tesserocr=None):
            with self.assertRaisesRegex(RuntimeError, "Cannot import tesserocr"):
                self.captions.require_verifier()
            self.assertIsNone(self.captions.verifier())
        with patch.object(Path, "is_file", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "Cannot find eng.traineddata"):
                self.captions.require_verifier()
            self.binding.PyTessBaseAPI.assert_not_called()
        with patch.object(Path, "is_file", return_value=True):
            self.binding.PyTessBaseAPI.side_effect = RuntimeError("incompatible")
            with self.assertRaisesRegex(RuntimeError, "Cannot load eng.traineddata"):
                self.captions.require_verifier()
            self.assertIsNone(self.captions.verifier())
