import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from utils import helpers


class ConfigurationTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.config = self.root / "configs" / "test.yaml"
        self.config.parent.mkdir()

    def test_auto_device_respects_explicit_choices(self):
        self.config.write_text(
            "asr: {device: auto}\ntranslator: {device: cpu}\n"
            "tts: {device: auto, refer_wav_path: audio/example.wav}\n",
            encoding="utf-8",
        )
        with patch.object(helpers, "detect_device", return_value="mps"):
            cfg = helpers.load_config(str(self.config))
        self.assertEqual(cfg["asr"]["device"], "mps")
        self.assertEqual(cfg["translator"]["device"], "cpu")
        self.assertEqual(cfg["tts"]["device"], "mps")
        self.assertEqual(Path(cfg["tts"]["refer_wav_path"]), self.root / "audio" / "example.wav")

    def test_detection_can_be_disabled(self):
        self.config.write_text("auto_detect_device: false\nasr: {device: auto}\n", encoding="utf-8")
        with patch.object(helpers, "detect_device") as detect:
            self.assertEqual(helpers.load_config(str(self.config))["asr"]["device"], "auto")
            detect.assert_not_called()

    def test_cpu_without_torch(self):
        with patch.dict(sys.modules, {"torch": None}):
            self.assertEqual(helpers.detect_device(), "cpu")

    def test_missing_configuration(self):
        with self.assertRaises(FileNotFoundError):
            helpers.load_config(str(self.config))
