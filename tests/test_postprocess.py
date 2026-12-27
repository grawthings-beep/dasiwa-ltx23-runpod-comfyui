import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import models
import startup
import workflows

spec = importlib.util.spec_from_file_location("postprocess_test", ROOT / "custom_nodes/DaSiWa-WAN/postprocess.py")
post = importlib.util.module_from_spec(spec)
spec.loader.exec_module(post)


class PostprocessTests(unittest.TestCase):
    def test_signed_rhythm_guard(self):
        import numpy as np
        spec = importlib.util.spec_from_file_location("rhythm", ROOT / "custom_nodes/DaSiWa-WAN/loop_rhythm.py")
        rhythm = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(rhythm)
        t = np.arange(56)
        def detect(v):
            return rhythm.detect(v, np.ones(len(v)-1))

        # Opposite velocities in two regions; speed alone suggests half the period.
        for p in (4, 7, 8, 12):
            x = np.cos(2*np.pi*t/p)
            motion = np.column_stack((x, -x))
            profile = detect(motion)
            self.assertEqual(profile.period, p)
            self.assertTrue(profile.accepts(motion[:32]))
            self.assertFalse(profile.accepts(.3 * motion[:32]))
        # Same average speed but small excursion; excessive speed on only one side.
        jitter = np.tile([[.65, -.65], [-.65, .65]], (16, 1))
        self.assertFalse(profile.accepts(jitter))
        self.assertFalse(profile.accepts(np.concatenate((motion[:16], 3*motion[16:32]))))
        for clip in (np.zeros((56, 2)), np.ones((56, 2)), motion[:10],
                     np.random.default_rng(1).normal(size=(56, 2))):
            self.assertIsNone(detect(clip))

    def test_postprocessing_only_reclaims_missing_headroom(self):
        mm = mock.Mock()
        mm.extra_reserved_memory.return_value = 200
        mm.get_free_memory.side_effect = [400, 300, 299]
        post.reserve_workspace(mm, "cuda:0", 100)
        post.reserve_workspace(mm, "cuda:0", 100)
        mm.free_memory.assert_not_called()
        post.reserve_workspace(mm, "cuda:0", 100)
        mm.free_memory.assert_called_once_with(300, "cuda:0")
        mm.unload_all_models.assert_not_called()

    def test_loop_duration_with_and_without_rife(self):
        self.assertEqual(post.output_spec(81, 16, True, True), (160, 32))
        self.assertEqual(post.output_spec(81, 16, False, True), (80, 16))
        for n in (2, 17, 81, 161):
            for enabled in (False, True):
                frames, fps = post.output_spec(n, 16, enabled, True)
                self.assertEqual(frames / fps, (n - 1) / 16)

    def test_nonloop_retains_last_frame(self):
        self.assertEqual(post.output_spec(81, 16, True, False), (161, 32))
        self.assertEqual(post.output_spec(81, 16, False, False), (81, 16))

    def test_invalid_timing(self):
        for n, fps in ((0, 16), (1, 16), (81, 0), (81, 61), (81, float("nan")), (81, float("inf"))):
            with self.assertRaises(ValueError):
                post.output_spec(n, fps, True, True)

    def test_exact_post_model_identities(self):
        assets = models.load_manifest(ROOT / "config/models.json")
        small = [a for a in assets if a["id"] in ("rife", "upscale")]
        self.assertEqual(sum(a["size"] for a in small), 25806330)
        for a in small:
            self.assertEqual(post.ASSETS[Path(a["path"]).name], (a["size"], a["sha256"]))

    def test_native_resolution_before_upscale_and_mosaic(self):
        for build in (lambda: workflows.build(False), lambda: workflows.build(True), workflows.build_mosaic):
            _, api = build()
            if api["17"]["inputs"]["loop"]:
                self.assertEqual(api["17"]["class_type"], "DaSiWaRIFEPlan")
                self.assertEqual(api["17"]["inputs"]["images"], ["22", 0])
                self.assertEqual(api["22"]["inputs"]["images"], ["13", 0])
            else:
                self.assertEqual(api["17"]["class_type"], "DaSiWaRIFE2x")
                self.assertEqual(api["17"]["inputs"]["images"], ["13", 0])
            if "18" in api:
                self.assertEqual(api["18"]["class_type"], "DaSiWaLoopUpscale2x" if "16" in api else "DaSiWaUpscale2x")
                self.assertEqual(api["18"]["inputs"]["images"], ["17", 0])
            else:
                self.assertEqual(api["14"]["class_type"], "DaSiWaLoopStreamMP4")
                self.assertTrue(api["14"]["inputs"]["upscale_2x"])
                self.assertEqual(api["14"]["inputs"]["images"], ["17", 0])
            self.assertEqual(api["14"]["inputs"]["fps"], ["17", 1])
            self.assertFalse(api["14"]["inputs"]["trim_last_frame"])
            if "16" in api:
                self.assertEqual(api["16"]["inputs"]["images"], ["18", 0])
                self.assertFalse(api["16"]["inputs"]["trim_last_frame"])

    def test_model_paths_registered(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            startup.prepare(root, root / "config")
            mapping = json.loads((root / "config/extra-model-paths.yaml").read_text())["wan_workspace"]
            for name in ("rife", "upscale_models"):
                self.assertEqual(mapping[name], "models/" + name)
                self.assertTrue((root / mapping[name]).is_dir())

    def test_runtime_model_tamper_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "rife49.pth"
            path.write_bytes(b"original")
            paths = types.ModuleType("folder_paths")
            paths.get_full_path_or_raise = lambda *_: str(path)
            asset = (8, hashlib.sha256(b"original").hexdigest())
            with mock.patch.dict(sys.modules, {"folder_paths": paths}), mock.patch.dict(post.ASSETS, {post.RIFE_NAME: asset}):
                self.assertEqual(post.verified_path("rife", post.RIFE_NAME), path)
                path.write_bytes(b"modified")
                with self.assertRaisesRegex(RuntimeError, "SHA256"):
                    post.verified_path("rife", post.RIFE_NAME)

    def test_torch_archive_without_unpickling(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.part"
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("archive/data.pkl", b"not executed by downloader")
                archive.writestr("archive/data/0", b"weights")
            asset = {"size": path.stat().st_size, "sha256": models.digest(path), "format": "torch-state-dict"}
            self.assertTrue(models.valid(path, asset, record=False))
            path.write_bytes(b"<html>login</html>")
            asset.update(size=path.stat().st_size, sha256=models.digest(path))
            self.assertIn("archive", models.validation_error(path, asset, record=False))

    def test_no_runtime_fetch_or_compile(self):
        source = (ROOT / "custom_nodes/DaSiWa-WAN/postprocess.py").read_text()
        for forbidden in ("weights_only=False", "torch.compile(", "urlopen(", "hf_hub_download("):
            self.assertNotIn(forbidden, source)


if __name__ == "__main__":
    unittest.main()
