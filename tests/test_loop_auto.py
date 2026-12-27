"""Exercise AUTO through the node without a GPU or WAN weights."""
from contextlib import redirect_stdout
import importlib
import io
import math
from pathlib import Path
import sys
import types
import unittest
from unittest import mock

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "requires PyTorch (runs in the Docker build)")
class AutoLoopTests(unittest.TestCase):
    def setUp(self):
        import cv2  # noqa: F401 - keep the native extension outside patch.dict
        package = types.ModuleType("auto_test_nodes")
        root = Path(__file__).resolve().parents[1]
        if not (root / "custom_nodes").is_dir():
            root = Path("/opt/ComfyUI")
        package.__path__ = [str(root / "custom_nodes/DaSiWa-WAN")]
        api = types.SimpleNamespace(ComfyNode=object, NodeOutput=lambda images: images)
        self.enterContext(mock.patch.dict(sys.modules, {
            package.__name__: package, "comfy_api.latest": types.SimpleNamespace(io=api),
        }))
        self.bridge = importlib.import_module(package.__name__ + ".loop_bridge")
        self.regen = self.enterContext(mock.patch.object(self.bridge, "regenerate"))
        self.good = torch.stack([self.frame(i) for i in range(81)])
        self.regen.return_value = torch.cat((self.good[64:80], self.good[:17]))

    @staticmethod
    def frame(i, scale=1.):
        y = 18 + round(6 * scale * math.sin(i * math.pi / 4))
        f = torch.zeros((64, 64, 3))
        f[y:y+28, 12:52] = .7
        f[y+3:y+25:4, 16:46] = .25
        return f

    def render(self, clip, mode="AUTO"):
        log = io.StringIO()
        with redirect_stdout(log):
            result = self.bridge.DaSiWaLoopBridge.execute(
                clip, {}, "high", "low", "vae", [], [], mode, 42)
        self.assertEqual(result.shape, clip.shape)
        self.assertTrue(torch.equal(result[0], result[-1]))
        return result, log.getvalue()

    def test_skips_wan_for_good_motion_and_successful_cycle_repair(self):
        slow = torch.stack([self.frame(i, .23 if min(i, 80-i) < 8 else 1) for i in range(81)])
        for clip in (self.good, slow):
            snapshot = clip.clone()
            out, log = self.render(clip)
            self.assertIn("auto=skip", log)
            if clip is slow:
                self.assertIn("selected=cycle", log)
            self.assertTrue(torch.equal(clip, snapshot))
            self.assertTrue(torch.equal(out, self.render(clip, "SMOOTH")[0]))
        self.regen.assert_not_called()
        self.render(self.good, "PRO")
        self.regen.assert_called_once()

    def test_uncertain_and_weak_motion_run_exactly_one_pro_pass(self):
        weak = torch.stack([self.frame(i, .2 if min(i, 80-i) < 8 else 1) for i in range(81)])
        with mock.patch.object(self.bridge.loop_seam, "_recover", return_value=(None, "repair=unmatched")):
            for clip in (torch.zeros_like(weak), weak):
                self.regen.reset_mock()
                out, log = self.render(clip)
                self.assertIn("auto=pro", log)
                self.regen.assert_called_once()
                self.assertEqual(self.regen.call_args.args[-1], 42)
                self.assertTrue(torch.equal(out, self.render(clip, "PRO")[0]))

    def test_handoff_outlier_must_not_skip(self):
        clip = self.good.clone()
        clip[9] = 1.  # just outside the 8-frame wrap; simulate a bad cycle join
        seam = self.bridge.loop_seam
        profile, source = seam._reference(self.good[:-1])
        patch = {i: clip[i] for i in range(-9, 10)}
        self.assertIn(seam._auto_reason(profile, source, self.good[:-1], patch),
                      ("join", "appearance"))

    def test_invalid_shape_and_failed_wan_are_not_hidden(self):
        for bad in (self.good[:33], self.good[:80], self.good[:, :, :-1]):
            with self.assertRaisesRegex(ValueError, "AUTO/PRO"):
                self.render(bad)
        self.regen.assert_not_called()
        self.regen.side_effect = RuntimeError("sampler failed")
        with self.assertRaisesRegex(RuntimeError, "sampler failed"):
            self.render(torch.zeros_like(self.good))
