"""CPU tensors with simulated device pressure. Run inside the image, no WAN download."""
import importlib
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
class PostRuntimeTests(unittest.TestCase):
    def setUp(self):
        # Load the native extension once outside patch.dict(sys.modules).
        # Restoring the dict after each test otherwise reboots cv2's loader
        # without restoring its native submodules on OpenCV 4.12.
        import cv2  # noqa: F401

        package = types.ModuleType("test_post_nodes")
        root = Path(__file__).resolve().parents[1]
        if not (root / "custom_nodes").is_dir():
            root = Path("/opt/ComfyUI")
        package.__path__ = [str(root / "custom_nodes/DaSiWa-WAN")]
        self.mm = mock.Mock()
        self.mm.get_torch_device.return_value = torch.device("cuda:0")
        self.mm.get_free_memory.return_value = 8 * 1024**3
        self.mm.extra_reserved_memory.return_value = 2 * 1024**3
        self.mm.intermediate_dtype.return_value = torch.float32
        def check_oom(exc):
            if not isinstance(exc, torch.OutOfMemoryError):
                raise exc
        self.mm.raise_non_oom.side_effect = check_oom
        self.native = mock.Mock()
        self.enterContext(mock.patch.dict(sys.modules, {
            package.__name__: package, "comfy": types.SimpleNamespace(model_management=self.mm),
            "comfy.utils": types.SimpleNamespace(ProgressBar=mock.Mock()),
            "comfy_extras.nodes_upscale_model": self.native,
        }))
        self.post = importlib.import_module(package.__name__ + ".postprocess")
        self.enterContext(mock.patch.object(self.post, "verified_path"))
        self.data = torch.arange(4, dtype=torch.float32).reshape(4, 1, 1, 1).expand(-1, 3, 5, 3) / 4

    def test_span_retry_only_remaining_frames(self):
        self.mm.get_free_memory.return_value = 5 * 1024**3  # single-frame budget
        model = mock.Mock(scale=2)
        self.native.UpscaleModelLoader.execute.return_value.result = [model]
        model.patcher.load_device = self.mm.get_torch_device()
        expected = self.data.repeat_interleave(2, dim=1).repeat_interleave(2, dim=2)
        self.native.ImageUpscaleWithModel.execute.side_effect = [
            types.SimpleNamespace(result=[frame[None]]) for frame in expected[2:]]
        with mock.patch.object(self.post._SpanTiles, "__init__", return_value=None), \
             mock.patch.object(self.post._SpanTiles, "frame", side_effect=[
                 expected[:1], expected[1:2], torch.OutOfMemoryError()]):
            self.assertTrue(torch.equal(self.post.upscale(self.data), expected))
        self.mm.load_models_gpu.assert_called_once()
        self.mm.unload_model_and_clones.assert_called_once_with(model.patcher)
        self.assertEqual(self.native.ImageUpscaleWithModel.execute.call_count, 2)
        self.mm.unload_all_models.assert_not_called()

    def test_stream_order_rgb_and_failure(self):
        import av
        video = importlib.import_module("test_post_nodes.stream_video")
        original = self.data.clone()
        model = mock.Mock(scale=2)
        model.patcher.load_device = torch.device("cpu")
        model.side_effect = lambda data: data.repeat_interleave(2, 2).repeat_interleave(2, 3)
        self.native.UpscaleModelLoader.execute.return_value.result = [model]
        for active in (True, False):
            frames = self.post.upscale(self.data, enabled=active)
            stream, container = mock.Mock(), mock.Mock()
            stream.encode.side_effect = lambda frame: [frame]
            video.encode(container, stream, self.data, active)
            self.assertEqual(container.mux.call_count, len(frames))
            for call, tensor in zip(container.mux.call_args_list, frames):
                frame = call.args[0]
                self.assertIsInstance(frame, av.VideoFrame)
                self.assertTrue(torch.equal(torch.from_numpy(frame.to_ndarray(format="rgb24")),
                                            (tensor * 255).round().byte()))
        self.assertTrue(torch.equal(self.data, original))
        stream.encode.side_effect = RuntimeError("encoder error")
        with self.assertRaisesRegex(RuntimeError, "encoder error"):
            video.encode(container, stream, self.data, True)

    def test_loop_bridge_selection_and_rejection(self):
        import math
        seam = importlib.import_module("test_post_nodes.loop_seam")
        # A textured square moves through its initial position at constant direction.
        def frame(t):
            x = 20 + round(13 * math.sin(t * math.pi / 40))
            f = torch.zeros((48, 64, 3))
            f[13:35, x:x+16] = .7
            f[16:32:3, x+2:x+14] = .25
            return f
        good = torch.stack([frame(i) for i in range(81)])
        base = good.clone()
        for i in range(1, 8):
            base[i] = frame(-i)  # same pose, reversed velocity
        original = base.clone()
        window = torch.cat((good[64:80], good[:17]))
        loop, report = seam.close_loop(base, window)
        self.assertIn("selected=bridge", report)
        self.assertTrue(torch.equal(loop[17:64], original[17:64]))
        self.assertTrue(torch.equal(loop[0], loop[-1]))
        self.assertTrue(torch.equal(loop[1:8], good[1:8]))
        self.assertTrue(torch.equal(base, original))
        self.assertEqual(len(loop), 81)
        ref, _ = seam.close_loop(base)
        rejected, report = seam.close_loop(base, torch.ones_like(window))
        self.assertIn("rejected=appearance", report)
        self.assertTrue(torch.equal(rejected, ref))
        frozen = window.clone()
        frozen[9:25] = good[0]
        _, report = seam.close_loop(base, frozen)
        self.assertIn("rejected=freeze", report)
        with self.assertRaisesRegex(ValueError, "shape"):
            seam.close_loop(base, window[:-1])
        with self.assertRaisesRegex(ValueError, "too short"):
            seam.close_loop(base[:33], window)

    def test_bridge_recognizes_corrected_fast_motion(self):
        import math
        seam = importlib.import_module("test_post_nodes.loop_seam")

        def frame(t):
            x = 42 + round(30 * math.sin(t * math.pi / 40))
            f = torch.zeros((96, 128, 3))
            f[24:72, x:x+35] = .75
            f[32:64:5, x+3:x+30] = .2
            return f

        base = torch.stack([frame(-i if 0 < i < 8 else i) for i in range(81)])
        bridge = torch.stack([frame(i) for i in range(-16, 17)])
        loop, report = seam.close_loop(base, bridge)
        self.assertIn("selected=bridge", report)
        self.assertTrue(torch.equal(loop[7], bridge[23]))
        bridge[23].fill_(1.)
        _, report = seam.close_loop(base, bridge)
        self.assertIn("rejected=appearance", report)

    def test_periodic_bridge_rejection_and_cycle_recovery(self):
        import math
        seam = importlib.import_module("test_post_nodes.loop_seam")

        def frame(i, scale=1):
            y = 18 + round(6 * scale * math.sin(i * math.pi / 4))
            f = torch.zeros((64, 64, 3))
            f[y:y+28, 12:52] = .7
            f[y+3:y+25:4, 16:46] = .25
            return f

        good = torch.stack([frame(i) for i in range(81)])
        slow = torch.stack([frame(i, .23 if min(i, 80-i) < 8 else 1) for i in range(81)])
        def window(f):
            return torch.cat((f[64:80], f[:17]))

        unchanged, report = seam.close_loop(good, window(slow))
        self.assertIn("period=8 ", report)
        self.assertIn("rejected=rhythm", report)
        self.assertTrue(torch.equal(unchanged, good))
        fixed, report = seam.close_loop(slow, window(good))
        self.assertIn("selected=bridge", report)
        self.assertTrue(torch.equal(fixed, good))
        fixed, report = seam.close_loop(slow, window(slow))
        self.assertIn("selected=cycle", report)
        self.assertTrue(torch.equal(fixed, good))
        # Unrelated imagery at the two joins must not be overwritten.
        changed = slow.clone()
        changed[0:12] = changed[-12:] = 1.
        fixed, report = seam.close_loop(changed)
        self.assertIn("repair=unmatched", report)
        self.assertTrue(torch.equal(fixed, changed))

    def test_circular_rife_uses_actual_first_frame(self):
        seam = importlib.import_module("test_post_nodes.loop_seam")
        data = torch.zeros((81, 32, 32, 3))
        data[79], data[80] = .1, .9
        closed, _ = seam.close_loop(data)
        self.assertEqual(closed[-1, 0, 0, 0].item(), 0)
        self.mm.get_torch_device.return_value = torch.device("cpu")
        arch = importlib.import_module("test_post_nodes.rife_arch")
        net = mock.Mock(side_effect=lambda a, b, **kw: (a+b)/2)
        with mock.patch.object(arch, "IFNet", return_value=net), mock.patch.object(torch, "load"):
            for enabled in (True, False):
                frames, fps = self.post.interpolate(closed, enabled, 16, True)
                self.assertEqual((len(frames), fps), (160, 32) if enabled else (80, 16))
                self.assertAlmostEqual(frames[-1, 0, 0, 0].item(), .05 if enabled else .1, places=4)
        self.assertEqual(net.call_count, 80)

    def test_rife_reuses_frames_and_retries_failed_pair(self):
        arch = importlib.import_module("test_post_nodes.rife_arch")
        matrix_to = torch.Tensor.to
        for failures, expected_calls, uploads in ((0, [0, 1, 2], 4), (1, [0, 1, 1, 2], 6),
                                                  (2, [0, 1, 1, 1, 2], 5)):
            calls, transfers = [], []
            self.mm.reset_mock()
            def cpu_to(tensor, *args, **kwargs):
                if getattr(kwargs.get("device"), "type", "") == "cuda":
                    transfers.append(tensor.shape)
                    return tensor
                return matrix_to(tensor, *args, **kwargs)
            def average(a, b, **kwargs):
                calls.append(int(a[0, 0, 0, 0] * 4))
                if calls[-1] == 1 and calls.count(1) <= failures:
                    raise torch.OutOfMemoryError()
                return (a + b) / 2
            with mock.patch.object(arch, "IFNet", return_value=mock.Mock(side_effect=average)), \
                 mock.patch.object(torch, "load"), mock.patch.object(torch.Tensor, "to", cpu_to):
                frames, fps = self.post.interpolate(self.data)
            self.assertEqual(calls, expected_calls)
            self.assertEqual(len(transfers), uploads)
            self.mm.unload_all_models.assert_not_called()
            self.assertEqual(self.mm.free_memory.call_count, int(failures > 0))
            self.assertEqual(fps, 32)
            self.assertTrue(torch.equal(frames[:, 0, 0, 0], torch.arange(6) / 8))

    def test_span_tiled_batch_matches_single_frames(self):
        tiles = self.post._SpanTiles(48, 544, torch.device("cpu"))
        nearest = torch.nn.Upsample(scale_factor=2, mode="nearest")
        images = torch.rand(4, 48, 544, 3)
        expected = torch.cat([tiles.frame(nearest, frame[None]) for frame in images])
        self.assertTrue(torch.equal(tiles.frame(nearest, images), expected))
        self.assertTrue(torch.equal(tiles.frame(nearest, images[:2]), expected[:2]))

    def test_pipeline_batch_retry_order(self):
        arch = importlib.import_module("test_post_nodes.rife_arch")
        model = mock.Mock(scale=2)
        model.patcher.load_device = self.mm.get_torch_device()
        self.mm.get_free_memory.return_value = 16 * 1024**3
        self.native.UpscaleModelLoader.execute.return_value.result = [model]
        net = mock.Mock(side_effect=lambda a, b, **kw: (a+b)/2)
        sizes, saved = [], []
        def run(plan, model, frames, h, w):
            sizes.append(len(frames))
            if len(frames) > 1:
                raise torch.OutOfMemoryError()
            return torch.stack(frames).repeat_interleave(2, 1).repeat_interleave(2, 2)
        real_to = torch.Tensor.to
        def fake_cuda(tensor, *args, **kw):
            return tensor if getattr(kw.get("device"), "type", "") == "cuda" else real_to(tensor, *args, **kw)
        with mock.patch.object(arch, "IFNet", return_value=net), mock.patch.object(torch, "load"), \
             mock.patch.object(torch.Tensor, "to", fake_cuda), mock.patch.object(self.post, "_span_batch", run):
            plan = self.post.RifePlan(self.data, True, 16, True)
            self.post.upscale(plan, emit=saved.append)
        self.assertEqual(sizes, [4, 2] + [1]*6)
        self.assertEqual(net.call_count, 3)
        self.assertTrue(torch.equal(torch.stack(saved)[:, 0, 0, 0], torch.arange(6) / 8))
        self.mm.unload_all_models.assert_not_called()
        self.mm.unload_model_and_clones.assert_called_once_with(model.patcher)
