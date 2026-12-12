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
            self.assertEqual(self.mm.unload_all_models.call_count, int(failures > 0))
            self.assertEqual(fps, 32)
            self.assertTrue(torch.equal(frames[:, 0, 0, 0], torch.arange(6) / 8))
