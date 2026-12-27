"""RIFE's adjacent-frame cache must never change the predicted midpoint."""
import importlib.util
from pathlib import Path
import unittest
from unittest import mock

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "requires PyTorch (runs in the Docker build)")
class RifeCacheTests(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[1]
        if not (root / "custom_nodes").is_dir():
            root = Path("/opt/ComfyUI")
        spec = importlib.util.spec_from_file_location(
            "test_rife_arch", root / "custom_nodes/DaSiWa-WAN/rife_arch.py")
        arch = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(arch)
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.manual_seed(11)
        self.net = arch.IFNet(arch_ver="4.7").eval()
        self.calls = []
        self.net.encode.register_forward_hook(
            lambda module, args, result: self.calls.append(result.shape))
        self.enterContext(torch.inference_mode())

    def midpoint(self, a, b, cache):
        return self.net(a, b, training=False, scale_list=[8, 4, 2, 1], feature_cache=cache)

    def test_padded_loop_matches_uncached_output(self):
        # Exercise non-contiguous inputs, clamp, padding and the wrap pair.
        frames = list((torch.rand(80, 43, 57, 3) * 1.2 - .1).movedim(-1, 1).split(1))
        pairs = list(zip(frames, frames[1:] + frames[:1]))
        expected = [self.midpoint(a, b, None) for a, b in pairs]
        self.assertEqual(len(self.calls), 160)
        self.calls.clear()
        cache = {}
        for (a, b), ref in zip(pairs, expected):
            self.assertTrue(torch.equal(self.midpoint(a, b, cache), ref))
            self.assertEqual(len(cache), 1)
        self.assertEqual(len(self.calls), 81)

    def test_nonadjacent_pair_and_oom_retry(self):
        a, b, c, d = torch.rand(4, 1, 3, 32, 32)
        cache = {}
        self.midpoint(a, b, cache)
        actual = self.midpoint(c, d, cache)
        self.assertEqual(len(self.calls), 4)
        self.assertTrue(torch.equal(actual, self.midpoint(c, d, None)))
        with mock.patch.object(self.net.block0, "forward", side_effect=torch.OutOfMemoryError):
            with self.assertRaises(torch.OutOfMemoryError):
                self.midpoint(d, a, cache)
        self.assertFalse(cache)
        self.assertTrue(torch.equal(self.midpoint(d, a, cache), self.midpoint(d, a, None)))
        self.net.train()
        self.midpoint(a, b, cache)
        self.assertFalse(cache)
