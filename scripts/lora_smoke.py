"""Actual Comfy model-only LoRA arithmetic on a tiny CPU model, no WAN weights."""
import importlib.util
import os
from pathlib import Path
import sys
import tempfile
import types
from unittest import mock


def verify_bridge(pack, pos, neg):
    """Use the image's actual WAN node, mask reshaping and decode wrapper, not WAN weights."""
    import nodes
    import torch
    from comfy.sampler_helpers import prepare_mask

    clip = (torch.arange(81).float() / 81).reshape(-1, 1, 1, 1).expand(-1, 64, 64, 3)
    groups = torch.arange(21).reshape(1, 1, 21, 1, 1).expand(1, 16, 21, 8, 8).float()
    expected = torch.tensor([0, 0, 0, 1, 1, 1, 1, 0, 0], dtype=torch.float32)

    def encode(images):
        assert torch.equal(images[:9], clip[64:73]) and torch.equal(images[-8:], clip[9:17])
        assert torch.all(images[9:25] == .5)
        return torch.full((1, 16, 9, 8, 8), -1.)

    def sample(model, seed, steps, cfg, sampler, scheduler, positive, negative, latent, **options):
        high = model == "high"
        assert (seed, steps, cfg, sampler, scheduler) == (42, 4, 1., "euler", "simple")
        assert options == dict(start_step=0 if high else 2, last_step=2 if high else 4,
                               disable_noise=not high, force_full_denoise=not high)
        for cond in (positive, negative):
            mask = cond[0][1]["concat_mask"]
            assert torch.equal(mask, expected[None, None, :, None, None].expand_as(mask))
        data = latent["samples"]
        m = prepare_mask(latent["noise_mask"], data.shape, torch.device("cpu"))
        assert torch.equal(m, expected[None, None, :, None, None].expand_as(data))
        assert data[0, 0, :, 0, 0].tolist() == [-1, 17, 18, *([0 if high else 100]*4), 3, 4]
        return ({"samples": torch.full_like(data, 100. if high else 200.)},)

    def decode(data):
        assert data[0, 0, :, 0, 0].tolist() == [-1, 17, 18, 200, 200, 200, 200, 3, 4]
        return torch.cat((clip[64:80], clip[:17]))[None]

    vae = types.SimpleNamespace(latent_channels=16, spacial_compression_encode=lambda: 8,
                                encode=encode, decode=decode)
    with mock.patch.object(nodes, "common_ksampler", side_effect=sample) as sampler:
        for mode in ("FAST", "SMOOTH", "PRO", "AUTO"):
            sampler.reset_mock()
            out = pack.DaSiWaLoopBridge.execute(clip, {"samples": groups}, "high", "low", vae,
                                                 pos, neg, mode, 42).result[0]
            assert out.shape == clip.shape
            # A brightness ramp has no repeatable period: AUTO must run PRO.
            assert sampler.call_count == (2 if mode in ("PRO", "AUTO") else 0)
            if mode == "FAST":
                assert out is clip
            else:
                assert torch.equal(out[-1], out[0])
    print("BRIDGE SMOKE OK: real FLF 9+16+8, handoff and masks; simulated HIGH/LOW, four modes", flush=True)


def main():
    app = Path(os.environ.get("COMFYUI_APP", "/opt/ComfyUI"))
    sys.path.insert(0, str(app))
    import comfy.options
    comfy.options.enable_args_parsing()
    sys.argv = [sys.argv[0], "--cpu"]
    import torch
    import safetensors.torch
    import folder_paths
    import comfy.model_patcher

    package = app / "custom_nodes/DaSiWa-WAN"
    spec = importlib.util.spec_from_file_location("lora_pack_smoke", package / "__init__.py", submodule_search_locations=[str(package)])
    pack = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = pack
    spec.loader.exec_module(pack)
    stack = pack.lora_stack

    # Prompt validation reads RETURN_TYPES, not the /object_info response.
    # Register legacy first, matching the extension's real load order.
    pack.DaSiWaRIFE2x.GET_SCHEMA()
    pack.DaSiWaRIFEPlan.GET_SCHEMA()
    assert tuple(pack.DaSiWaRIFE2x.RETURN_TYPES) == ("IMAGE", "FLOAT")
    assert tuple(pack.DaSiWaRIFEPlan.RETURN_TYPES) == ("DASIWAFRAMES", "FLOAT")
    print("RIFE SCHEMA OK: independent legacy and deferred output types", flush=True)

    from comfy_extras.nodes_wan import WanFirstLastFrameToVideo
    start = torch.zeros(1, 64, 64, 3)
    end = torch.ones_like(start)
    vae = types.SimpleNamespace(latent_channels=16, spacial_compression_encode=lambda: 8,
                                encode=lambda frames: frames.clone())
    pos = [[torch.ones(1), {"keep": 11}]]
    neg = [[torch.zeros(1), {"keep": 12}]]
    native = WanFirstLastFrameToVideo.execute(pos, neg, vae, 64, 64, 9, 1, start_image=start, end_image=end).result
    features, latent = pack.DaSiWaLoopEncode.execute(vae, start, end, 64, 64, 9, 1).result
    linked = pack.DaSiWaLoopPrompt.execute(pos, neg, features).result
    assert torch.equal(latent["samples"], native[2]["samples"])
    for actual, ref in zip(linked, native[:2]):
        assert actual[0][0] is ref[0][0]
        assert actual[0][1].keys() == ref[0][1].keys() and actual[0][1]["keep"] == ref[0][1]["keep"]
        for key in ("concat_latent_image", "concat_mask"):
            assert torch.equal(actual[0][1][key], ref[0][1][key])
    print("LOOP PARITY OK: native WAN masks, inputs to dummy VAE, text metadata and empty latent", flush=True)
    verify_bridge(pack, pos, neg)

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.diffusion_model = torch.nn.Module()
            self.diffusion_model.linear = torch.nn.Linear(4, 4, bias=False)
            self.model_config = types.SimpleNamespace(unet_config={})
            with torch.no_grad():
                self.diffusion_model.linear.weight.copy_(torch.eye(4))

    with tempfile.TemporaryDirectory(prefix="dasiwa-lora-smoke-") as temp:
        directory = Path(temp)
        records = {}
        up = torch.ones(4, 1)
        down = torch.ones(1, 4)
        for name, stage in (("high-test.safetensors", "high"), ("low-test.safetensors", "low")):
            safetensors.torch.save_file({"diffusion_model.linear.lora_up.weight": up,
                                        "diffusion_model.linear.lora_down.weight": down}, str(directory / name))
            records[name] = {"stage": stage, "size": (directory / name).stat().st_size, "trained_base": "wan2.2-i2v-a14b"}
        def resolve(category, name):
            assert category == "loras"
            return str(directory / name)
        with mock.patch.object(stack, "catalogue", return_value=records), mock.patch.object(folder_paths, "get_full_path_or_raise", side_effect=resolve):
            model = Tiny()
            base = comfy.model_patcher.ModelPatcher(model, torch.device("cpu"), torch.device("cpu"))
            assert stack.apply(base, "high", {}) is base
            first = pack.DaSiWaLoraHigh.execute(base, enabled_1=True, lora_1="high-test.safetensors", strength_1=.5).result[0]
            assert first is not base and not base.patches
            # Another stack on the same model must clone, not accumulate in base.
            second = pack.DaSiWaLoraLow.execute(first, enabled_1=True, lora_1="low-test.safetensors", strength_1=.25).result[0]
            key = "diffusion_model.linear.weight"
            assert len(first.patches[key]) == 1 and len(second.patches[key]) == 2
            second.patch_model(device_to=torch.device("cpu"), force_patch_weights=True)
            expected = torch.eye(4) + .75 * (up @ down)
            assert torch.allclose(model.diffusion_model.linear.weight, expected)
            sample = torch.arange(4, dtype=torch.float32)[None]
            assert torch.allclose(model.diffusion_model.linear(sample), sample @ expected.T)
            second.unpatch_model(device_to=torch.device("cpu"))
            assert torch.equal(model.diffusion_model.linear.weight, torch.eye(4))
            assert stack.apply(base, "high", {"enabled_1": False, "lora_1": "high-test.safetensors"}) is base
            assert not base.patches
            # A shape mismatch must fail before Comfy's adapter can silently skip it.
            bad = directory / "high-test.safetensors"
            safetensors.torch.save_file({"diffusion_model.linear.lora_up.weight": up,
                                        "diffusion_model.linear.lora_down.weight": torch.ones(1, 7)}, str(bad))
            records[bad.name]["size"] = bad.stat().st_size
            try:
                stack.apply(base, "high", {"enabled_1": True, "lora_1": bad.name})
            except ValueError as error:
                assert "shape mismatch" in str(error)
            else:
                raise AssertionError("Bad LoRA shape was accepted")
    print("LORA SMOKE PASSED: real Comfy clone / two additive patches / CPU forward / unpatch / OFF identity / bad-shape rejection. No WAN GPU or visual compatibility test.", flush=True)


if __name__ == "__main__":
    main()
