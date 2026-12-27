"""In-memory WAN A14B circular bridge. One 33-frame pass, never a second full clip."""
import time

from comfy_api.latest import io

from . import loop_seam


def prepare_latent(samples, features, length):
    """The WAN first frame stands alone; the remaining time bins each cover four frames."""
    import torch
    source = samples["samples"]
    guide = features["concat_latent_image"]
    if (source.ndim != 5 or source.shape[:3] != (1, 16, length // 4 + 1)
            or guide.shape != (1, 16, 9, *source.shape[3:])):
        raise ValueError("Loop Bridge requires a single WAN A14B latent with matching resolution and length")
    # The window starts at N-16, a multiple of 4. Its stand-alone first frame
    # cannot be taken from a four-frame bin; keep the native FLF encoding there.
    # Reuse LOW's aligned groups for both remaining guides, before any MP4.
    fixed = guide.clone()
    fixed[:, :, 1:3] = source[:, :, -4:-2]
    fixed[:, :, 7:9] = source[:, :, 3:5]
    fixed[:, :, 3:7] = 0
    mask = torch.zeros_like(fixed[:, :1])
    mask[:, :, 3:7] = 1
    return {"samples": fixed, "noise_mask": mask}


def regenerate(images, samples, high, low, vae, positive, negative, seed):
    import nodes
    from comfy_extras.nodes_wan import WanFirstLastFrameToVideo
    from comfy import model_management as mm

    n, h, w = len(images) - 1, *images.shape[1:3]
    # At N=80: guides 64..72 and 9..16. Replace 73..79 and 0..8, not
    # the guides themselves. Temporal overlap is available for two cut decisions.
    pos, neg, _ = WanFirstLastFrameToVideo.execute(
        positive, negative, vae, w, h, 33, 1,
        start_image=images[n-16:n-7].cpu(), end_image=images[9:17].cpu()).result
    latent = prepare_latent(samples, pos[0][1], n)
    for model, first in ((high, True), (low, False)):
        mm.throw_exception_if_processing_interrupted()
        started = time.monotonic()
        result = nodes.common_ksampler(
            model, seed, 4, 1.0, "euler", "simple", pos, neg, latent,
            disable_noise=not first, start_step=0 if first else 2, last_step=2 if first else 4,
            force_full_denoise=not first)[0]
        # Preserve only the denoised gap across the sigma handoff. The outer
        # context must still be clean when LOW receives HIGH's leftover noise.
        state = latent["samples"].clone()
        state[:, :, 3:7] = result["samples"][:, :, 3:7]
        latent["samples"] = state
        print(f"[dasiwa-bridge] {'HIGH' if first else 'LOW'} seconds={time.monotonic()-started:.3f}", flush=True)
    return nodes.VAEDecode().decode(vae, latent)[0]


class DaSiWaLoopBridge(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id=cls.__name__, display_name="Loop Bridge · AUTO / FAST / SMOOTH / PRO",
            category="DaSiWa/video",
            inputs=[io.Image.Input("images"), io.Latent.Input("samples"),
                    io.Model.Input("high"), io.Model.Input("low"), io.Vae.Input("vae"),
                    io.Conditioning.Input("positive"), io.Conditioning.Input("negative"),
                    io.Combo.Input("mode", options=["AUTO", "FAST", "SMOOTH", "PRO"], default="AUTO",
                                   tooltip="AUTO: use SMOOTH if motion and joins pass checks; otherwise run PRO. FAST: original FLF. SMOOTH: flow and rhythm repair. PRO: always try a 33-frame WAN pass."),
                    io.Int.Input("bridge_seed", default=42, min=0, max=2147483647,
                                 tooltip="Only affects the extra WAN pass. Choose PRO to force a retry with a cached base video.")],
            outputs=[io.Image.Output(display_name="to RIFE (loop ON)")])

    @classmethod
    def execute(cls, images, samples, high, low, vae, positive, negative, mode, bridge_seed):
        if mode == "FAST":
            return io.NodeOutput(images)
        if mode not in ("AUTO", "SMOOTH", "PRO") or images.ndim != 4 or images.shape[-1] != 3 or len(images) < 17:
            raise ValueError("AUTO/SMOOTH/PRO require a single RGB loop (17+ frames; AUTO/PRO 37+)")
        if mode != "SMOOTH" and (len(images) < 37 or (len(images)-1) % 4 or any(d % 16 for d in images.shape[1:3])):
            raise ValueError("AUTO/PRO require at least 37 frames (4k+1) and width/height divisible by 16")
        started = time.monotonic()

        def resample():
            return regenerate(images, samples, high, low, vae, positive, negative, bridge_seed)

        frames, report = loop_seam.close_loop(images, resample() if mode == "PRO" else None,
                                              auto_bridge=resample if mode == "AUTO" else None)
        print(f"[dasiwa-bridge] mode={mode} {report} seconds={time.monotonic()-started:.3f}", flush=True)
        return io.NodeOutput(frames)
