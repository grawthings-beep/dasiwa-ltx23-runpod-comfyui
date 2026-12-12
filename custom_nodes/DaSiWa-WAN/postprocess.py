"""Bounded GPU work: one RIFE pair / one upscale frame, no runtime downloads."""
import hashlib
import math
from pathlib import Path
import time

RIFE_NAME = "rife49.pth"
UPSCALE_NAME = "2xNomosUni_span_multijpg.safetensors"
ASSETS = {
    RIFE_NAME: (21345274, "e55fd00f3cc184e3c65961f4bb827a9da022e78eed36b055242c0ac30000d533"),
    UPSCALE_NAME: (4461056, "bee2a9c082f2b8f6e7f5db504b36593c24a1a959511f587114c399ca58b9c92c"),
}


def verified_path(folder, name):
    import folder_paths
    path = Path(folder_paths.get_full_path_or_raise(folder, name))
    size, digest = ASSETS[name]
    if path.stat().st_size != size:
        raise RuntimeError(f"Invalid {name} size; restart with DOWNLOAD_MODELS=1")
    with path.open("rb") as handle:
        actual = hashlib.file_digest(handle, "sha256").hexdigest()
    if actual != digest:
        raise RuntimeError(f"Invalid {name} SHA256; refusing to load")
    return path


def output_spec(count, source_fps, enabled, loop):
    if count < 2 or not math.isfinite(source_fps) or not 1 <= source_fps <= 60:
        raise ValueError("RIFE needs at least 2 frames and source_fps in [1, 60]")
    return ((count - 1) * 2 + 1 if enabled else count) - int(loop), source_fps * (2 if enabled else 1)


def _check_images(images):
    if images.ndim != 4 or images.shape[-1] != 3 or len(images) < 1:
        raise ValueError("Expected nonempty RGB IMAGE [frames,height,width,3]")


def reserve_workspace(mm, device, size):
    """Keep resident weights when possible. Comfy counts reusable allocator blocks."""
    target = size + mm.extra_reserved_memory()
    if mm.get_free_memory(device) < target:
        mm.free_memory(target, device)


def _middle(model, a, b):
    import torch
    result = model(a, b, timestep=0.5, scale_list=[8, 4, 2, 1],
                   training=False, fastmode=True, ensemble=False)
    if not torch.isfinite(result).all():
        raise RuntimeError("RIFE produced non-finite pixels; refusing to save")
    return result[0].movedim(0, -1).clamp(0, 1).to(device="cpu", dtype=torch.float32)


def interpolate(images, enabled=True, source_fps=16.0, loop=True):
    import torch
    from comfy import model_management as mm
    from comfy.utils import ProgressBar
    _check_images(images)
    count, fps = output_spec(len(images), source_fps, enabled, loop)
    if not enabled:
        return images[:-1] if loop else images, fps
    from . import rife_arch
    path = verified_path("rife", RIFE_NAME)
    started = time.monotonic()
    device = mm.get_torch_device()
    if device.type == "cuda":
        h, w = images.shape[1:3]
        pixels = math.ceil(h / 64) * math.ceil(w / 64) * 64 * 64
        reserve_workspace(mm, device, max(2 * 1024**3, pixels * 2048))
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    output = torch.empty((count, *images.shape[1:]), device="cpu", dtype=torch.float32)
    model = rife_arch.IFNet(arch_ver="4.7")  # 4.9 weights use the 4.7 architecture.
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    model.eval()
    progress = ProgressBar(len(images) - 1)
    i = 0
    retried_cuda = False
    a = b = None
    inputs = images.detach().movedim(-1, 1)
    try:
        with torch.inference_mode():
            while i < len(images) - 1:
                try:
                    model.to(device=device, dtype=dtype)
                    a = inputs[i:i+1].to(device=device, dtype=dtype)
                    while i < len(images) - 1:
                        mm.throw_exception_if_processing_interrupted()
                        b = inputs[i+1:i+2].to(device=device, dtype=dtype)
                        output[2 * i].copy_(images[i])
                        output[2 * i + 1].copy_(_middle(model, a, b))
                        # The right frame is also the next pair's left frame.
                        a = b
                        i += 1
                        progress.update(1)
                    break
                except Exception as exc:
                    if device.type != "cuda":
                        raise
                    mm.raise_non_oom(exc)
                # Drop the traceback and retry only the unfinished pair.
                a = b = None
                rife_arch.backwarp_tenGrid.clear()
                if not retried_cuda:
                    retried_cuda = True
                    mm.unload_all_models()
                    mm.soft_empty_cache()
                    print(f"[dasiwa-post] RIFE CUDA OOM at pair {i}: offload and retry on GPU", flush=True)
                else:
                    device, dtype = torch.device("cpu"), torch.float32
                    model.to(device=device, dtype=dtype)
                    mm.soft_empty_cache()
                    print(f"[dasiwa-post] RIFE CUDA OOM at pair {i}: CPU retry (slower)", flush=True)
            if not loop:
                output[-1].copy_(images[-1])
    finally:
        rife_arch.backwarp_tenGrid.clear()
        del model, a, b
    print(f"[dasiwa-post] RIFE {len(images)}->{count} frames {fps:g}fps "
          f"device={device} seconds={time.monotonic() - started:.3f}", flush=True)
    return output, fps


class _SpanTiles:
    """Comfy's 512/32 tiling for the pinned 2x model, reused for one video only."""

    def __init__(self, h, w, device):
        import torch
        self.device = device
        self.tiles = []
        if h <= 512 and w <= 512:
            return
        self.divisor = torch.zeros((1, 1, h * 2, w * 2), device=device, dtype=torch.float32)
        ramp = torch.arange(1, 65, device=device, dtype=torch.float32) / 64
        masks = {}
        rows = range(0, h - 32, 480) if h > 512 else (0,)
        cols = range(0, w - 32, 480) if w > 512 else (0,)
        for y in rows:
            for x in cols:
                th, tw = min(512, h - y), min(512, w - x)
                if (th, tw) not in masks:
                    mask = torch.ones((1, 1, th * 2, tw * 2), device=device, dtype=torch.float32)
                    for dim in (2, 3):
                        if mask.size(dim) > 64:
                            edge = ramp[:, None] if dim == 2 else ramp
                            mask.narrow(dim, 0, 64).mul_(edge)
                            mask.narrow(dim, -64, 64).mul_(edge.flip(0))
                    masks[th, tw] = mask
                src = (slice(y, y + th), slice(x, x + tw))
                dst = (slice(y * 2, (y + th) * 2), slice(x * 2, (x + tw) * 2))
                mask = masks[th, tw]
                self.divisor[:, :, dst[0], dst[1]].add_(mask)
                self.tiles.append((src, dst, mask))

    def frame(self, model, image):
        import torch
        image = image.movedim(-1, 1).to(self.device)
        if not self.tiles:
            result = model(image.float())
        else:
            result = torch.zeros((1, 3, *self.divisor.shape[-2:]), device=self.device, dtype=torch.float32)
            for (sy, sx), (dy, dx), mask in self.tiles:
                tile = model(image[:, :, sy, sx].float())
                result[:, :, dy, dx].add_(tile * mask)
            result.div_(self.divisor)
        return result.movedim(1, -1).clamp_(0, 1).contiguous()


def _checked_frame(frame, h, w):
    import torch
    if tuple(frame.shape) != (1, h * 2, w * 2, 3) or not torch.isfinite(frame).all():
        raise RuntimeError("Invalid SPAN output; refusing to save")
    return frame[0].detach()


def upscale(images, enabled=True, *, emit=None):
    import torch
    from comfy import model_management as mm
    from comfy.utils import ProgressBar
    from comfy_extras.nodes_upscale_model import UpscaleModelLoader, ImageUpscaleWithModel
    _check_images(images)
    if not enabled:
        if emit is not None:
            for frame in images:
                mm.throw_exception_if_processing_interrupted()
                emit(frame)
            return
        return images
    verified_path("upscale_models", UPSCALE_NAME)
    started = time.monotonic()
    model = UpscaleModelLoader.execute(UPSCALE_NAME).result[0]
    if model.scale != 2:
        raise RuntimeError("Expected the pinned 2x SPAN model")
    n, h, w, c = images.shape
    output = None if emit is not None else torch.empty((n, h * 2, w * 2, c), device="cpu", dtype=torch.float32)
    progress = ProgressBar(n)
    device = model.patcher.load_device
    fast = images.dtype == torch.float32 and mm.intermediate_dtype() == torch.float32
    plan = None
    fast_frames = 0
    try:
        with torch.inference_mode():
            for i in range(n):
                mm.throw_exception_if_processing_interrupted()
                if fast:
                    try:
                        if plan is None:
                            # Same Comfy memory estimate, plus space for on-device blending.
                            required = 512 * 512 * 3 * 4 * 2 * 384 + h * w * 192
                            mm.load_models_gpu([model.patcher], memory_required=required, force_full_load=True)
                            plan = _SpanTiles(h, w, device)
                        frame = _checked_frame(plan.frame(model, images[i:i+1]), h, w)
                        fast_frames += 1
                    except Exception as exc:
                        if device.type != "cuda":
                            raise
                        mm.raise_non_oom(exc)
                        fast = False
                        plan = None
                        print(f"[dasiwa-post] SPAN CUDA OOM at frame {i}: retry with Comfy tiling", flush=True)
                if not fast:
                    # Native 512 -> 256 -> 128 tile retry, without changing any earlier frames.
                    frame = _checked_frame(ImageUpscaleWithModel.execute(model, images[i:i+1]).result[0], h, w)
                if emit is None:
                    output[i].copy_(frame)
                else:
                    # Never retry an encoder error as a tile OOM; each frame is sent once.
                    emit(frame)
                del frame
                progress.update(1)
    finally:
        del plan
        mm.unload_model_and_clones(model.patcher)
        del model
    operation = "SPAN+stream" if emit is not None else "SPAN"
    print(f"[dasiwa-post] {operation} {n} frames {w}x{h}->{w*2}x{h*2} "
          f"device={device} fast_frames={fast_frames} seconds={time.monotonic() - started:.3f}", flush=True)
    return output
