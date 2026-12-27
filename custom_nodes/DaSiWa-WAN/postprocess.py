"""Bounded video postprocessing: one RIFE pair and up to four SPAN frames."""
from contextlib import closing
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


class RifePlan:
    """Cache only the original clip/settings, not a CUDA tensor or live iterator."""

    def __init__(self, images, enabled, source_fps, loop):
        _check_images(images)
        self.images = images
        self.source_fps = source_fps
        self.enabled = enabled
        self.loop = loop
        self.count, self.fps = output_spec(len(images), source_fps, enabled, loop)
        self.shape = (self.count, *images.shape[1:])
        self.ndim = 4
        self.dtype = images.dtype

    def __len__(self):
        return self.count


def _rife_bytes(images):
    h, w = images.shape[1:3]
    pixels = math.ceil(h / 64) * math.ceil(w / 64) * 64 * 64
    return max(2 * 1024**3, pixels * 2048)


def _middle(model, a, b, cache):
    import torch
    result = model(a, b, timestep=0.5, scale_list=[8, 4, 2, 1],
                   training=False, fastmode=True, ensemble=False, feature_cache=cache)
    if not torch.isfinite(result).all():
        raise RuntimeError("RIFE produced non-finite pixels; refusing to save")
    return result[0].movedim(0, -1).clamp(0, 1).float()


def _frames(plan, *, fused=False):
    """Yield in display order. OOM retries never include the consumer or completed pairs."""
    import torch
    from comfy import model_management as mm
    images = plan.images
    if not plan.enabled:
        yield from images[:len(plan)]
        return
    from . import rife_arch
    device = mm.get_torch_device()
    if device.type == "cuda" and not fused:
        reserve_workspace(mm, device, _rife_bytes(images))
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    path = verified_path("rife", RIFE_NAME)
    model = rife_arch.IFNet(arch_ver="4.7")
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    model.eval()
    cache = {}
    i = 0
    retried = False
    started = time.monotonic()
    elapsed = 0.
    a = b = raw = next_raw = middle = None
    try:
        while i < len(images) - 1:
            mm.throw_exception_if_processing_interrupted()
            try:
                if a is None:
                    model.to(device=device, dtype=dtype)
                    raw = images[i].detach().to(device=device)
                    a = raw.movedim(-1, 0).unsqueeze(0).to(dtype=dtype)
                next_raw = images[i+1].detach().to(device=device)
                b = next_raw.movedim(-1, 0).unsqueeze(0).to(dtype=dtype)
                middle = _middle(model, a, b, cache)
            except Exception as exc:
                if device.type != "cuda":
                    raise
                mm.raise_non_oom(exc)
            else:
                # Keep originals in their source precision; only RIFE itself uses fp16.
                elapsed += time.monotonic() - started
                yield raw if fused else images[i]
                yield middle
                raw, a, middle = next_raw, b, None
                i += 1
                started = time.monotonic()
                continue
            a = b = raw = next_raw = middle = None
            cache.clear()
            rife_arch.backwarp_tenGrid.clear()
            if not retried:
                retried = True
                # Never drop all WAN weights or evict the active SPAN patcher.
                if not fused:
                    mm.free_memory(mm.get_free_memory(device) + _rife_bytes(images), device)
                mm.soft_empty_cache()
                print(f"[dasiwa-post] RIFE CUDA OOM at pair {i}: retry on GPU", flush=True)
            else:
                device, dtype = torch.device("cpu"), torch.float32
                model.to(device=device, dtype=dtype)
                mm.soft_empty_cache()
                print(f"[dasiwa-post] RIFE CUDA OOM at pair {i}: CPU retry (slower)", flush=True)
        if not plan.loop:
            yield images[-1]
    finally:
        cache.clear()
        rife_arch.backwarp_tenGrid.clear()
    print(f"[dasiwa-post] RIFE {len(images)}->{plan.count} frames {plan.fps:g}fps "
          f"device={device} fused={fused} seconds={elapsed:.3f}", flush=True)


def interpolate(images, enabled=True, source_fps=16.0, loop=True):
    import torch
    from comfy.utils import ProgressBar
    plan = RifePlan(images, enabled, source_fps, loop)
    if not enabled:
        return images[:plan.count], plan.fps
    output = torch.empty(plan.shape, device="cpu", dtype=torch.float32)
    progress = ProgressBar(plan.count)
    with torch.inference_mode(), closing(_frames(plan)) as frames:
        for i, frame in enumerate(frames):
            output[i].copy_(frame)
            progress.update(1)
    return output, plan.fps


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
            result = torch.zeros((len(image), 3, *self.divisor.shape[-2:]), device=self.device, dtype=torch.float32)
            for (sy, sx), (dy, dx), mask in self.tiles:
                tile = model(image[:, :, sy, sx].float())
                result[:, :, dy, dx].add_(tile * mask)
            result.div_(self.divisor)
        return result.movedim(1, -1).clamp_(0, 1).contiguous()


def _checked_batch(batch, n, h, w):
    import torch
    if tuple(batch.shape) != (n, h * 2, w * 2, 3) or not torch.isfinite(batch).all():
        raise RuntimeError("Invalid SPAN output; refusing to save")
    return batch.detach()


def _batch_limit(mm, device, required):
    # Do not unload WAN just to increase throughput. Use existing spare VRAM.
    if device.type != "cuda":
        return 1
    spare = mm.get_free_memory(device) - mm.extra_reserved_memory()
    return 4 if spare >= 4 * required else 2 if spare >= 2 * required else 1


def _input_frames(images, fused):
    if isinstance(images, RifePlan):
        yield from _frames(images, fused=fused)
    else:
        yield from images


def _span_batch(plan, model, frames, h, w):
    import torch
    # Keep temporaries out of the caller's traceback after a failed batch.
    if len(frames) == 1:
        batch = frames[0].unsqueeze(0)
    else:
        batch = torch.stack([frame.to(plan.device) for frame in frames])
    return _checked_batch(plan.frame(model, batch), len(frames), h, w)


def upscale(images, enabled=True, *, emit=None):
    import torch
    from comfy import model_management as mm
    from comfy.utils import ProgressBar
    from comfy_extras.nodes_upscale_model import UpscaleModelLoader, ImageUpscaleWithModel
    _check_images(images)
    deferred = isinstance(images, RifePlan)
    if not enabled and not deferred and emit is None:
        return images
    started = time.monotonic()
    n, h, w, c = images.shape
    scale = 2 if enabled else 1
    output = None if emit is not None else torch.empty((n, h * scale, w * scale, c), device="cpu", dtype=torch.float32)
    progress = ProgressBar(n)
    device = mm.get_torch_device()
    model = plan = None
    fast = fused = False
    fast_frames = 0
    limit = 1
    if enabled:
        verified_path("upscale_models", UPSCALE_NAME)
        model = UpscaleModelLoader.execute(UPSCALE_NAME).result[0]
        if model.scale != 2:
            raise RuntimeError("Expected the pinned 2x SPAN model")
        device = model.patcher.load_device
        fast = images.dtype == torch.float32 and mm.intermediate_dtype() == torch.float32
        fused = deferred and images.enabled and fast and device == mm.get_torch_device()
    try:
        if fast:
            # One workspace at a time. Leave room for live RIFE features between calls.
            required = 512 * 512 * 3 * 4 * 2 * 384 + h * w * 192
            if fused:
                required = max(required, _rife_bytes(images)) + 256 * 1024**2
            try:
                mm.load_models_gpu([model.patcher], memory_required=required, force_full_load=True)
                plan = _SpanTiles(h, w, device)
                limit = _batch_limit(mm, device, required)
            except Exception as exc:
                if device.type != "cuda":
                    raise
                mm.raise_non_oom(exc)
                fast = fused = False
                plan = None
                print("[dasiwa-post] SPAN setup OOM: retry with Comfy tiling", flush=True)

        with torch.inference_mode(), closing(_input_frames(images, fused)) as frames:
            i = 0
            pending = []
            while i < n:
                mm.throw_exception_if_processing_interrupted()
                size = min(limit, n - i)
                while len(pending) < size:
                    pending.append(next(frames))
                if not enabled:
                    batch = pending[0].unsqueeze(0)
                elif fast:
                    try:
                        batch = _span_batch(plan, model, pending[:size], h, w)
                    except Exception as exc:
                        if device.type != "cuda":
                            raise
                        mm.raise_non_oom(exc)
                        if size > 1:
                            limit = 2 if size >= 4 else 1
                        else:
                            fast = False
                            plan = None
                            limit = 1
                        print(f"[dasiwa-post] SPAN CUDA OOM at frame {i}: "
                              f"retry batch={limit} native={not fast}", flush=True)
                        continue
                    fast_frames += size
                else:
                    # Comfy retries 512 -> 256 -> 128. It can unload the SPAN
                    # patcher, so stay on this path for the rest of the video.
                    native = ImageUpscaleWithModel.execute(model, pending[0].unsqueeze(0).cpu())
                    batch = _checked_batch(native.result[0], 1, h, w)
                    del native
                # Only publish a fully successful batch. Encoder errors must
                # propagate, never rewind or duplicate an already emitted frame.
                if emit is None:
                    output[i:i+size].copy_(batch)
                else:
                    for j in range(size):
                        emit(batch[j])
                del batch, pending[:size]
                i += size
                progress.update(size)
            if next(frames, None) is not None:
                raise RuntimeError("Unexpected extra postprocess frame")
    finally:
        del plan
        if model is not None:
            mm.unload_model_and_clones(model.patcher)
    operation = "SPAN+stream" if emit is not None else "SPAN"
    print(f"[dasiwa-post] {operation} {n} frames {w}x{h}->{w*scale}x{h*scale} "
          f"device={device} fast_frames={fast_frames} batch={limit} includes_rife={deferred and images.enabled} "
          f"seconds={time.monotonic() - started:.3f}", flush=True)
    return output
