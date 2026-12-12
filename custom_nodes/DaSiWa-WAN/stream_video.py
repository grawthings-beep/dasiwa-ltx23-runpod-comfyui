"""Single writer, one pending frame. The caller owns the MP4 and atomic rename."""
from concurrent.futures import ThreadPoolExecutor


def rgb8(tensor):
    import torch
    # Convert before crossing PCIe. The input may belong to Comfy's cache.
    rgb = tensor[..., :3].detach().clamp(0, 1)
    return rgb.mul_(255).round_().to(dtype=torch.uint8).cpu().numpy()


def encode(container, stream, images, upscale_2x):
    import av
    from . import postprocess

    def write(array):
        frame = av.VideoFrame.from_ndarray(array, format="rgb24")
        for packet in stream.encode(frame):
            container.mux(packet)

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="dasiwa-mp4") as pool:
        previous = None

        def emit(tensor):
            nonlocal previous
            array = rgb8(tensor)
            if previous is not None:
                previous.result()
            previous = pool.submit(write, array)

        postprocess.upscale(images, enabled=upscale_2x, emit=emit)
        if previous is not None:
            previous.result()
