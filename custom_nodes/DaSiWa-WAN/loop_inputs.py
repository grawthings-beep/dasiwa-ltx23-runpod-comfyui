"""Separate native first/last conditioning from text so Comfy can reuse it."""
import time

from comfy_api.latest import io
from comfy_execution.progress import ProgressHandler, add_progress_handler, get_progress_state

LoopData = io.Custom("DASIWA_LOOP_DATA")


class LoopTimers(ProgressHandler):
    def __init__(self):
        super().__init__("dasiwa-loop")
        self.started = {}

    def start_handler(self, node_id, state, prompt_id):
        self.started[node_id] = time.monotonic()

    def finish_handler(self, node_id, state, prompt_id):
        start = self.started.pop(node_id, None)
        if start is None:  # Cached nodes finish without starting.
            return
        node = get_progress_state().dynprompt.get_node(node_id)
        kind = node["class_type"]
        if kind == "KSamplerAdvanced":
            kind = "HIGH" if node["inputs"].get("start_at_step") == 0 else "LOW"
        if kind in ("HIGH", "LOW", "UNETLoader", "CLIPTextEncode", "DaSiWaLoopEncode",
                    "VAEDecode", "DaSiWaLoraHigh", "DaSiWaLoraLow"):
            print(f"[dasiwa-time] {kind} node={node_id} seconds={time.monotonic() - start:.3f}", flush=True)


class DaSiWaLoopEncode(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id=cls.__name__, display_name="Loop · Encode endpoints", category="DaSiWa/video",
            inputs=[io.Vae.Input("vae"), io.Image.Input("start_image"), io.Image.Input("end_image"),
                    io.Int.Input("width", default=720, min=16, max=16384, step=16),
                    io.Int.Input("height", default=960, min=16, max=16384, step=16),
                    io.Int.Input("length", default=81, min=1, max=16384, step=4),
                    io.Int.Input("batch_size", default=1, min=1, max=4096)],
            outputs=[LoopData.Output(display_name="features"), io.Latent.Output(display_name="latent")])

    @classmethod
    def fingerprint_inputs(cls, **kwargs):
        # Comfy resets its registry before evaluating cache keys on every job.
        # Register even on cache hits. No extra invalidation or CUDA sync.
        if "dasiwa-loop" not in get_progress_state().handlers:
            add_progress_handler(LoopTimers())
        return False

    @classmethod
    def execute(cls, vae, start_image, end_image, width, height, length, batch_size):
        from comfy_extras.nodes_wan import WanFirstLastFrameToVideo
        # The native node only adds image metadata to each text conditioning.
        positive, _, latent = WanFirstLastFrameToVideo.execute(
            [[None, {}]], [], vae, width, height, length, batch_size,
            start_image=start_image, end_image=end_image).result
        return io.NodeOutput(positive[0][1], latent)


class DaSiWaLoopPrompt(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id=cls.__name__, display_name="Loop · Attach text", category="DaSiWa/video",
            inputs=[io.Conditioning.Input("positive"), io.Conditioning.Input("negative"), LoopData.Input("features")],
            outputs=[io.Conditioning.Output(display_name="positive"), io.Conditioning.Output(display_name="negative")])

    @classmethod
    def execute(cls, positive, negative, features):
        from node_helpers import conditioning_set_values
        return io.NodeOutput(conditioning_set_values(positive, features), conditioning_set_values(negative, features))
