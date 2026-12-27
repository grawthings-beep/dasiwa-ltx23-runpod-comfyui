"""Native WAN extension. Optional LoRA downloads run in a separate process."""
import json
import os
import time
from fractions import Fraction
import av
import folder_paths
from comfy_api.latest import ComfyExtension, io, ui
from .mosaic_nodes import WanAutoMosaicVideo, MODEL_FILENAME, DEFAULT_CLASSES, DEFAULT_BLOCK_SIZE
from . import postprocess, lora_stack, stream_video
from .loop_inputs import DaSiWaLoopEncode, DaSiWaLoopPrompt
from .loop_bridge import DaSiWaLoopBridge


class DaSiWaLoraHigh(io.ComfyNode):
    stage = "high"

    @classmethod
    def define_schema(cls):
        options = lora_stack.choices(cls.stage, folder_paths.get_filename_list("loras"))
        inputs = [io.Model.Input("model")]
        for i in range(1, lora_stack.SLOTS + 1):
            inputs += [io.Boolean.Input(f"enabled_{i}", default=False),
                       io.Combo.Input(f"lora_{i}", options=options, default=lora_stack.NONE),
                       io.Float.Input(f"strength_{i}", default=1.0, min=-10, max=10, step=0.05,
                                      tooltip="Neutral starting value, not an author recommendation. Compare one LoRA at a time.")]
        return io.Schema(node_id=cls.__name__, display_name=f"{cls.stage.upper()} LoRA · 3 Optional Slots",
                         category="DaSiWa/loaders", inputs=inputs, outputs=[io.Model.Output()])

    @classmethod
    def execute(cls, model, **values):
        return io.NodeOutput(lora_stack.apply(model, cls.stage, values))


class DaSiWaLoraLow(DaSiWaLoraHigh):
    stage = "low"


LoopFrames = io.Custom("DASIWAFRAMES")


# Comfy V3 caches RETURN_TYPES on each registered class. Keep the two
# different output schemas as siblings under an unregistered base.
class _RIFEBase(io.ComfyNode):
    deferred = False

    @classmethod
    def define_schema(cls):
        first = LoopFrames.Output(display_name="frames") if cls.deferred else io.Image.Output()
        label = "RIFE 4.9 · Loop Pipeline" if cls.deferred else "RIFE 4.9 · 2x / Loop Timing"
        return io.Schema(node_id=cls.__name__, display_name=label, category="DaSiWa/video",
            inputs=[io.Image.Input("images"), io.Boolean.Input("enabled", default=True),
                    io.Float.Input("source_fps", default=16, min=1, max=60, step=1),
                    io.Boolean.Input("loop", default=True, tooltip="Remove ONE final generated endpoint AFTER interpolation. Keep trim disabled downstream.")],
            outputs=[first, io.Float.Output(display_name="output_fps")])

    @classmethod
    def execute(cls, images, enabled, source_fps, loop):
        if cls.deferred:
            plan = postprocess.RifePlan(images, enabled, source_fps, loop)
            return io.NodeOutput(plan, plan.fps)
        frames, fps = postprocess.interpolate(images, enabled, source_fps, loop)
        return io.NodeOutput(frames, fps)


class DaSiWaRIFE2x(_RIFEBase):
    pass


class DaSiWaRIFEPlan(_RIFEBase):
    deferred = True


class DaSiWaUpscale2x(io.ComfyNode):
    deferred = False

    @classmethod
    def define_schema(cls):
        source = LoopFrames if cls.deferred else io.Image
        label = "SPAN · 2x Loop Pipeline" if cls.deferred else "SPAN · 2x Framewise Upscale"
        return io.Schema(node_id=cls.__name__, display_name=label, category="DaSiWa/video",
            inputs=[source.Input("images"), io.Boolean.Input("enabled", default=True)],
            outputs=[io.Image.Output()])

    @classmethod
    def execute(cls, images, enabled):
        return io.NodeOutput(postprocess.upscale(images, enabled))


class DaSiWaLoopUpscale2x(DaSiWaUpscale2x):
    deferred = True


class DaSiWaAutoMosaic(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="DaSiWaAutoMosaic", display_name="Loop Auto Mosaic · JUST", category="DaSiWa/video",
            inputs=[io.Image.Input("images"),
                    io.Combo.Input("coverage_preset", options=["JUST", "WIDE", "SAFE"], default="JUST"),
                    io.Float.Input("confidence", default=0.30, min=0.05, max=0.95, step=0.01),
                    io.Float.Input("iou_threshold", default=0.50, min=0.05, max=0.95, step=0.01),
                    io.Int.Input("block_size", default=DEFAULT_BLOCK_SIZE, min=0, max=128, step=1,
                                 tooltip="Output pixels after upscale. Default 20px; 1px steps. 0 keeps legacy automatic sizing."),
                    io.Int.Input("max_gap_frames", default=3, min=0, max=24),
                    io.String.Input("target_classes", default=DEFAULT_CLASSES),
                    io.Combo.Input("device", options=["auto", "cpu"], default="auto"),
                    io.Boolean.Input("trim_last_frame", default=True,
                                     tooltip="Remove repeated loop endpoint BEFORE circular mask gap filling. Disable trim in the MP4 saver.")],
            outputs=[io.Image.Output(display_name="mosaicked_images")])

    @classmethod
    def execute(cls, images, coverage_preset, confidence, iou_threshold, block_size,
                max_gap_frames, target_classes, device, trim_last_frame):
        if images.ndim != 4 or len(images) < (2 if trim_last_frame else 1):
            raise ValueError("Expected a nonempty video (at least 2 frames when trimming)")
        if trim_last_frame:
            images = images[:-1]
        result = WanAutoMosaicVideo().apply(images, MODEL_FILENAME, coverage_preset,
            confidence, iou_threshold, block_size, max_gap_frames, target_classes, device)
        return io.NodeOutput(result[0])


class DaSiWaSaveMP4(io.ComfyNode):
    streaming = False
    deferred = False

    @classmethod
    def define_schema(cls):
        label = "SPAN 2x + Save MP4 · Stream" if cls.streaming else "Save MP4 · DaSiWa"
        if cls.deferred:
            label = "SPAN 2x + Save MP4 · Loop Pipeline"
        source = LoopFrames if cls.deferred else io.Image
        return io.Schema(node_id=cls.__name__, display_name=label, category="DaSiWa/video", is_output_node=True,
            inputs=[source.Input("images"), io.Float.Input("fps", default=16, min=1, max=120, step=1),
                    io.String.Input("filename_prefix", default="DaSiWa/video"),
                    io.Int.Input("crf", default=18, min=0, max=51),
                    io.Boolean.Input("trim_last_frame", default=False, tooltip="Keep OFF for Loop: RIFE already removed the endpoint.")]
                    + ([io.Boolean.Input("upscale_2x", default=True)] if cls.streaming else []),
            hidden=[io.Hidden.prompt, io.Hidden.extra_pnginfo])

    @classmethod
    def execute(cls, images, fps, filename_prefix, crf, trim_last_frame, upscale_2x=False):
        started = time.monotonic()
        if images.ndim != 4 or len(images) < 1 or (trim_last_frame and len(images) < 2):
            raise ValueError("Expected a nonempty video (at least 2 frames when trimming)")
        if trim_last_frame:
            if cls.deferred:
                images = postprocess.interpolate(images.images, images.enabled, images.source_fps, images.loop)[0]
            images = images[:-1]
        height, width = images.shape[1:3]
        if cls.streaming and upscale_2x:
            height, width = 2 * height, 2 * width
        if height % 2 or width % 2:
            raise ValueError("H.264 output needs even width and height")
        folder, filename, counter, subfolder, _ = folder_paths.get_save_image_path(filename_prefix, folder_paths.get_output_directory(), width, height)
        name = f"{filename}_{counter:05}_.mp4"
        path = os.path.join(folder, name)
        partial = path + ".partial"
        try:
            with av.open(partial, "w", format="mp4", options={"movflags": "+faststart"}) as container:
                metadata = {}
                if cls.hidden.prompt is not None:
                    metadata["prompt"] = cls.hidden.prompt
                if cls.hidden.extra_pnginfo is not None:
                    metadata.update(cls.hidden.extra_pnginfo)
                container.metadata["comment"] = json.dumps(metadata)
                stream = container.add_stream("libx264", rate=Fraction(str(fps)))
                stream.width, stream.height = width, height
                stream.pix_fmt = "yuv420p"
                stream.options = {"crf": str(crf), "preset": "veryfast"}
                if cls.streaming:
                    stream_video.encode(container, stream, images, upscale_2x)
                else:
                    for tensor in images:
                        frame = av.VideoFrame.from_ndarray(stream_video.rgb8(tensor), format="rgb24")
                        for packet in stream.encode(frame):
                            container.mux(packet)
                for packet in stream.encode():
                    container.mux(packet)
            os.replace(partial, path)
        except BaseException:
            if os.path.isfile(partial):
                os.unlink(partial)
            raise
        print(f"[dasiwa-post] MP4 {len(images)} frames {width}x{height} includes_span={cls.streaming and upscale_2x} "
              f"includes_rife={isinstance(images, postprocess.RifePlan) and images.enabled} "
              f"seconds={time.monotonic() - started:.3f}", flush=True)
        return io.NodeOutput(ui=ui.PreviewVideo([ui.SavedResult(name, subfolder, io.FolderType.output)]))


class DaSiWaStreamMP4(DaSiWaSaveMP4):
    streaming = True


class DaSiWaLoopStreamMP4(DaSiWaStreamMP4):
    deferred = True


class DaSiWaExtension(ComfyExtension):
    async def get_node_list(self):
        return [DaSiWaSaveMP4, DaSiWaStreamMP4, DaSiWaAutoMosaic, DaSiWaRIFE2x, DaSiWaUpscale2x,
                DaSiWaRIFEPlan, DaSiWaLoopUpscale2x, DaSiWaLoopStreamMP4,
                DaSiWaLoraHigh, DaSiWaLoraLow, DaSiWaLoopEncode, DaSiWaLoopPrompt, DaSiWaLoopBridge]


async def comfy_entrypoint():
    from . import batch_routes
    batch_routes.register()
    return DaSiWaExtension()
