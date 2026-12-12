"""Same-origin upload and status page, attached to the existing Comfy server."""
import asyncio
import logging
from pathlib import Path, PurePosixPath
import shutil
import tempfile
import time
from urllib.parse import urlsplit
import uuid
import zipfile

from aiohttp import web
import execution
import folder_paths
from server import PromptServer

from . import batch_loop as loop, lora_stack


PREFIX = "/dasiwa/loop-batch"


def history_output(history, prefix):
    status = history.get("status") or {}
    if status.get("status_str") != "success" or not status.get("completed"):
        for kind, data in status.get("messages", []):
            if kind == "execution_error":
                raise ValueError(f"{data.get('node_type', 'ComfyUI')}: {data.get('exception_message', 'generation failed')}")
            if kind == "execution_interrupted":
                raise ValueError("Generation interrupted")
        raise ValueError("Generation did not complete")
    expected = PurePosixPath(prefix)
    outputs = history.get("outputs", {}).get("14", {}).get("images", [])
    if len(outputs) != 1:
        raise ValueError("Expected a single saved MP4 from the Loop saver")
    output = outputs[0]
    name = output.get("filename", "")
    if (output.get("type") != "output" or output.get("subfolder") != expected.parent.as_posix()
        or PurePosixPath(name).name != name or not name.startswith(expected.name + "_") or not name.endswith(".mp4")):
        raise ValueError("Unexpected Loop output")
    path = Path(folder_paths.get_output_directory()) / expected.parent.as_posix() / name
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError("MP4 is missing on disk")
    return {"filename": name, "subfolder": expected.parent.as_posix(), "type": "output"}


class Control:
    def __init__(self, server):
        self.server = server
        self.batch = None
        self.task = None
        self.preparing = False

    async def validate(self, jobs, batch_id):
        graph = loop.loop_graph()
        result = []
        for pos, job in enumerate(jobs, 1):
            prompt_id = str(uuid.uuid4())
            prompt = loop.make_prompt(graph, job, batch_id, pos)
            valid, error, targets, node_errors = await execution.validate_prompt(prompt_id, prompt, None)
            if not valid or node_errors or not targets or list(targets) != ["14"]:
                detail = "; ".join(
                    f"{n.get('class_type', 'Node')}: {e.get('details') or e.get('message', '')}"
                    for n in node_errors.values() for e in n.get("errors", [])
                ) or (error or {}).get("message", "Loop validation failed")
                raise ValueError(f"Job {pos}: {detail[:1000]}")
            result.append((prompt_id, prompt, targets))
        return result

    def enqueue(self, item):
        prompt_id, prompt, targets = item
        number = self.server.number
        self.server.number += 1
        extra = {"create_time": int(time.time() * 1000)}
        self.server.prompt_queue.put((number, prompt_id, prompt, extra, targets, {}))
        return prompt_id

    async def wait_for_mp4(self, prompt_id, item):
        queue = self.server.prompt_queue
        prefix = item[1]["14"]["inputs"]["filename_prefix"]
        while True:
            result = queue.get_history(prompt_id).get(prompt_id)
            if result is not None:
                return history_output(result, prefix)
            running, pending = queue.get_current_queue()
            if not any(row[1] == prompt_id for row in (*running, *pending)):
                # The worker could finish between the history and queue snapshots.
                result = queue.get_history(prompt_id).get(prompt_id)
                if result is None:
                    raise ValueError("Prompt was removed from the ComfyUI queue or history")
                return history_output(result, prefix)
            await asyncio.sleep(0.75)


def write_allowed(request):
    site = request.headers.get("Sec-Fetch-Site")
    origin = request.headers.get("Origin")
    return (request.headers.get("X-DaSiWa-Batch") == "1"
            and site in (None, "same-origin", "none")
            and (not origin or site == "same-origin" or urlsplit(origin).netloc.lower() == request.host.lower()))


def register():
    server = PromptServer.instance
    control = Control(server)
    routes = server.routes

    @routes.get(PREFIX)
    async def page(request):
        return web.FileResponse(Path(__file__).with_name("batch_loop.html"))

    @routes.get(PREFIX + "/status")
    async def status(request):
        return web.json_response(
            {"preparing": control.preparing, "batch": control.batch.snapshot() if control.batch else None},
            headers={"Cache-Control": "no-store"})

    @routes.get(PREFIX + "/example")
    async def example(request):
        return web.json_response(loop.EXAMPLE, headers={"Content-Disposition": 'attachment; filename="batch.json"'})

    @routes.get(PREFIX + "/loras")
    async def loras(request):
        installed = folder_paths.get_filename_list("loras")
        return web.json_response({side: lora_stack.choices(side, installed)[1:] for side in ("high", "low")})

    @routes.post(PREFIX + "/start")
    async def start(request):
        if not write_allowed(request):
            raise web.HTTPForbidden()
        if control.preparing or (control.task is not None and not control.task.done()):
            return web.json_response({"error": "A Loop batch is already active"}, status=409)
        if request.content_length and request.content_length > loop.MAX_UPLOAD:
            return web.json_response({"error": "ZIP must be no larger than 100 MiB"}, status=413)
        control.preparing = True
        root = None
        success = False
        try:
            batch_id = str(uuid.uuid4())
            with tempfile.TemporaryFile(dir=folder_paths.get_temp_directory()) as bundle:
                size = 0
                async for data in request.content.iter_chunked(256 * 1024):
                    size += len(data)
                    if size > loop.MAX_UPLOAD:
                        return web.json_response({"error": "ZIP must be no larger than 100 MiB"}, status=413)
                    bundle.write(data)
                bundle.seek(0)
                installed = set(lora_stack.catalogue() if lora_stack.on_demand() else folder_paths.get_filename_list("loras"))
                jobs, root = await asyncio.to_thread(
                    loop.prepare_bundle, bundle, Path(folder_paths.get_input_directory()),
                    batch_id, lora_stack.catalogue(), installed)
            prompts = await control.validate(jobs, batch_id)
            control.batch = loop.Batch(batch_id, jobs)
            control.task = asyncio.create_task(control.batch.run(prompts, control.enqueue, control.wait_for_mp4))
            success = True
            return web.json_response(control.batch.snapshot(), status=202)
        except (ValueError, zipfile.BadZipFile, NotImplementedError, OSError, RuntimeError, RecursionError) as error:
            return web.json_response({"error": str(error)[:1200]}, status=400)
        finally:
            control.preparing = False
            if root is not None and not success:
                try:
                    shutil.rmtree(root)
                except OSError:
                    logging.exception("Could not clean up rejected DaSiWa Loop batch inputs")

    @routes.post(PREFIX + "/stop/{batch_id}")
    async def stop(request):
        if not write_allowed(request):
            raise web.HTTPForbidden()
        if control.batch is None or control.batch.id != request.match_info["batch_id"] or control.batch.state != "running":
            return web.json_response({"error": "The selected Loop batch is not active"}, status=409)
        control.batch.stop_requested = True
        return web.json_response(control.batch.snapshot())
