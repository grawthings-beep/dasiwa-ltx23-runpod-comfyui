"""Validated bundle -> fixed, non-mosaic Loop graph -> one outstanding prompt."""
import asyncio
import copy
import json
import math
from pathlib import Path, PurePosixPath
import re
import shutil
import uuid
import zipfile

from PIL import Image


MIB = 1024 ** 2
MAX_UPLOAD = 100 * MIB
MAX_IMAGE = 20 * MIB
MAX_MANIFEST = 512 * 1024
MAX_JOBS = 30
IMAGE_FORMATS = {".png": "PNG", ".jpg": "JPEG", ".jpeg": "JPEG", ".webp": "WEBP"}
REPO = Path(__file__).resolve().parents[2]
TEMPLATE = Path("/opt/wan22/api/02_DaSiWa_v9_Loop.json")
EXAMPLE = {
    "version": 1,
    "jobs": [
        {"image": "images/01.png", "prompt": "Locked-off camera. The hair sways in a gentle breeze. The motion returns smoothly to the starting pose.",
         "high": [], "low": [{"name": "wind.safetensors", "strength": 0.6}], "seed": 123456789},
        {"image": "images/02.jpg", "prompt": "The subject smiles and blinks once.\nThe motion ends in the original pose.",
         "high": [], "low": []}
    ],
}


def unique_object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Duplicate JSON key: {key}")
        obj[key] = value
    return obj


def member_path(name):
    if not isinstance(name, str) or not 1 <= len(name) <= 240 or re.search(r"[\\:\x00-\x1f\x7f]", name):
        raise ValueError("Invalid ZIP path")
    keys = name.split("/")
    if any(k in ("", ".", "..") for k in keys):
        raise ValueError(f"Invalid ZIP path: {name}")
    return name


def parse_manifest(data, catalog, installed):
    spec = json.loads(data.decode("utf-8-sig"), object_pairs_hook=unique_object)
    if not isinstance(spec, dict) or set(spec) != {"version", "jobs"} or type(spec["version"]) is not int or spec["version"] != 1:
        raise ValueError("batch.json needs exactly version: 1 and jobs: [...]")
    jobs = spec["jobs"]
    if not isinstance(jobs, list) or not 1 <= len(jobs) <= MAX_JOBS:
        raise ValueError(f"jobs must contain 1–{MAX_JOBS} items")
    for pos, job in enumerate(jobs, 1):
        try:
            if not isinstance(job, dict) or not set(job) <= {"image", "prompt", "high", "low", "seed"}:
                raise ValueError("Allowed fields: image, prompt, high, low, seed")
            image = member_path(job.get("image"))
            if PurePosixPath(image).suffix.lower() not in IMAGE_FORMATS:
                raise ValueError("Use a PNG, JPG or WebP image")
            prompt = job.get("prompt")
            if not isinstance(prompt, str) or not 1 <= len(prompt.strip()) <= 8000 or "\0" in prompt:
                raise ValueError("prompt must contain 1–8000 characters")
            if "seed" in job and (type(job["seed"]) is not int or not 0 <= job["seed"] < 2**64):
                raise ValueError("seed must be an integer from 0 to 2^64-1")
            for stage in ("high", "low"):
                slots = job.setdefault(stage, [])
                if not isinstance(slots, list) or len(slots) > 3:
                    raise ValueError(f"{stage}: use a list with up to 3 LoRAs")
                seen = set()
                for slot in slots:
                    if not isinstance(slot, dict) or set(slot) != {"name", "strength"} or not isinstance(slot["name"], str):
                        raise ValueError(f"{stage}: each LoRA needs name and strength")
                    name, strength = slot["name"], slot["strength"]
                    if catalog.get(name, {}).get("stage") != stage:
                        raise ValueError(f"{stage}: '{name}' is not in this side's catalogue")
                    if name not in installed:
                        raise ValueError(f"{stage}: '{name}' is not installed on this Pod")
                    if name in seen:
                        raise ValueError(f"{stage}: duplicate LoRA '{name}'")
                    if type(strength) not in (float, int) or not -10 <= strength <= 10 or not math.isfinite(strength):
                        raise ValueError(f"{stage}: strength must be between -10 and 10")
                    seen.add(name)
        except ValueError as error:
            raise ValueError(f"Job {pos}: {error}") from error
    return jobs


def read_bounded(archive, entry, maximum):
    if entry.file_size > maximum or entry.flag_bits & 1:
        raise ValueError(f"Oversized or encrypted ZIP entry: {entry.filename}")
    with archive.open(entry) as source:
        data = source.read(maximum + 1)
    if len(data) > maximum or len(data) != entry.file_size:
        raise ValueError(f"Invalid ZIP entry size: {entry.filename}")
    return data


def prepare_bundle(zip_path, input_root, batch_id, catalog, installed):
    """Read referenced members only; never extract paths supplied by a ZIP."""
    import io

    root = Path(input_root) / "DaSiWa-batch" / uuid.UUID(batch_id).hex
    with zipfile.ZipFile(zip_path) as archive:
        entries = archive.infolist()
        if len(entries) > 256 or sum(e.file_size for e in entries) > MAX_UPLOAD:
            raise ValueError("ZIP has too many entries or expands past 100 MiB")
        members = {}
        for entry in entries:
            name = member_path(entry.filename.rstrip("/") if entry.is_dir() else entry.filename)
            if name.casefold() in members:
                raise ValueError(f"Duplicate ZIP path: {name}")
            members[name.casefold()] = entry
        manifest = members.get("batch.json")
        if manifest is None or manifest.filename != "batch.json":
            raise ValueError("Put batch.json at the root of the ZIP")
        jobs = parse_manifest(read_bounded(archive, manifest, MAX_MANIFEST), catalog, installed)
        root.mkdir(parents=True, exist_ok=False)
        try:
            paths = {}
            for pos, job in enumerate(jobs, 1):
                name = job["image"]
                if name not in paths:
                    entry = members.get(name.casefold())
                    if entry is None or entry.filename != name or entry.is_dir():
                        raise ValueError(f"Job {pos}: image not found in ZIP: {name}")
                    suffix = PurePosixPath(name).suffix.lower()
                    data = read_bounded(archive, entry, MAX_IMAGE)
                    try:
                        with Image.open(io.BytesIO(data), formats=[IMAGE_FORMATS[suffix]]) as image:
                            if max(image.size) > 4096 or getattr(image, "n_frames", 1) != 1:
                                raise ValueError("Image must be still and at most 4096 px per side")
                            image.load()
                    except (OSError, ValueError, Image.DecompressionBombError) as error:
                        raise ValueError(f"Job {pos}: invalid image {name}: {error}") from error
                    path = root / f"{pos:03d}{suffix}"
                    path.write_bytes(data)
                    paths[name] = path.relative_to(input_root).as_posix()
                job["input_name"] = paths[name]
            return jobs, root
        except BaseException:
            shutil.rmtree(root)
            raise


def loop_graph():
    template = TEMPLATE if TEMPLATE.is_file() else REPO / "api/02_DaSiWa_v9_Loop.json"
    graph = json.loads(template.read_text(encoding="utf-8"))
    expected = {"1": "LoadImage", "7": "CLIPTextEncode", "10": "DaSiWaLoopEncode",
                "11": "KSamplerAdvanced", "14": "DaSiWaLoopStreamMP4", "17": "DaSiWaRIFEPlan",
                "19": "DaSiWaLoraHigh", "20": "DaSiWaLoraLow", "22": "DaSiWaLoopBridge"}
    if (any(graph.get(i, {}).get("class_type") != cls for i, cls in expected.items())
        or any("mosaic" in n["class_type"].lower() for n in graph.values())
        or graph["10"]["inputs"]["batch_size"] != 1 or graph["17"]["inputs"]["loop"] is not True):
        raise ValueError("Fixed single-image, non-mosaic Loop API workflow is incompatible")
    # Existing ZIP jobs did not request a second WAN pass per item.
    graph["22"]["inputs"]["mode"] = "FAST"
    return graph


def make_prompt(graph, job, batch_id, pos):
    result = copy.deepcopy(graph)
    result["1"]["inputs"]["image"] = job["input_name"]
    result["7"]["inputs"]["text"] = job["prompt"]
    if "seed" in job:
        result["11"]["inputs"]["noise_seed"] = job["seed"]
    result["14"]["inputs"]["filename_prefix"] = f"DaSiWa/batch/{uuid.UUID(batch_id).hex}/{pos:03d}"
    for side, node in (("high", "19"), ("low", "20")):
        values = result[node]["inputs"]
        for i in range(1, 4):
            slots = job[side]
            slot = slots[i-1] if len(slots) >= i else None
            values[f"enabled_{i}"] = bool(slot and slot["strength"])
            values[f"lora_{i}"] = slot["name"] if slot else "None"
            values[f"strength_{i}"] = float(slot["strength"]) if slot else 1.0
    return result


class Batch:
    def __init__(self, batch_id, jobs):
        self.id = batch_id
        self.jobs = [{"image": j["image"], "state": "waiting"} for j in jobs]
        self.state = "running"
        self.stop_requested = False

    def snapshot(self):
        return {"id": self.id, "state": self.state, "jobs": self.jobs, "stop_requested": self.stop_requested}

    async def run(self, prompts, enqueue, wait_for_mp4):
        for job, prompt in zip(self.jobs, prompts, strict=True):
            if self.stop_requested:
                self.state = "stopped"
                break
            try:
                prompt_id = enqueue(prompt)
                job.update(state="submitted", prompt_id=prompt_id)
                output = await wait_for_mp4(prompt_id, prompt)
                job.update(state="done", output=output)
            except Exception as error:
                job.update(state="failed", error=str(error)[:800])
                self.state = "failed"
                break
            # Allow an already queued stop request to take effect before the next enqueue.
            await asyncio.sleep(0)
        else:
            self.state = "done"
        for job in self.jobs:
            if job["state"] == "waiting":
                job["state"] = "skipped"
