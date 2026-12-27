import asyncio
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
import uuid
import zipfile

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("batch_loop_test", ROOT / "custom_nodes/DaSiWa-WAN/batch_loop.py")
batch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(batch)


class ValidationTests(unittest.TestCase):
    catalog = {"H.safetensors": {"stage": "high"}, "L.safetensors": {"stage": "low"}}
    installed = set(catalog)

    def parse(self, jobs, installed=None):
        return batch.parse_manifest(json.dumps({"version": 1, "jobs": jobs}).encode(),
                                    self.catalog, self.installed if installed is None else installed)

    def test_fixed_loop_settings_and_independent_slots(self):
        jobs = self.parse([
            {"image": "a.png", "prompt": "one\nline two", "high": [{"name": "H.safetensors", "strength": .75}], "seed": 7},
            {"image": "b.png", "prompt": "two", "low": [{"name": "L.safetensors", "strength": -0.25}]},
        ])
        base = batch.loop_graph()
        batch_id = str(uuid.uuid4())
        jobs[0]["input_name"], jobs[1]["input_name"] = "001.png", "002.png"
        one, two = (batch.make_prompt(base, j, batch_id, n) for n, j in enumerate(jobs, 1))
        self.assertEqual(one["7"]["inputs"]["text"], "one\nline two")
        self.assertEqual(one["11"]["inputs"]["noise_seed"], 7)
        self.assertEqual(two["11"], base["11"])
        self.assertEqual(one["10"], base["10"])
        self.assertEqual(one["17"], base["17"])
        self.assertEqual(one["22"]["inputs"]["mode"], "FAST")
        self.assertEqual(one["21"], base["21"])
        self.assertEqual(one["14"]["inputs"]["upscale_2x"], base["14"]["inputs"]["upscale_2x"])
        self.assertTrue(one["19"]["inputs"]["enabled_1"])
        self.assertFalse(two["19"]["inputs"]["enabled_1"])
        self.assertFalse(one["20"]["inputs"]["enabled_1"])
        self.assertEqual(two["20"]["inputs"]["strength_1"], -0.25)
        self.assertTrue(two["14"]["inputs"]["filename_prefix"].endswith("/002"))
        self.assertEqual(base["1"]["inputs"]["image"], "upload-your-image.png")
        self.assertFalse(any("mosaic" in node["class_type"].lower() for node in one.values()))

    def test_reject_invalid_stage_missing_duplicate_and_invalid_strength(self):
        job = {"image": "a.png", "prompt": "motion"}
        for override in (
            {"image": "../escape.png"}, {"image": "C:/escape.png"}, {"image": r"a\b.png"},
            {"prompt": " "}, {"seed": True}, {"graph": {}},
            {"high": [{"name": "L.safetensors", "strength": 1}]},
            {"high": [{"name": "H.safetensors", "strength": float("nan")}]},
            {"high": [{"name": "H.safetensors", "strength": 1}] * 2},
        ):
            with self.subTest(override=override), self.assertRaisesRegex(ValueError, "Job 1"):
                self.parse([{**job, **override}])
        with self.assertRaisesRegex(ValueError, "not installed"):
            self.parse([{**job, "low": [{"name": "L.safetensors", "strength": 1}]}], set())
        with self.assertRaisesRegex(ValueError, "Duplicate JSON key"):
            batch.parse_manifest(b'{"version":1,"version":1,"jobs":[]}', self.catalog, self.installed)

    def test_zip_stages_only_referenced_images_and_reuses_names(self):
        with tempfile.TemporaryDirectory() as temp:
            root, archive = Path(temp) / "in", Path(temp) / "batch.zip"
            data = io.BytesIO()
            Image.new("RGB", (64, 64), "blue").save(data, format="PNG")
            with zipfile.ZipFile(archive, "w") as z:
                z.writestr("batch.json", json.dumps({"version": 1, "jobs": [
                    {"image": "images/猫.png", "prompt": "one"}, {"image": "images/猫.png", "prompt": "two"},
                ]}))
                z.writestr("images/", b"")
                z.writestr("images/猫.png", data.getvalue())
                z.writestr("ignored.txt", "ignore")
            jobs, staged = batch.prepare_bundle(archive, root, str(uuid.uuid4()), self.catalog, self.installed)
            self.assertEqual(jobs[0]["input_name"], jobs[1]["input_name"])
            self.assertEqual([p.name for p in staged.iterdir()], ["001.png"])
            self.assertEqual((root / jobs[0]["input_name"]).read_bytes(), data.getvalue())

    def test_bad_archive_never_writes_outside_and_cleans_partial_stage(self):
        with tempfile.TemporaryDirectory() as temp:
            root, archive = Path(temp) / "in", Path(temp) / "batch.zip"
            data = io.BytesIO()
            Image.new("RGB", (64, 64), "blue").save(data, format="PNG")
            for bad_entry, error in ((("../escape.png", b"bad"), "Invalid ZIP path"),
                                     (("images/b.png", b"not an image"), "Job 2: invalid image")):
                with zipfile.ZipFile(archive, "w") as z:
                    z.writestr("batch.json", json.dumps({"version": 1, "jobs": [
                        {"image": "images/a.png", "prompt": "one"}, {"image": "images/b.png", "prompt": "two"},
                    ]}))
                    z.writestr("images/a.png", data.getvalue())
                    z.writestr(*bad_entry)
                with self.assertRaisesRegex(ValueError, error):
                    batch.prepare_bundle(archive, root, str(uuid.uuid4()), self.catalog, self.installed)
                self.assertFalse((Path(temp) / "escape.png").exists())
                self.assertFalse(list(root.glob("DaSiWa-batch/*")))


class SerialTests(unittest.IsolatedAsyncioTestCase):
    async def test_next_not_submitted_until_previous_save(self):
        controller = batch.Batch("batch", [{"image": "a"}, {"image": "b"}])
        started, allow_save = asyncio.Event(), asyncio.Event()
        queued = []

        def enqueue(prompt):
            queued.append(prompt)
            return str(len(queued))

        async def wait_for_mp4(pid, prompt):
            started.set()
            if pid == "1":
                await allow_save.wait()
            return {"filename": f"{prompt}.mp4"}

        task = asyncio.create_task(controller.run(["a", "b"], enqueue, wait_for_mp4))
        await started.wait()
        self.assertEqual(queued, ["a"])
        self.assertEqual(controller.jobs[1]["state"], "waiting")
        allow_save.set()
        await task
        self.assertEqual(queued, ["a", "b"])
        self.assertEqual(controller.state, "done")
        self.assertEqual([j["output"]["filename"] for j in controller.jobs], ["a.mp4", "b.mp4"])

    async def test_failed_or_stopped_job_never_enqueues_the_next_one(self):
        for stop in (False, True):
            controller = batch.Batch("batch", [{"image": "a"}, {"image": "b"}])
            queued = []

            async def finish(pid, prompt):
                if not stop:
                    raise RuntimeError("simulated OOM")
                controller.stop_requested = True
                return {"filename": "done.mp4"}

            await controller.run(["a", "b"], lambda p: queued.append(p) or "id", finish)
            self.assertEqual(queued, ["a"])
            self.assertEqual(controller.jobs[1]["state"], "skipped")
            self.assertEqual(controller.state, "stopped" if stop else "failed")


if __name__ == "__main__":
    unittest.main()
