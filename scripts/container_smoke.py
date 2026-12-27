"""Real CPU ComfyUI server, workflow schemas and MP4; no WAN GPU inference."""
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from models import load_manifest, valid, safe_path
from startup import BUNDLE, comfy_command, prepare, stop, audio_enabled, lipsync_enabled


def fetch_post_models(root):
    # Only 25.8 MB of public postprocess weights; never download WAN in CI.
    # root is a TemporaryDirectory removed inside this same Docker RUN layer.
    for asset in load_manifest(BUNDLE / "config/models.json"):
        if asset["id"] not in ("rife", "upscale"):
            continue
        path = safe_path(root / "models", asset["path"])
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/{asset['repo']}/resolve/{asset['revision']}/{asset['file']}"
        import shutil
        with urllib.request.urlopen(url, timeout=90) as source, path.open("wb") as target:
            shutil.copyfileobj(source, target)
        assert valid(path, asset), f"Postprocess weight validation failed: {asset['id']}"


def verify_tiling(root):
    """Compare both axes, partial edge tiles and repeated frames with pinned Comfy."""
    import sys
    app = Path(os.environ.get("COMFYUI_APP", "/opt/ComfyUI"))
    sys.path[:0] = [str(app), str(app / "custom_nodes/DaSiWa-WAN")]
    import torch
    import comfy.utils
    import postprocess
    from spandrel import ModelLoader

    path = root / "models/upscale_models" / postprocess.UPSCALE_NAME
    model = ModelLoader().load_from_file(str(path)).eval()
    rng = torch.Generator().manual_seed(44)
    with torch.inference_mode():
        for h, w in ((64, 64), (32, 513), (544, 80), (544, 544)):
            plan = postprocess._SpanTiles(h, w, torch.device("cpu"))
            for _ in range(2):
                image = torch.rand((1, h, w, 3), generator=rng)
                expected = comfy.utils.tiled_scale(image.movedim(-1, 1), model, tile_x=512, tile_y=512,
                                                   overlap=32, upscale_amount=2)
                actual = plan.frame(model, image)
                assert torch.equal(expected.movedim(1, -1).clamp(0, 1), actual), (h, w)
    print("SPAN PARITY OK: real weights, CPU float32, 8 frames with pinned Comfy tiling", flush=True)


def verify_batch_route(root, port, api):
    import io
    import zipfile
    from PIL import Image

    endpoint = f"http://127.0.0.1:{port}/dasiwa/loop-batch"
    with urllib.request.urlopen(endpoint, timeout=10) as page:
        assert "Loop一括生成" in page.read().decode("utf-8")
    assert api("/dasiwa/loop-batch/example")["version"] == 1
    catalogue = api("/dasiwa/loop-batch/loras")
    assert len(catalogue["high"]) == 19 and len(catalogue["low"]) == 20
    assert api("/dasiwa/loop-batch/status")["batch"] is None

    def upload(data, headers):
        request = urllib.request.Request(endpoint + "/start", data=data, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=20) as response:
                return response.status, json.load(response)
        except urllib.error.HTTPError as error:
            return error.code, json.load(error) if error.code != 403 else {}

    assert upload(b"not a ZIP", {})[0] == 403
    headers = {"X-DaSiWa-Batch": "1"}
    assert upload(b"not a ZIP", headers)[0] == 400
    image, bundle = io.BytesIO(), io.BytesIO()
    Image.new("RGB", (64, 64), "blue").save(image, "PNG")
    with zipfile.ZipFile(bundle, "w") as archive:
        archive.writestr("frame.png", image.getvalue())
        archive.writestr("batch.json", json.dumps({"version": 1, "jobs": [
            {"image": "frame.png", "prompt": "One"},
            {"image": "frame.png", "prompt": "Two"},
        ]}))
    # Test the real batch upload -> image & graph validation -> queue -> failure.
    # These stub weight names allow schema validation, but cannot run WAN.
    assert upload(bundle.getvalue(), headers)[0] == 400
    assert not list((root / "input").glob("DaSiWa-batch/*"))
    for asset in load_manifest(BUNDLE / "config/models.json"):
        if asset["id"] in {"high", "low", "text", "vae"}:
            safe_path(root / "models", asset["path"]).write_bytes(b"test stub, not a model")
    code, payload = upload(bundle.getvalue(), headers)
    assert code == 202, payload
    for _ in range(60):
        state = api("/dasiwa/loop-batch/status")["batch"]
        if state["state"] != "running":
            break
        time.sleep(.25)
    assert state["state"] == "failed", state
    assert [j["state"] for j in state["jobs"]] == ["failed", "skipped"], state
    assert "prompt_id" in state["jobs"][0] and "prompt_id" not in state["jobs"][1], state
    print("LOOP BATCH SMOKE OK: ZIP upload, real prompt validation/queue, stops after first failure", flush=True)


def main():
    with tempfile.TemporaryDirectory(prefix="dasiwa-smoke-") as temp:
        root = Path(temp)
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
        os.environ.update(PORT=str(port), LISTEN="127.0.0.1", COMFYUI_ARGS="--cpu", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
        os.environ.update(WORKSPACE_DIR=str(root), LORA_PROFILE="ondemand", DOWNLOAD_MODELS="1")
        prepare(root, root / "config")
        fetch_post_models(root)
        verify_tiling(root)
        from mosaic_smoke import create_fixture
        create_fixture(root / "models/auto_mosaic")
        child = subprocess.Popen(comfy_command(root, root / "config"), cwd=os.environ.get("COMFYUI_APP", "/opt/ComfyUI"))

        def api(path, data=None):
            request = urllib.request.Request(f"http://127.0.0.1:{port}" + path, data=json.dumps(data).encode() if data is not None else None, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(request, timeout=10) as response:
                return json.load(response)

        try:
            for _ in range(120):
                if child.poll() is not None:
                    raise RuntimeError("CPU ComfyUI failed to start")
                try:
                    info = api("/object_info")
                    break
                except OSError:
                    time.sleep(1)
            else:
                raise TimeoutError("CPU ComfyUI did not start")
            graphs = list((BUNDLE / "api").glob("*.json"))
            if audio_enabled():
                graphs += list((BUNDLE / "api_audio").glob("*.json"))
            if lipsync_enabled():
                graphs += list((BUNDLE / "api_lipsync").glob("*.json"))
            for path in graphs:
                graph = json.loads(path.read_text())
                for key, node in graph.items():
                    schema = info[node["class_type"]]
                    inputs = {**schema["input"].get("required", {}), **schema["input"].get("optional", {})}
                    assert set(node["inputs"]) <= set(inputs), (path.name, key, "unknown input")
                    assert set(schema["input"].get("required", {})) <= set(node["inputs"]), (path.name, key, "missing input")
                    for name, value in node["inputs"].items():
                        if isinstance(value, list):
                            upstream = info[graph[value[0]]["class_type"]]
                            assert upstream["output"][value[1]] == inputs[name][0], (key, name, "type mismatch")
                        elif isinstance(inputs[name][0], list) and name not in ("unet_name", "clip_name", "vae_name", "image", "file", "audio"):
                            assert value in inputs[name][0], (key, name, value)
                print(f"SCHEMA OK: {path.name}", flush=True)
            import av
            for name, rife, scale, loop, expected, fps, width in (
                ("loop-post", True, True, True, 6, 32, 128),
                ("stream-post", True, True, True, 6, 32, 128),
                ("stream-native", False, False, True, 3, 16, 64),
                ("stream-rife-only", True, False, True, 6, 32, 64),
                ("stream-span-only", False, True, True, 3, 16, 128),
                ("legacy-loop", True, True, True, 6, 32, 128),
                ("loop-disabled", False, False, True, 3, 16, 64),
                ("i2v-post", True, True, False, 7, 32, 128),
            ):
                prompt = {
                    "1": {"class_type": "EmptyImage", "inputs": {"width": 64, "height": 64, "batch_size": 4, "color": 6724044}},
                    "4": {"class_type": "DaSiWaRIFE2x", "inputs": {"images": ["1", 0], "enabled": rife, "source_fps": 16.0, "loop": loop}},
                    "5": {"class_type": "DaSiWaUpscale2x", "inputs": {"images": ["4", 0], "enabled": scale}},
                    "3": {"class_type": "DaSiWaAutoMosaic", "inputs": {"images": ["5", 0], "coverage_preset": "JUST", "confidence": .95, "iou_threshold": .5, "block_size": 20, "max_gap_frames": 3, "target_classes": "pussy,penis,testicles", "device": "cpu", "trim_last_frame": False}},
                    "2": {"class_type": "DaSiWaSaveMP4", "inputs": {"images": ["3", 0], "fps": ["4", 1], "filename_prefix": "smoke/" + name, "crf": 18, "trim_last_frame": False}},
                }
                if loop and name != "legacy-loop":
                    prompt["4"]["class_type"] = "DaSiWaRIFEPlan"
                    prompt["5"]["class_type"] = "DaSiWaLoopUpscale2x"
                if name.startswith("stream-"):
                    del prompt["5"], prompt["3"]
                    prompt["2"]["class_type"] = "DaSiWaLoopStreamMP4"
                    prompt["2"]["inputs"].update(images=["4", 0], upscale_2x=scale)
                result = api("/prompt", {"prompt": prompt, "client_id": "build-smoke"})
                prompt_id = result["prompt_id"]
                for _ in range(120):
                    history = api("/history/" + prompt_id)
                    if prompt_id in history:
                        assert history[prompt_id]["status"]["status_str"] == "success", history
                        break
                    time.sleep(1)
                else:
                    raise TimeoutError("Postprocessed MP4 prompt timed out")
                files = list((root / "output/smoke").glob(name + "_*.mp4"))
                assert len(files) == 1
                with av.open(files[0]) as container:
                    assert float(container.streams.video[0].average_rate) == fps
                    frames = list(container.decode(video=0))
                    assert len(frames) == expected and frames[0].width == width
                print(f"POST SMOKE OK: {name}: {expected} frames, {fps}fps, {width}x{width}", flush=True)
            if lipsync_enabled():
                import importlib.util
                import numpy as np
                module_path = Path("/opt/ComfyUI/custom_nodes/DaSiWa-LipSync/media.py")
                spec = importlib.util.spec_from_file_location("speech_smoke_media", module_path)
                media = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(media)
                wave = (.1*np.sin(np.arange(48000)*2*np.pi*440/48000)).astype(np.float32)[None, :]
                media.write_wave(root / "input/speech-smoke.wav", wave, 48000)
                prompt = {
                    "1": {"class_type": "EmptyImage", "inputs": {"width": 64, "height": 64, "batch_size": 25, "color": 6724044}},
                    "2": {"class_type": "LoadAudio", "inputs": {"audio": "speech-smoke.wav"}},
                    "3": {"class_type": "DaSiWaSaveSpeechMP4", "inputs": {"images": ["1", 0], "audio": ["2", 0], "filename_prefix": "smoke/speech"}},
                }
                prompt_id = api("/prompt", {"prompt": prompt, "client_id": "speech-smoke"})["prompt_id"]
                for _ in range(60):
                    history = api("/history/" + prompt_id)
                    if prompt_id in history:
                        assert history[prompt_id]["status"]["status_str"] == "success", history
                        break
                    time.sleep(1)
                else:
                    raise TimeoutError("Speech MP4 smoke timed out")
                files = list((root / "output/smoke").glob("speech_*.mp4"))
                assert len(files) == 1
                with av.open(str(files[0])) as container:
                    assert len(container.streams.audio) == 1
                    assert container.streams.video[0].average_rate == 25
                    assert len(list(container.decode(video=0))) == 25
                print("SPEECH SAVE SMOKE OK: native LoadAudio -> native speech saver -> 25fps MP4/AAC", flush=True)
            verify_batch_route(root, port, api)
            print("SMOKE PASSED: CPU startup, all schemas, real RIFE/SPAN weights -> random-weight detector -> MP4 encode/decode. ON/OFF FPS + single loop trim verified. Official detector weights and WAN GPU inference NOT RUN.", flush=True)
        finally:
            stop(child)


if __name__ == "__main__":
    main()
