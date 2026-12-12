"""Small PID-1 supervisor: status -> real CUDA -> exact weights -> ComfyUI."""
import json
import importlib.util
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time
import urllib.request
import uuid

from bootstrap_status import write_status
from gpu_preflight import sanitize
from models import atomic_json, load_manifest, provision, safe_path, valid, resolve_source, aria_download, selected_manifest

BUNDLE = Path(__file__).resolve().parent.parent


def truth(value):
    return str(value).lower() in ("1", "true", "yes", "on")


def audio_enabled():
    profile = os.environ.get("AUDIO_PROFILE", "none").lower()
    if profile not in ("none", "dragonleap-v4"):
        raise ValueError("AUDIO_PROFILE must be none or dragonleap-v4")
    if profile == "dragonleap-v4" and os.environ.get("AUDIO_RUNTIME") != "dragonleap-v4":
        raise RuntimeError("DragonLeap INT8 ConvRot requires the wan22-v9-ltxaudio-cu130 image; do not set AUDIO_RUNTIME manually")
    return profile != "none"


def add_audio_assets(selected):
    if audio_enabled():
        assets = load_manifest(BUNDLE / "config/audio-models.json")
        selected = {**selected, "assets": selected["assets"] + assets}
        if len({a["path"] for a in selected["assets"]}) != len(selected["assets"]) or len({a["id"] for a in selected["assets"]}) != len(selected["assets"]):
            raise ValueError("Duplicate audio model asset")
        print(f"AUDIO PROFILE: dragonleap-v4 / {len(assets)} files / {sum(a['size'] for a in assets)/1e9:.2f} GB; experimental V2A", flush=True)
    return selected


def lipsync_enabled():
    profile = os.environ.get("LIPSYNC_PROFILE", "none").lower()
    if profile not in ("none", "latentsync-1.6"):
        raise ValueError("LIPSYNC_PROFILE must be none or latentsync-1.6")
    if profile != "none" and os.environ.get("LIPSYNC_RUNTIME") != "latentsync-1.6":
        raise RuntimeError("Lip sync requires the wan22-v9-lipsync-cu128 image; do not set LIPSYNC_RUNTIME manually")
    if profile != "none" and audio_enabled():
        raise ValueError("Lip sync uses your speech file, not LTX audio generation: set AUDIO_PROFILE=none")
    return profile != "none"


def add_lipsync_assets(selected):
    if not lipsync_enabled():
        return selected
    assets = load_manifest(BUNDLE / "config/lipsync-models.json")
    merged = selected["assets"] + assets
    if len({a["id"] for a in merged}) != len(merged) or len({a["path"] for a in merged}) != len(merged):
        raise ValueError("Duplicate lip-sync model asset")
    print(f"LIPSYNC PROFILE: latentsync-1.6 / {len(assets)} files / {sum(a['size'] for a in assets)/1e9:.2f} GB; original speech input", flush=True)
    return {**selected, "assets": merged}


def comfy_command(root, config):
    extra = shlex.split(os.environ.get("COMFYUI_ARGS", ""))
    # Preserve CUDA device UUIDs and the native dtype. Never set highvram or
    # cache-none globally; both can be counterproductive on 24/32 GB cards.
    return [sys.executable, str(Path(os.environ.get("COMFYUI_APP", "/opt/ComfyUI")) / "main.py"),
            "--listen", os.environ.get("LISTEN", os.environ.get("COMFYUI_HOST", "0.0.0.0")),
            "--port", os.environ.get("PORT", os.environ.get("COMFYUI_PORT", "8188")),
            "--input-directory", str(root / "input"), "--output-directory", str(root / "output"),
            "--user-directory", str(root / "user"), "--temp-directory", str(root / "temp"),
            "--extra-model-paths-config", str(config / "extra-model-paths.yaml"),
            "--database-url", "sqlite:///" + str(root / "user" / "comfyui.db"),
            "--reserve-vram", os.environ.get("COMFYUI_RESERVE_VRAM", "2"),
            "--preview-method", "none", "--use-pytorch-cross-attention", "--disable-auto-launch",
            "--disable-api-nodes", "--disable-all-custom-nodes", "--whitelist-custom-nodes", "DaSiWa-WAN",
            *(["DaSiWa-LTX-Audio"] if audio_enabled() else []),
            *(["DaSiWa-LipSync"] if lipsync_enabled() else []),
            "--max-upload-size", "300", *extra]


def prepare(root, config):
    for folder in ("input", "output", "temp", "user/default/workflows/DaSiWa-WAN", "models/diffusion_models", "models/text_encoders", "models/vae", "models/loras", "models/auto_mosaic", "models/rife", "models/upscale_models"):
        (root / folder).mkdir(parents=True, exist_ok=True)
    config.mkdir(parents=True, exist_ok=True)
    paths = {"wan_workspace": {"base_path": str(root), **{name: "models/" + name for name in ("diffusion_models", "text_encoders", "vae", "loras", "auto_mosaic", "rife", "upscale_models")}}}
    # JSON is valid YAML, and quotes special characters in mounted paths safely.
    atomic_json(config / "extra-model-paths.yaml", paths)
    copy_workflows(BUNDLE / "workflows", root / "user/default/workflows/DaSiWa-WAN", config)
    if audio_enabled():
        copy_workflows(BUNDLE / "workflows_audio", root / "user/default/workflows/DaSiWa-Audio", config)
    if lipsync_enabled():
        copy_workflows(BUNDLE / "workflows_lipsync", root / "user/default/workflows/DaSiWa-LipSync", config)
    from PIL import Image
    example = root / "input" / "upload-your-image.png"
    if not example.exists():
        Image.new("RGB", (720, 960), (90, 130, 165)).save(example)


def copy_workflows(sources, destination, config):
    destination.mkdir(parents=True, exist_ok=True)
    for source in sources.glob("*.json"):
        target = destination / source.name
        if target.exists() and target.read_bytes() != source.read_bytes():
            backup = config / "workflow-backups" / (str(time.time_ns()) + "-" + source.name)
            backup.parent.mkdir(parents=True, exist_ok=True)
            target.replace(backup)
        if not target.exists():
            target.write_bytes(source.read_bytes())


def stop(child):
    if child and child.poll() is None:
        child.terminate()
        try:
            child.wait(timeout=8)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()


def prepare_mosaic(root, download):
    app = Path(os.environ.get("COMFYUI_APP", "/opt/ComfyUI"))
    module_path = app / "custom_nodes/DaSiWa-WAN/mosaic_model.py"
    if not module_path.exists():
        module_path = BUNDLE / "custom_nodes/DaSiWa-WAN/mosaic_model.py"
    spec = importlib.util.spec_from_file_location("mosaic_model_installer", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    def fetch(asset, stage):
        plan = resolve_source(asset, "civitai")
        aria_download(plan["url"], stage, min(16, max(1, int(os.environ.get("ARIA2_CONNECTIONS", "16")))))
    return module.ensure_model(root / "models", fetch if download else None)


def main():
    started = time.monotonic()
    root = Path(os.environ.get("WORKSPACE_DIR", "/workspace/wan22")).resolve()
    config = root / "config"
    config.mkdir(parents=True, exist_ok=True)
    status = config / "bootstrap-status.json"
    diagnostic = config / "gpu-diagnostics.json"
    boot_id = uuid.uuid4().hex
    child = server = None
    phases = {}

    def progress(phase, message):
        phases[phase] = round(time.monotonic() - started, 2)
        print(f"BOOT {phase} {phases[phase]:.2f}s: {message}", flush=True)
        write_status(status, {"phase": phase, "message": message, "state": "initializing"})

    def terminated(signum, _frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, terminated)
    signal.signal(signal.SIGINT, terminated)
    try:
        print(f"BUNDLE REVISION: {os.environ.get('BUNDLE_REVISION', 'unknown')}", flush=True)
        print("PROFILE: WAN 2.2 SynthSeduction v9 / native FP8-mixed / no extra speed LoRAs", flush=True)
        for key in ("MAIN_UNET_URL", "MAIN_UNET_NAME", "DOWNLOAD_MODELS_BACKGROUND", "CUDA_NORMALIZE_VISIBLE_DEVICES", "CLI_ARGS"):
            if key in os.environ:
                print(f"Legacy {key} ignored; use the WAN template settings.", flush=True)
        write_status(status, {"boot_id": boot_id, "state": "initializing", "phase": "starting", "message": "WAN 2.2を準備しています"}, reset=True)
        server = subprocess.Popen([sys.executable, str(BUNDLE / "scripts/bootstrap_status.py"), "serve", "--file", str(status), "--diagnostics-file", str(diagnostic), "--host", os.environ.get("LISTEN", "0.0.0.0"), "--port", os.environ.get("PORT", os.environ.get("COMFYUI_PORT", "8188"))])
        prepare(root, config)
        os.environ.setdefault("YOLO_CONFIG_DIR", str(config / "ultralytics"))
        os.environ["YOLO_AUTOINSTALL"] = "false"
        progress("cuda-preflight", "モデル取得前にCUDA実演算を確認しています")
        command = [sys.executable, str(BUNDLE / "scripts/gpu_preflight.py"), "--python", sys.executable, "--diagnostics-file", str(diagnostic), "--status-file", str(status), "--boot-id", boot_id]
        if not truth(os.environ.get("CUDA_PREFLIGHT", "1")):
            command += ["--stack-only"]
        else:
            command += ["--timeout", os.environ.get("CUDA_READY_TIMEOUT", "90"), "--interval", "10"]
        if subprocess.call(command) != 0:
            # Include the decisive errno in normal Pod logs as well as the JSON.
            if diagnostic.exists():
                report = json.loads(diagnostic.read_text())
                for attempt in report.get("attempts", [])[-1:]:
                    print("GPU LOWLEVEL: " + json.dumps(sanitize(attempt.get("evidence", {}).get("lowlevel", {}))), flush=True)
            raise RuntimeError("CUDA preflight failed. Save the diagnostic JSON from port 8188.")
        if server.poll() is not None:
            raise RuntimeError("Startup status server could not bind port 8188")
        manifest = config / "selected-models.json"
        lora_profile = os.environ.get("LORA_PROFILE", "ondemand").lower()
        os.environ["LORA_PROFILE"] = lora_profile
        os.environ["WORKSPACE_DIR"] = str(root)
        selected = add_lipsync_assets(add_audio_assets(selected_manifest(BUNDLE / "config/models.json", BUNDLE / "config/loras.json", lora_profile)))
        atomic_json(manifest, selected)
        loras = [a for a in selected["assets"] if a["path"].startswith("loras/")]
        print(f"LORA PROFILE: {lora_profile} / {len(loras)} startup files / {sum(a['size'] for a in loras)/1e9:.2f} GB; workflow switches default OFF", flush=True)
        results = []
        if truth(os.environ.get("DOWNLOAD_MOSAIC_MODELS", "1")):
            progress("mosaic-model", "自動モザイク検出モデル（約19 MB）を取得・検証しています")
            detector = prepare_mosaic(root, truth(os.environ.get("DOWNLOAD_MODELS", "1")))
            # A small CPU forward catches incompatible PT/Ultralytics before a
            # large WAN download or user generation. No GPU memory is reserved.
            subprocess.run([sys.executable, str(BUNDLE / "scripts/mosaic_smoke.py"),
                            "--validate-detector", str(detector)], check=True, timeout=90)
        if truth(os.environ.get("DOWNLOAD_MODELS", "1")):
            sys.path.insert(0, str(BUNDLE / "downloader-libs"))
            os.environ.setdefault("HF_HOME", str(root / ".cache/huggingface"))
            os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
            os.environ.setdefault("HF_XET_NUM_CONCURRENT_RANGE_GETS", "16")
            os.environ.setdefault("HF_XET_CHUNK_CACHE_SIZE_BYTES", "0")
            os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "300")
            results = provision(manifest, root / "models", workers=int(os.environ.get("DOWNLOAD_WORKERS", "3")), connections=int(os.environ.get("ARIA2_CONNECTIONS", "16")), headroom_gb=float(os.environ.get("MODEL_DISK_HEADROOM_GB", "10")), source=os.environ.get("MODEL_SOURCE", "auto"), progress=progress)
        else:
            for asset in load_manifest(manifest):
                if not valid(safe_path(root / "models", asset["path"]), asset):
                    raise RuntimeError(f"DOWNLOAD_MODELS=0 but {asset['id']} is missing or invalid")
        progress("weights-ready", "必須モデル検証完了。ComfyUIを起動しています")
        write_status(status, {"state": "handoff", "phase": "comfyui-starting", "message": "ComfyUIへ切り替えています"})
        stop(server)
        server = None
        child = subprocess.Popen(comfy_command(root, config), cwd=os.environ.get("COMFYUI_APP", "/opt/ComfyUI"))
        port = os.environ.get("PORT", os.environ.get("COMFYUI_PORT", "8188"))
        for _ in range(120):
            if child.poll() is not None:
                raise RuntimeError(f"ComfyUI exited during startup ({child.returncode})")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/system_stats", timeout=1) as response:
                    if response.status == 200:
                        break
            except OSError:
                time.sleep(1)
        else:
            raise RuntimeError("ComfyUI did not become healthy within 120 seconds")
        phases["generation-ready"] = round(time.monotonic() - started, 2)
        atomic_json(config / "startup-metrics.json", {"revision": os.environ.get("BUNDLE_REVISION"), "phases_seconds": phases, "downloads": results, "note": "Does not include image pull/unpack or first generation model loading."})
        print(f"GENERATION READY {phases['generation-ready']}s (excludes image pull and first model load)", flush=True)
        raise SystemExit(child.wait())
    except Exception as exc:
        detail = str(sanitize(str(exc)))
        print("BOOT FAILED: " + detail, file=sys.stderr, flush=True)
        stop(child)
        if server is None or server.poll() is not None:
            server = subprocess.Popen([sys.executable, str(BUNDLE / "scripts/bootstrap_status.py"), "serve", "--file", str(status), "--diagnostics-file", str(diagnostic), "--host", os.environ.get("LISTEN", "0.0.0.0"), "--port", os.environ.get("PORT", os.environ.get("COMFYUI_PORT", "8188"))])
        write_status(status, {"state": "failed", "phase": "failed", "message": "WAN起動失敗", "detail": detail}, preserve_failure=True)
        time.sleep(max(0, min(3600, int(os.environ.get("BOOT_FAILURE_HOLD_SECONDS", "900")))))
        raise SystemExit(1)
    finally:
        stop(child)
        stop(server)


if __name__ == "__main__":
    main()
