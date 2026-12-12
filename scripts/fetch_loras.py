"""Fetch only selected manifest IDs. Downloader dependencies stay outside Comfy."""
import os
from pathlib import Path
import sys

from models import load_manifest, provision_assets

BUNDLE = Path(__file__).resolve().parents[1]


def requested(stage, ids):
    assets = load_manifest(BUNDLE / "config/loras.json")
    selected = [a for a in assets if a["id"] in ids and a["stage"] == stage and a["path"].startswith("loras/")]
    if not 1 <= len(ids) <= 3 or len(selected) != len(ids):
        raise ValueError("Invalid, duplicate or wrong-stage LoRA IDs")
    return selected


def fetch(stage, ids):
    if (os.getenv("LORA_PROFILE") != "ondemand" or
            os.getenv("DOWNLOAD_MODELS", "1").lower() not in ("1", "yes", "true", "on")):
        raise RuntimeError("On-demand downloads disabled")
    sys.path.insert(0, str(BUNDLE / "downloader-libs"))
    root = Path(os.environ["WORKSPACE_DIR"]) / "models"
    return provision_assets(requested(stage, ids), root, workers=int(os.getenv("DOWNLOAD_WORKERS", "3")),
                            connections=int(os.getenv("ARIA2_CONNECTIONS", "16")),
                            headroom_gb=float(os.getenv("MODEL_DISK_HEADROOM_GB", "10")),
                            source=os.getenv("MODEL_SOURCE", "auto"))


if __name__ == "__main__":
    try:
        fetch(sys.argv[1], sys.argv[2:])
    except Exception as exc:
        print(str(exc) if isinstance(exc, (ValueError, RuntimeError)) else type(exc).__name__, file=sys.stderr)
        raise SystemExit(1)
