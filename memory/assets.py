"""Pinned model downloads for the local experiment."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "runs/fwem"
BASE = "Qwen/Qwen3.5-4B"
FWEM = "sdkyuan/FWEM-Qwen3.5-4B-v1"
REVISIONS = {
    BASE: "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
    FWEM: "792d77e72f34315d1f8ce33845942a311e555bb0",
}


def snapshot(name):
    return ROOT / "hf/hub" / ("models--" + name.replace("/", "--")) / "snapshots" / REVISIONS[name]


if __name__ == "__main__":
    from huggingface_hub import snapshot_download
    for name, revision in REVISIONS.items():
        snapshot_download(name, revision=revision, cache_dir=ROOT / "hf/hub",
                          allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt"])
