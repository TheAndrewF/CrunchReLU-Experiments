"""CPU-only Modal app that builds the 500M-token TinyStories BPE cache.

Kept separate from ``cloud/modal_app.py`` so building data does not require a
payment method: Modal validates every function defined in an app module,
including the GPU functions, before running. This module defines CPU-only
functions and shares the same ``crunchrelu-data`` volume.

Usage (from the repository root):

    modal run cloud/modal_build_data.py::build_data
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = REPO_ROOT.parent
TOKENIZER_JSON = WORKSPACE_ROOT / "data" / "tinystories_bpe8k" / "tokenizer.json"

WORKDIR = "/workspace"
DATA_MOUNT = "/data"
DATA_500M = f"{DATA_MOUNT}/tinystories_bpe8k_500m"
REMOTE_TOKENIZER = "/opt/crunchrelu/tokenizer.json"

# Match the archived 100M-token cache exactly for the reused tokenizer,
# validation split, and first 100M training tokens.
KNOWN_TOKENIZER_SHA256 = "60f122523e3c8c92275a5c452fc805af15c9b099e8bee61dbce2d387a5ae3bcf"
KNOWN_100M_TRAIN_SHA256 = "d199ba6110c42d9fb3ee7583c88794768c044c901c476fa018ee5639f12ec368"
KNOWN_VAL_SHA256 = "ce2336e21a83032052b4773d584fcbd6e5b752f89dc3d9038f95019bf7afa52a"

app = modal.App("crunchrelu-build-data")
data_volume = modal.Volume.from_name("crunchrelu-data", create_if_missing=True)

_base = modal.Image.debian_slim(python_version="3.12").env(
    {"PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8", "HF_HUB_DISABLE_TELEMETRY": "1"}
)

data_image = (
    _base.pip_install("numpy==2.5.4", "datasets==5.2.0", "tokenizers==0.23.3")
    .workdir(WORKDIR)
    .add_local_file(str(TOKENIZER_JSON), REMOTE_TOKENIZER)
    .add_local_dir(
        str(REPO_ROOT / "models"),
        f"{WORKDIR}/models",
        ignore=["__pycache__", "*.pyc"],
    )
)


def _run(cmd: list[str], *, cwd: str = WORKDIR) -> None:
    import subprocess

    print("[cmd] " + " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True, env=None)
    print("[cmd] exit 0", flush=True)


def _sha256_prefix(path: Path, nbytes: int) -> str:
    import hashlib

    h = hashlib.sha256()
    remaining = nbytes
    with path.open("rb") as f:
        while remaining > 0:
            chunk = f.read(min(1 << 20, remaining))
            if not chunk:
                break
            h.update(chunk)
            remaining -= len(chunk)
    return h.hexdigest()


@app.function(
    image=data_image,
    volumes={DATA_MOUNT: data_volume},
    cpu=8,
    memory=16384,
    timeout=6 * 3600,
)
def build_data() -> str:
    """Build the deterministic TinyStories BPE-8k token cache on Modal.

    The stream ends at the dataset's finite train split, so if fewer than the
    requested 500M tokens are available the manifest records the actual count.
    The first 100M tokens and the validation split are hash-checked against
    the archived 100M cache.
    """
    import sys

    out_dir = Path(DATA_500M)
    manifest_path = out_dir / "metadata.json"
    out_dir.mkdir(parents=True, exist_ok=True)

    if manifest_path.exists():
        print(f"Cache already exists: {manifest_path}", flush=True)
    else:
        # Start from an empty directory if a prior build was interrupted.
        for child in out_dir.iterdir():
            if child.is_file():
                child.unlink()
        _run(
            [
                sys.executable,
                "models/prepare_data.py",
                "--out-dir",
                str(out_dir),
                "--train-tokens",
                "500000000",
                "--val-tokens",
                "2000000",
                "--tokenizer-file",
                REMOTE_TOKENIZER,
                "--seed",
                "1337",
                "--buffer-size",
                "10000",
            ]
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    train_path = out_dir / manifest["train"]["file"]
    val_path = out_dir / manifest["validation"]["file"]
    checks = {
        "tokenizer_sha256": manifest["tokenizer"]["sha256"],
        "train_tokens": manifest["train"]["tokens"],
        "train_stories": manifest["train"]["stories"],
        "val_tokens": manifest["validation"]["tokens"],
        "train_file_bytes": train_path.stat().st_size,
        "val_file_bytes": val_path.stat().st_size,
    }
    print("MANIFEST SUMMARY:", json.dumps(checks, indent=2), flush=True)
    if manifest["tokenizer"]["sha256"] != KNOWN_TOKENIZER_SHA256:
        raise RuntimeError("Tokenizer hash does not match the archived tokenizer")
    if manifest["validation"]["sha256"] != KNOWN_VAL_SHA256:
        raise RuntimeError("Validation split hash does not match the archived cache")

    prefix_tokens = min(100_000_000, manifest["train"]["tokens"])
    prefix_sha = _sha256_prefix(train_path, prefix_tokens * 2)
    prefix_ok = prefix_tokens == 100_000_000 and prefix_sha == KNOWN_100M_TRAIN_SHA256
    report = {
        "checks": checks,
        "first_100m_tokens_checked": prefix_tokens,
        "first_100m_sha256": prefix_sha,
        "first_100m_matches_archived_100m_cache": prefix_ok,
        "requested_tokens": 500_000_000,
        "dataset_exhausted_before_request": manifest["train"]["tokens"] < 500_000_000,
    }
    (out_dir / "modal_build_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print("BUILD REPORT:", json.dumps(report, indent=2), flush=True)
    data_volume.commit()
    print(f"DATA_DIR={out_dir}", flush=True)
    return json.dumps(report)
