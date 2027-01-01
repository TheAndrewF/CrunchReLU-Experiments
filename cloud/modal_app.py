"""Modal deployment for Linux/Triton validation and a 500M-token test.

Usage (from the repository root, after ``modal setup``):

    modal run cloud/modal_app.py::probe
    modal run cloud/modal_app.py::build_data
    modal run cloud/modal_app.py::preflight
    modal run cloud/modal_app.py::train_500m --activation crunchrelu_v3 --seeds 1337
    modal run cloud/modal_app.py::train_500m --activation swiglu --seeds 1337,1338,1339

Data and outputs live in the Modal Volumes ``crunchrelu-data`` and
``crunchrelu-results``. Download new run directories into the local
append-only ``results/fused/`` tree with ``modal volume get``; never overwrite
an existing local run directory.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = REPO_ROOT.parent
TOKENIZER_JSON = WORKSPACE_ROOT / "data" / "tinystories_bpe8k" / "tokenizer.json"

WORKDIR = "/workspace"
DATA_MOUNT = "/data"
RESULTS_MOUNT = "/results"
RESULTS_FUSED = f"{RESULTS_MOUNT}/fused"
DATA_500M = f"{DATA_MOUNT}/tinystories_bpe8k_500m"
REMOTE_TOKENIZER = "/opt/crunchrelu/tokenizer.json"

# Match the archived 100M-token cache exactly for the reused tokenizer,
# validation split, and first 100M training tokens.
KNOWN_TOKENIZER_SHA256 = "60f122523e3c8c92275a5c452fc805af15c9b099e8bee61dbce2d387a5ae3bcf"
KNOWN_100M_TRAIN_SHA256 = "d199ba6110c42d9fb3ee7583c88794768c044c901c476fa018ee5639f12ec368"
KNOWN_VAL_SHA256 = "ce2336e21a83032052b4773d584fcbd6e5b752f89dc3d9038f95019bf7afa52a"

TRAIN_500M_LABEL = "llm_500m_21m_seed1337_modal_linux_v3"
SMOKE_1M_LABEL = "smoke_1m_21m_seed1337_modal_linux_v3"
SMOKE_1M_SWIGLU_LABEL = "smoke_1m_21m_seed1337_modal_linux_swiglu"

# Override with CRUNCHRELU_MODAL_GPU if the default L4 pool is queued.
MODAL_GPU = os.environ.get("CRUNCHRELU_MODAL_GPU", "L4")

app = modal.App("crunchrelu-modal")

data_volume = modal.Volume.from_name("crunchrelu-data", create_if_missing=True)
results_volume = modal.Volume.from_name("crunchrelu-results", create_if_missing=True)

_base = modal.Image.debian_slim(python_version="3.12").env(
    {"PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8", "HF_HUB_DISABLE_TELEMETRY": "1"}
)

# Verification/training image: exact torch build from the local environment.
# On Linux the torch nightly wheel pins its own matching Triton nightly
# (triton==3.7.0+git282c8251 for this torch build), so leave Triton as torch
# resolves it rather than forcing the Windows-installed 3.9.0 override.
train_image = (
    _base.apt_install("build-essential")
    .pip_install(
        "torch==2.12.0.dev20260408+cu128",
        index_url="https://download.pytorch.org/whl/nightly/cu128",
        extra_index_url="https://pypi.org/simple",
        pre=True,
    )
    .pip_install("numpy==2.5.4", "polycrunch==0.4.0", "ninja")
    .workdir(WORKDIR)
    .add_local_dir(
        str(REPO_ROOT / "activations"),
        f"{WORKDIR}/activations",
        ignore=["__pycache__", "*.pyc"],
    )
    .add_local_dir(
        str(REPO_ROOT / "models"),
        f"{WORKDIR}/models",
        ignore=["__pycache__", "*.pyc"],
    )
    .add_local_dir(
        str(REPO_ROOT / "benchmarks"),
        f"{WORKDIR}/benchmarks",
        ignore=["__pycache__", "*.pyc"],
    )
)

# Data image: CPU-only TinyStories -> BPE token cache builder.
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
    import sys

    print("[cmd] " + " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True, env=None)
    print(f"[cmd] exit 0 ({sys.executable})", flush=True)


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


def _run_dirs() -> set[str]:
    root = Path(RESULTS_FUSED)
    if not root.exists():
        return set()
    return {p.name for p in root.iterdir() if p.is_dir()}


def _write_modal_environment(run_dir: Path, extra: dict) -> None:
    import os
    import platform
    import socket

    import torch
    import triton

    record = {
        "modal": True,
        "modal_version": modal.__version__,
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "triton": getattr(triton, "__version__", None),
        "gpu": None,
        "compute_capability": None,
        "vram_gb": None,
        "env": {
            k: os.environ.get(k)
            for k in ("MODAL_TASK_ID", "MODAL_ENVIRONMENT", "MODAL_REGION")
            if os.environ.get(k)
        },
        **extra,
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        record["gpu"] = props.name
        record["compute_capability"] = list(torch.cuda.get_device_capability(0))
        record["vram_gb"] = round(props.total_memory / 1024**3, 2)
    (run_dir / "modal_environment.json").write_text(
        json.dumps(record, indent=2), encoding="utf-8"
    )
    print(json.dumps(record, indent=2), flush=True)


@app.function(image=train_image, gpu=MODAL_GPU, timeout=900)
def probe() -> str:
    """Cheap image/GPU smoke check: build the training image and import kernels."""
    import subprocess
    import sys

    import torch
    import triton

    print("python:", sys.version)
    print("torch:", torch.__version__, "cuda:", torch.version.cuda)
    print("triton:", triton.__version__)
    print("cuda available:", torch.cuda.is_available())
    print("gpu:", torch.cuda.get_device_name(0))
    print("capability:", torch.cuda.get_device_capability(0))
    x = torch.randn(512, 512, device="cuda", dtype=torch.bfloat16)
    y = torch.nn.functional.gelu(x)
    print("bf16 gelu finite:", bool(torch.isfinite(y).all().item()))
    from activations import crunchrelu_variants_cuda as cuda_mod

    print("fused kernels available:", cuda_mod.is_available())
    return json.dumps(
        {
            "torch": torch.__version__,
            "triton": triton.__version__,
            "gpu": torch.cuda.get_device_name(0),
            "capability": list(torch.cuda.get_device_capability(0)),
        }
    )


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
    import os
    import shutil
    import sys

    out_dir = Path(DATA_500M)
    manifest_path = out_dir / "metadata.json"
    out_dir.mkdir(parents=True, exist_ok=True)

    if manifest_path.exists():
        print(f"Cache already exists: {manifest_path}", flush=True)
    else:
        # Remove any partial/incomplete cache directory from an interrupted build.
        shutil.rmtree(out_dir, ignore_errors=True)
        out_dir.mkdir(parents=True, exist_ok=True)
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


@app.function(
    image=train_image,
    gpu=MODAL_GPU,
    timeout=4 * 3600,
    volumes={DATA_MOUNT: data_volume, RESULTS_MOUNT: results_volume},
)
def preflight() -> str:
    """Run the V2/V3 verification gate on Linux, then 1M-token V3 and SwiGLU smoke runs."""
    import sys

    Path(RESULTS_FUSED).mkdir(parents=True, exist_ok=True)
    before = _run_dirs()
    meta = {}
    for target, name in (
        ("activations.crunchrelu_variants:CrunchReLUV2", "CrunchReLUV2"),
        ("activations.crunchrelu_variants:CrunchReLUV3", "CrunchReLUV3"),
    ):
        _run(
            [
                sys.executable,
                "benchmarks/verify_activation.py",
                "--target",
                target,
                "--name",
                name,
                "--results-dir",
                RESULTS_FUSED,
            ]
        )
    verify_dirs = sorted(_run_dirs() - before)

    # Short training smoke tests on the 500M cache (first 1M tokens sampled).
    smokes = (
        ("crunchrelu_v3", SMOKE_1M_LABEL),
        ("swiglu", SMOKE_1M_SWIGLU_LABEL),
    )
    smoke_dirs: list[str] = []
    for activation, label in smokes:
        smoke_before = _run_dirs()
        _run(
            [
                sys.executable,
                "models/train_llm.py",
                "--results-dir",
                RESULTS_FUSED,
                "--data-dir",
                DATA_500M,
                "--activations",
                activation,
                "--seeds",
                "1337",
                "--max-tokens",
                "1000000",
                "--n-layer",
                "10",
                "--n-head",
                "6",
                "--n-embd",
                "384",
                "--d-ff",
                "1536",
                "--warmup-steps",
                "500",
                "--eval-interval",
                "500",
                "--log-interval",
                "250",
                "--run-label",
                label,
            ]
        )
        produced = sorted(_run_dirs() - smoke_before)
        for name in produced:
            _write_modal_environment(
                Path(RESULTS_FUSED) / name,
                {
                    "command": f"preflight: 1M-token {activation} smoke run",
                    "verify_dirs": verify_dirs,
                },
            )
        smoke_dirs.extend(produced)
        results_volume.commit()
    meta["verify_dirs"] = verify_dirs
    meta["smoke_dirs"] = smoke_dirs
    print("PREFLIGHT RESULT:", json.dumps(meta, indent=2), flush=True)
    return json.dumps(meta)


@app.function(
    image=train_image,
    gpu=MODAL_GPU,
    timeout=6 * 3600,
    volumes={DATA_MOUNT: data_volume, RESULTS_MOUNT: results_volume},
)
def train_500m(
    activation: str = "crunchrelu_v3",
    seeds: str = "1337",
    run_label: str = "",
) -> str:
    """Run matched 500M-token test(s) for one activation on a Modal L4.

    Pass e.g. ``--activation swiglu --seeds 1337,1338,1339`` to run a
    3-seed matched baseline on the shared 500M cache.
    """
    import sys

    seed_list = [int(s.strip()) for s in seeds.split(",") if s.strip()]
    if not seed_list:
        raise ValueError("seeds must contain at least one integer")
    if not run_label:
        seed_tag = (
            f"seed{seed_list[0]}"
            if len(seed_list) == 1
            else f"{len(seed_list)}seed"
        )
        run_label = (
            TRAIN_500M_LABEL
            if activation == "crunchrelu_v3" and seed_list == [1337]
            else f"llm_500m_21m_{seed_tag}_modal_linux_{activation}"
        )
    manifest_path = Path(DATA_500M) / "metadata.json"
    if not manifest_path.exists():
        raise RuntimeError(
            f"Data cache missing: {manifest_path}. Run build_data first."
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    print(
        "DATA: train_tokens=%d val_tokens=%d vocab=%d"
        % (
            manifest["train"]["tokens"],
            manifest["validation"]["tokens"],
            manifest["tokenizer"]["vocab_size"],
        ),
        flush=True,
    )
    Path(RESULTS_FUSED).mkdir(parents=True, exist_ok=True)
    before = _run_dirs()
    cmd = [
        sys.executable,
        "models/train_llm.py",
        "--results-dir",
        RESULTS_FUSED,
        "--data-dir",
        DATA_500M,
        "--activations",
        activation,
        "--seeds",
        *[str(s) for s in seed_list],
        "--max-tokens",
        "500000000",
        "--n-layer",
        "10",
        "--n-head",
        "6",
        "--n-embd",
        "384",
        "--d-ff",
        "1536",
        "--warmup-steps",
        "500",
        "--eval-interval",
        "500",
        "--log-interval",
        "250",
        "--run-label",
        run_label,
    ]
    _run(cmd)
    new_dirs = sorted(_run_dirs() - before)
    for name in new_dirs:
        _write_modal_environment(
            Path(RESULTS_FUSED) / name,
            {
                "command": (
                    f"models/train_llm.py --activations {activation} "
                    f"--seeds {','.join(str(s) for s in seed_list)} "
                    "--max-tokens 500000000 --n-layer 10 --n-head 6 --n-embd 384 "
                    "--d-ff 1536 --warmup-steps 500 --eval-interval 500 "
                    "--log-interval 250"
                ),
                "data": {
                    "train_tokens": manifest["train"]["tokens"],
                    "train_stories": manifest["train"]["stories"],
                    "validation_tokens": manifest["validation"]["tokens"],
                    "train_sha256": manifest["train"]["sha256"],
                    "note": (
                        "TinyStories train split is exhausted at this token count; "
                        "the harness samples random chunks with replacement, so "
                        "500M requested training tokens includes repeated chunks."
                        if manifest["train"]["tokens"] < 500_000_000
                        else "Requested token count fits within unique tokens."
                    ),
                },
            },
        )
    results_volume.commit()
    print("TRAIN RESULT DIRS:", json.dumps(new_dirs), flush=True)
    result = {"run_dirs": new_dirs}
    print("TRAIN RESULT:", json.dumps(result, indent=2), flush=True)
    return json.dumps(result)
