#!/usr/bin/env python3
"""Launch the five matched 500M-token Modal runs with ``modal run --detach``.

Each activation runs seeds 1337-1339 sequentially inside one L40S container.
``--detach`` keeps the remote app alive if the local client exits or is killed.
Launches are staggered to stay under Modal's app-create rate limit.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ACTIVATIONS = ["gelu", "relu2", "swiglu", "crunchrelu_v2", "crunchrelu_v3"]
SEEDS = "1337,1338,1339"
STAGGER_SECONDS = 15


def main() -> int:
    env = os.environ.copy()
    env.setdefault("CRUNCHRELU_MODAL_GPU", "L40S")
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    log_dir = ROOT / "cloud"
    procs: dict[str, tuple[subprocess.Popen, object]] = {}
    for i, act in enumerate(ACTIVATIONS):
        if i:
            time.sleep(STAGGER_SECONDS)
        log_path = log_dir / f"500m_{act}_detached.log"
        handle = log_path.open("w", encoding="utf-8")
        cmd = [
            "modal",
            "run",
            "--detach",
            "cloud/modal_app.py::train_500m",
            "--activation",
            act,
            "--seeds",
            SEEDS,
        ]
        print(f"[suite] launching detached {act}: {' '.join(cmd)}", flush=True)
        procs[act] = (
            subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT),
            handle,
        )
    status = {}
    for act, (proc, handle) in procs.items():
        code = proc.wait()
        handle.close()
        status[act] = code
        print(f"[suite] local client for {act} exited with code {code}", flush=True)
    print(f"[suite] launch status: {status}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
