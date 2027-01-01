#!/usr/bin/env python3
"""Launch additional matched 500M-token seeds on Modal L40S.

This adds seeds 1340-1343 for the four competitive activations (GELU, ReLU^2,
SwiGLU, and CrunchReLU V3), bringing each to seven seeds total. V2 is omitted
because its 500M deficit is already clear. Each detached app runs its four
seeds sequentially inside one L40S container.
"""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ACTIVATIONS = ["gelu", "relu2", "swiglu", "crunchrelu_v3"]
SEEDS = "1340,1341,1342,1343"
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
        log_path = log_dir / f"500m_extra_{act}_detached.log"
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
        print(f"[extra-suite] launching detached {act}: {' '.join(cmd)}", flush=True)
        procs[act] = (
            subprocess.Popen(
                cmd,
                cwd=ROOT,
                env=env,
                stdout=handle,
                stderr=subprocess.STDOUT,
            ),
            handle,
        )
    status = {}
    for act, (proc, handle) in procs.items():
        code = proc.wait()
        handle.close()
        status[act] = code
        print(f"[extra-suite] local client for {act} exited with code {code}", flush=True)
    print(f"[extra-suite] launch status: {status}", flush=True)
    return 0 if all(code == 0 for code in status.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
