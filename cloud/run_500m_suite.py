#!/usr/bin/env python3
"""Launch matched 500M-token Modal runs for several activations in parallel.

Each activation runs its three seeds sequentially inside one L40S container.
Results are written to the Modal volume under /results/fused with unique
timestamped run directories; download them locally afterwards.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ACTIVATIONS = ["gelu", "relu2", "swiglu", "crunchrelu_v2", "crunchrelu_v3"]
SEEDS = "1337,1338,1339"


def main() -> int:
    env = os.environ.copy()
    env.setdefault("CRUNCHRELU_MODAL_GPU", "L40S")
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    log_dir = ROOT / "cloud"
    procs: dict[str, subprocess.Popen] = {}
    handles = {}
    started = time.time()
    for act in ACTIVATIONS:
        log_path = log_dir / f"500m_{act}.log"
        handle = log_path.open("w", encoding="utf-8")
        handles[act] = handle
        cmd = [
            "modal",
            "run",
            "cloud/modal_app.py::train_500m",
            "--activation",
            act,
            "--seeds",
            SEEDS,
        ]
        print(f"[suite] launching {act}: {' '.join(cmd)}", flush=True)
        procs[act] = subprocess.Popen(
            cmd, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT
        )

    status: dict[str, dict] = {}
    for act, proc in procs.items():
        code = proc.wait()
        handles[act].close()
        status[act] = {"exit_code": code, "log": f"cloud/500m_{act}.log"}
        print(f"[suite] {act} finished with exit code {code}", flush=True)
    elapsed = time.time() - started
    report = {
        "activations": ACTIVATIONS,
        "seeds": SEEDS,
        "gpu": env.get("CRUNCHRELU_MODAL_GPU"),
        "elapsed_s": elapsed,
        "status": status,
    }
    (log_dir / "500m_suite_status.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2), flush=True)
    return 0 if all(v["exit_code"] == 0 for v in status.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
