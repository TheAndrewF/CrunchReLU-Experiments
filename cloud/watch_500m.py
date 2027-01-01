#!/usr/bin/env python3
"""Wait for the five 500M-token Modal apps to stop, then list new run dirs.

The local ``modal run`` clients may time out or be killed while the remote
functions keep running. This script polls ``modal app list --json`` and exits
once every tracked app has stopped, which happens after the function has
committed its run directories to the results volume.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone

APPS = {
    "ap-qxTMwGAkXlEhyv7e4houGH": "gelu",
    "ap-odddMdMaxHYmLvAZwu18yl": "crunchrelu_v2",
    "ap-Nti0WDWJYM0JA3HLApcZNB": "relu2",
    "ap-H1mT969c2upK32lWJrWtWW": "swiglu",
    "ap-diaJd29KX5e32kFDfFodFW": "crunchrelu_v3",
}
POLL_SECONDS = 60


def _modal(*args: str) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    return subprocess.run(
        ["modal", *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
    )


def main() -> int:
    started = time.time()
    while True:
        proc = _modal("app", "list", "--json")
        apps = {}
        if proc.returncode == 0:
            try:
                for item in json.loads(proc.stdout):
                    apps[item.get("app_id")] = item
            except json.JSONDecodeError as exc:
                print(f"[watch] could not parse app list: {exc}", flush=True)
        else:
            print(f"[watch] app list failed: {proc.stderr[-400:]}", flush=True)
        now = datetime.now(timezone.utc).strftime("%H:%M:%S")
        statuses = {}
        for app_id, name in APPS.items():
            item = apps.get(app_id, {})
            statuses[name] = f"{item.get('state', '?')}/{item.get('tasks', '?')}"
        done = all(
            apps.get(app_id, {}).get("state") == "stopped"
            or apps.get(app_id, {}).get("tasks") == "0"
            for app_id in APPS
        )
        print(f"[watch {now}Z +{int(time.time()-started)}s] {statuses}", flush=True)
        if done:
            break
        time.sleep(POLL_SECONDS)

    ls = _modal("volume", "ls", "crunchrelu-results", "/fused")
    print("[watch] /fused listing after completion:", flush=True)
    print(ls.stdout, flush=True)
    if ls.stderr.strip():
        print(ls.stderr, flush=True)
    return 0 if ls.returncode == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
