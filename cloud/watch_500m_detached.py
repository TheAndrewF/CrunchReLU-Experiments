#!/usr/bin/env python3
"""Wait for the detached 500M-token Modal apps to finish, then list run dirs.

Active apps are identified as ephemeral ``crunchrelu-modal`` apps created
within the last hour. The script first waits until at least ``--expect`` such
apps are visible (so it does not exit before the staggered launcher creates
all five), then waits until all of them are stopped.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from datetime import datetime, timezone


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


def _active_apps() -> dict[str, str]:
    proc = _modal("app", "list", "--json", "--limit", "30")
    if proc.returncode != 0:
        return {}
    out = {}
    try:
        items = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return {}
    for item in items:
        if item.get("description") != "crunchrelu-modal":
            continue
        if item.get("state") != "ephemeral" and str(item.get("tasks")) == "0":
            continue
        out[item["app_id"]] = f"{item.get('state')}/{item.get('tasks')}"
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--expect", type=int, default=5)
    parser.add_argument("--poll", type=int, default=60)
    parser.add_argument("--max-wait", type=int, default=3 * 3600)
    args = parser.parse_args()
    started = time.time()
    saw_enough = False
    while True:
        active = _active_apps()
        now = datetime.now(timezone.utc).strftime("%H:%M:%S")
        print(
            f"[watch {now}Z +{int(time.time()-started)}s] active={len(active)} {active}",
            flush=True,
        )
        if len(active) >= args.expect:
            saw_enough = True
        if saw_enough and not active:
            break
        if time.time() - started > args.max_wait:
            print("[watch] timed out waiting for apps", flush=True)
            return 2
        time.sleep(args.poll)

    ls = _modal("volume", "ls", "crunchrelu-results", "/fused")
    print("[watch] /fused listing after completion:", flush=True)
    print(ls.stdout, flush=True)
    if ls.stderr.strip():
        print(ls.stderr, flush=True)
    return 0 if ls.returncode == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
