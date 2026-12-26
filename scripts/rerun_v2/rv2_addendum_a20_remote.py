"""Addendum A20 on a shared Linux GPU server (amendment to deviation D34; no computation changes).

scripts/rerun_v2/rv2_addendum_a20.py (frozen, commit 5821644) is imported and run UNCHANGED: every stage subprocess
is that file's own `_stage` / `_frozen` entry point, and its gate records keep its checksum. Only the two
driver-side guards written for the local Windows workstation are replaced in this process:
  * host RAM: rv2_common.free_ram_gb (Windows API) -> psutil available memory, same thresholds;
  * start gate: A20.wait_to_start waited until NO other compute process used the GPU (rv2_runner.foreign_gpu_work).
    A shared server always runs other users' jobs, so the gate becomes: no STOP file, free host RAM >= the frozen
    2.5 GB, and >= MIN_GPU_FREE_GB free memory on the GPU this process is pinned to (CUDA_VISIBLE_DEVICES).
Several drivers may run in parallel on disjoint seed/fold subsets; each machine passes the frozen gate (G1-G3)
first, and each driver writes a record of its environment.

    CUDA_VISIBLE_DEVICES=1 python scripts/rerun_v2/rv2_addendum_a20_remote.py gate
    CUDA_VISIBLE_DEVICES=1 python scripts/rerun_v2/rv2_addendum_a20_remote.py fit --seeds 43 --folds 0,1,2,3,4
"""
from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import psutil                    # noqa: E402
import rv2_common as C           # noqa: E402
import rv2_addendum_a20 as A20   # noqa: E402  (frozen; run unchanged)

MIN_GPU_FREE_GB = 4.0


def free_ram_gb() -> float:
    return psutil.virtual_memory().available / 1024 ** 3


def pinned_gpu() -> str:
    dev = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not dev or "," in dev:
        C.stop("A20 remote: pin each driver to exactly one GPU with CUDA_VISIBLE_DEVICES")
    return dev


def gpu_free_gb() -> float:
    dev = pinned_gpu()
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,memory.free", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, timeout=60)
    if out.returncode != 0:
        return -1.0                                   # unknown GPU state counts as busy
    for line in out.stdout.splitlines():
        idx, uuid, free = (x.strip() for x in line.split(","))
        if dev in (idx, uuid):
            return float(free) / 1024
    C.stop(f"A20 remote: GPU {dev} not found by nvidia-smi")


def wait_to_start(ad: Path, ctx: str, log) -> None:
    t0, last = time.time(), ""
    while True:
        if (ad / "STOP").exists():
            C.stop(f"A20: STOP file present; halted before {ctx}")
        g, ram = gpu_free_gb(), free_ram_gb()
        if g >= MIN_GPU_FREE_GB and ram >= A20.MIN_FREE_RAM_START:
            return
        msg = f"waiting before {ctx}: GPU {pinned_gpu()} free {g:.1f} GB (need {MIN_GPU_FREE_GB}), host RAM {ram:.1f} GB"
        if msg != last:
            log(msg); last = msg
        if time.time() - t0 > A20.MAX_WAIT_H * 3600:
            C.stop(f"A20: waited {A20.MAX_WAIT_H} h before {ctx}")
        time.sleep(60)


def record(part: str) -> None:
    d = A20.adir(C.OUT) / "remote"
    d.mkdir(parents=True, exist_ok=True)
    rec = {"part": part, "argv": sys.argv[1:], "host": A20.host(), "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
           "python": sys.version.split()[0], "platform": platform.platform(), "started_utc": C.now_utc(),
           "wrapper_sha256": C.sha256_file(Path(__file__)), "a20_script_sha256": C.sha256_file(Path(A20.__file__)),
           "addendum_sha256": C.sha256_file(A20.ADDENDUM), "git": C.git_info(), "pid": os.getpid()}
    C.write_new_json(d / f"{part}_{A20.host()}_gpu{rec['cuda_visible_devices']}_{time.strftime('%Y%m%d-%H%M%S')}_{os.getpid()}.json", rec)


def main() -> int:
    if len(sys.argv) < 2 or sys.argv[1] not in ("gate", "fit"):
        C.stop("A20 remote: use `gate` or `fit` (check and analyze run on the workstation)")
    pinned_gpu()
    C.free_ram_gb = free_ram_gb               # module attribute: A20.run_watched looks it up at call time
    A20.wait_to_start = wait_to_start         # module global: A20.run_fits looks it up at call time
    record(sys.argv[1])
    return A20.main()


if __name__ == "__main__":
    raise SystemExit(main())
