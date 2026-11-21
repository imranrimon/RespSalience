"""Serial, resume-safe, RAM-guarded job runner for the clean-outer v2 rerun.

Launch DETACHED (WMI Win32_Process.Create) so it survives the Claude session, e.g. from PowerShell:
    Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
      CommandLine = '"C:\\Users\\rimon\\anaconda3\\envs\\resp_env\\python.exe" "scripts\\rerun_v2\\rv2_runner.py" --stages outer_extractors,gate_outer'
      CurrentDirectory = 'G:\\Respiratory Project' }

Rules (handoff section 8 + this machine's constraints):
  * strictly one job at a time (two concurrent jobs have hung this PC);
  * before each job wait until free host RAM >= --min-free-ram-gb (and, optionally, until the given
    PIDs -- e.g. another training job -- have exited);
  * a non-zero exit stops the runner (fail-fast); a job's own DONE records make re-runs resume;
  * create outputs/rerun_cleanouter_v2/logs/STOP to halt cleanly before the next job.
Status: outputs/rerun_cleanouter_v2/logs/RUNNER_STATUS.json (rewritten after every job).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rv2_common as C  # noqa: E402

LOGS = C.OUT / "logs"
STATUS = LOGS / "RUNNER_STATUS.json"
STOPFILE = LOGS / "STOP"


def stage_jobs(stage: str):
    S = str(HERE)
    if stage == "smoke":    # 1-epoch, 3-child GPU mechanics test of the full fit->verify->extract->provenance path
        root = Path(os.environ.get("TEMP", str(Path.home()))) / f"rv2_smoke_{time.strftime('%Y%m%d-%H%M%S')}"
        return [("smoke_extractor", [C.PY, f"{S}/rv2_extractor.py", "--outer", 0, "--smoke-root", root])]
    if stage == "outer_extractors":
        return [(f"extractor_outer{k}", [C.PY, f"{S}/rv2_extractor.py", "--outer", k]) for k in range(C.N_FOLDS)]
    if stage == "gate_outer":
        return [("gate_outer", [C.PY, f"{S}/rv2_signal_gate.py", "--scope", "outer"])]
    if stage == "outer_models":
        return [("salience_primary", [C.PY, f"{S}/rv2_train_salience.py", "--role", "primary"]),
                ("salience_repeat", [C.PY, f"{S}/rv2_train_salience.py", "--role", "repeat"]),
                ("salience_matched85", [C.PY, f"{S}/rv2_train_salience.py", "--role", "matched85"]),
                ("prism_clean", [C.PY, f"{S}/rv2_prism.py"])]
    if stage == "inner_extractors":
        return [(f"extractor_outer{k}_inner{j}", [C.PY, f"{S}/rv2_extractor.py", "--outer", k, "--inner", j])
                for k in range(C.N_FOLDS) for j in range(C.N_INNER)]
    if stage == "gate_inner":
        return [("gate_inner", [C.PY, f"{S}/rv2_signal_gate.py", "--scope", "inner"])]
    if stage == "inner_models":
        return [("salience_inner", [C.PY, f"{S}/rv2_train_salience.py", "--role", "inner"])]
    C.stop(f"unknown stage {stage}")


def proc_identity(pid: int):
    """(pid, create_time) so a recycled PID is never mistaken for the job we are waiting on."""
    import psutil
    try:
        return pid, psutil.Process(pid).create_time()
    except psutil.Error:
        return pid, None


def pid_alive(ident) -> bool:
    import psutil
    pid, ctime = ident
    if ctime is None:
        return False
    try:
        return psutil.Process(pid).create_time() == ctime
    except psutil.Error:
        return False


def write_status(st: dict) -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    tmp = STATUS.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, indent=2), encoding="utf-8")
    os.replace(tmp, STATUS)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", required=True, help="comma list, run in order")
    ap.add_argument("--min-free-ram-gb", type=float, default=4.0)
    ap.add_argument("--wait-pids", default="", help="comma list of PIDs that must exit before the first job")
    ap.add_argument("--max-wait-hours", type=float, default=96.0)
    a = ap.parse_args()
    LOGS.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    # A WMI-launched process has no console: keep the runner's own output (incl. any traceback) on disk.
    console = open(LOGS / f"runner_console_{stamp}.log", "a", encoding="utf-8", buffering=1)
    sys.stdout = sys.stderr = console
    print(f"runner pid={os.getpid()} args={vars(a)} git={C.git_info()['commit']}", flush=True)
    st = {"runner_pid": os.getpid(), "started": C.now_utc(), "stages": a.stages, "state": "starting",
          "jobs": [], "min_free_ram_gb": a.min_free_ram_gb}
    write_status(st)
    waits = [proc_identity(int(x)) for x in a.wait_pids.split(",") if x.strip()]
    st["wait_pids"] = [{"pid": p, "create_time": c} for p, c in waits]
    t_wait = time.time()
    while waits and any(pid_alive(w) for w in waits):
        st["state"] = f"waiting for PIDs {[w[0] for w in waits if pid_alive(w)]} to exit"; write_status(st)
        if STOPFILE.exists() or time.time() - t_wait > a.max_wait_hours * 3600:
            st["state"] = "stopped while waiting"; write_status(st); return 3
        time.sleep(120)
    for stage in [s.strip() for s in a.stages.split(",") if s.strip()]:
        for name, cmd in stage_jobs(stage):
            t_wait = time.time()
            while C.free_ram_gb() < a.min_free_ram_gb:
                st["state"] = f"waiting for RAM before {name} (free {C.free_ram_gb():.1f} GB)"; write_status(st)
                if STOPFILE.exists() or time.time() - t_wait > a.max_wait_hours * 3600:
                    st["state"] = f"stopped waiting for RAM before {name}"; write_status(st); return 3
                time.sleep(60)
            if STOPFILE.exists():
                st["state"] = f"STOP file present; halted before {name}"; write_status(st); return 3
            log = LOGS / f"{stamp}_{name}.log"
            job = {"name": name, "stage": stage, "cmd": " ".join(map(str, cmd)), "log": str(log),
                   "start": C.now_utc(), "free_ram_gb_at_start": round(C.free_ram_gb(), 2)}
            st["jobs"].append(job); st["state"] = f"running {name}"; write_status(st)
            t0 = time.time()
            with open(log, "w", encoding="utf-8") as f:
                p = subprocess.run([str(c) for c in cmd], cwd=str(C.ROOT), stdout=f, stderr=subprocess.STDOUT,
                                   stdin=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                                   env=dict(os.environ, PYTHONUNBUFFERED="1"))
            job.update({"end": C.now_utc(), "exit": p.returncode, "minutes": round((time.time() - t0) / 60, 1)})
            write_status(st)
            if p.returncode != 0:
                st["state"] = f"FAILED at {name} (exit {p.returncode}); runner stopped"; write_status(st)
                return p.returncode
    st["state"] = "all requested stages complete"; st["finished"] = C.now_utc(); write_status(st)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
