"""Serial, resume-safe, RAM- and GPU-guarded job runner for the clean-outer v2 rerun.

Launch DETACHED (WMI Win32_Process.Create) so it survives the Claude session, e.g. from PowerShell:
    Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
      CommandLine = '"C:\\Users\\rimon\\anaconda3\\envs\\resp_env\\python.exe" "scripts\\rerun_v2\\rv2_runner.py" --stages outer_extractors,gate_outer'
      CurrentDirectory = 'G:\\Respiratory Project' }

Rules (handoff section 8 + this machine's constraints):
  * strictly one job at a time (two concurrent jobs have hung this PC);
  * before each job wait until
      (a) no FOREIGN pure-compute GPU process (nvidia-smi type "C", i.e. another training job; desktop
          "C+G" apps are ignored) and no process whose command line matches --wait-cmdline has been seen
          for --gpu-quiet-minutes,
      (b) the --wait-pids have exited (first job only), and
      (c) free host RAM >= --min-free-ram-gb.
    Waiting on fixed PIDs alone failed on 2026-11-20: the other job's launcher started a new run under new
    PIDs as the old ones exited, the first extractor fit shared the GPU and ran out of GPU memory;
  * foreign GPU work that appears DURING a job is recorded in the status file (nothing is killed);
  * a non-zero exit stops the runner (fail-fast); a job's own DONE records make re-runs resume;
  * create outputs/rerun_cleanouter_v2/logs/STOP to halt cleanly before the next job.
Status: outputs/rerun_cleanouter_v2/logs/RUNNER_STATUS.json (rewritten while waiting and after every job).
"""
from __future__ import annotations

import argparse
import json
import os
import re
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
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
# one row of nvidia-smi's process table: | GPU GI CI PID TYPE NAME MEMORY |
NVSMI_ROW = re.compile(r"^\|\s+\d+\s+\S+\s+\S+\s+(\d+)\s+(C\+G|C|G)\s+(.*?)\s+\S+\s*\|$")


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
    if stage in ("addendum_models", "addendum_reghead", "addendum_prism_seeds"):
        # analysis_protocol_addendum_A1.yaml: A1.5 regression head (minutes), A1.6 PRISM seeds (~12.5 h).
        # addendum_models = both; the step driver (rv2_steps.py) runs the two as separate steps.
        reg = [("reghead", [C.PY, f"{S}/rv2_train_reghead.py"])]
        seeds = [(f"prism_seed{s}", [C.PY, f"{S}/rv2_prism.py", "--seed", s]) for s in (43, 44, 45, 46, 47)]
        return {"addendum_models": reg + seeds, "addendum_reghead": reg, "addendum_prism_seeds": seeds}[stage]
    if stage == "motion_index":        # analysis_protocol_addendum_A2.yaml A2.2: label-free motion features (CPU, I/O)
        return [("motion_index", [C.PY, f"{S}/rv2_motion_index.py"])]
    if stage == "loso_extractors":     # analysis_protocol_addendum_A3.yaml: leave-one-site-out extractors
        return [(f"extractor_loso_{s}", [C.PY, f"{S}/rv2_extractor_loso.py", "--site", s]) for s in ("CC", "ICMH", "UHC")]
    if stage == "gate_loso":
        return [("gate_loso", [C.PY, f"{S}/rv2_signal_gate_loso.py"])]
    if stage == "loso_models":
        return [("salience_loso", [C.PY, f"{S}/rv2_train_loso.py"]), ("prism_loso", [C.PY, f"{S}/rv2_prism_loso.py"])]
    if stage == "pretrain_models":     # analysis_protocol_addendum_A4.yaml: NCHSDB windows -> pretraining -> 30 fine-tunes
        return [("nchsdb_windows", [C.PY, f"{S}/rv2_nchsdb_windows.py"]),
                ("pretrain_nchsdb", [C.PY, f"{S}/rv2_pretrain_nchsdb.py"]),
                ("salience_pretrained", [C.PY, f"{S}/rv2_train_pretrained.py"])]
    if stage == "inner_extractors":
        return [(f"extractor_outer{k}_inner{j}", [C.PY, f"{S}/rv2_extractor.py", "--outer", k, "--inner", j])
                for k in range(C.N_FOLDS) for j in range(C.N_INNER)]
    if stage == "gate_inner":
        return [("gate_inner", [C.PY, f"{S}/rv2_signal_gate.py", "--scope", "inner"])]
    if stage == "inner_models":
        return [("salience_inner", [C.PY, f"{S}/rv2_train_salience.py", "--role", "inner"])]
    if stage == "a7_inner":            # analysis_protocol_addendum_A7.yaml: 8 configurations x 20 inner folds x 6 seeds
        return [(f"a7_inner_cfg{c}", [C.PY, f"{S}/rv2_train_a7.py", "--role", "inner", "--config", c])
                for c in (f"{i:03b}" for i in range(8))]
    if stage == "a7_outer":            # the configuration A7 selected on the inner folds (or nothing)
        return [("a7_outer", [C.PY, f"{S}/rv2_train_a7.py", "--role", "outer", "--config", "auto"])]
    if stage == "a9_swarm":            # analysis_protocol_addendum_A9.yaml: per outer fold, 4 inner scopes x (1 check + 56 mixes)
        return [(f"a9_swarm_outer{k}", [C.PY, f"{S}/rv2_train_a9.py", "--outer", k]) for k in range(C.N_FOLDS)]
    if stage == "a10_logo":            # analysis_protocol_addendum_A10.yaml: per outer fold, 4 inner scopes x 8 conditions x 9 seeds
        return [(f"a10_logo_outer{k}", [C.PY, f"{S}/rv2_train_a10.py", "--outer", k]) for k in range(C.N_FOLDS)]
    if stage == "a8_air_extract":      # analysis_protocol_addendum_A8.yaml: AIR-125/AIR-400 flow once per clip, 5 extractors
        return [("a8_air_extract", [C.PY, f"{S}/rv2_external_air.py", "extract"])]
    if stage == "a8r_air_recover":     # analysis_protocol_addendum_A8R.yaml: A8's length failures + one block-aligned chunk
        return [("a8r_air_recover", [C.PY, f"{S}/rv2_external_air_recover.py", "extract"])]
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


def own_pids() -> set:
    """The runner and every descendant (its jobs and their workers) -- never counted as foreign."""
    import psutil
    me = psutil.Process(os.getpid())
    try:
        return {me.pid} | {c.pid for c in me.children(recursive=True)}
    except psutil.Error:
        return {me.pid}


def foreign_gpu_work(patterns) -> list:
    """Foreign pure-compute GPU processes plus processes whose command line contains a --wait-cmdline
    pattern.  An nvidia-smi failure counts as busy (conservative: never start on an unknown GPU state)."""
    import psutil
    mine = own_pids()
    found = []
    try:
        out = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=60, creationflags=NO_WINDOW)
        if out.returncode != 0:
            found.append(f"nvidia-smi exit {out.returncode}")
        else:
            for line in out.stdout.splitlines():
                m = NVSMI_ROW.match(line)
                if m and m.group(2) == "C" and int(m.group(1)) not in mine:
                    found.append(f"GPU compute pid {m.group(1)} {m.group(3)}")
    except (OSError, subprocess.SubprocessError) as e:
        found.append(f"nvidia-smi failed: {e!r}")
    if patterns:
        for p in psutil.process_iter(["pid", "cmdline"]):
            try:
                if p.info["pid"] in mine:
                    continue
                cmd = " ".join(p.info["cmdline"] or [])
            except (psutil.Error, TypeError):
                continue
            if any(pat in cmd for pat in patterns):
                found.append(f"cmdline pid {p.info['pid']} {cmd[:120]}")
    return found


def write_status(st: dict) -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    tmp = STATUS.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, indent=2), encoding="utf-8")
    os.replace(tmp, STATUS)


def gate(st: dict, name: str, a, patterns, last_seen: float):
    """Block until the GPU has been free of foreign work for the quiet window and RAM suffices.
    Returns the updated last-seen time, or None when halted (STOP file or max wait)."""
    t_wait = time.time()
    while True:
        busy = foreign_gpu_work(patterns)
        now = time.time()
        if busy:
            last_seen = now
        quiet = (now - last_seen) / 60
        ram = C.free_ram_gb()
        if not busy and quiet >= a.gpu_quiet_minutes and ram >= a.min_free_ram_gb and not STOPFILE.exists():
            return last_seen
        if STOPFILE.exists():
            st["state"] = f"STOP file present; halted before {name}"; write_status(st); return None
        if busy:
            st["state"] = f"waiting before {name}: other GPU work ({'; '.join(busy[:3])})"
        elif quiet < a.gpu_quiet_minutes:
            st["state"] = f"waiting before {name}: GPU quiet {quiet:.0f} of {a.gpu_quiet_minutes:.0f} min"
        else:
            st["state"] = f"waiting before {name}: free RAM {ram:.1f} GB < {a.min_free_ram_gb} GB"
        st["last_check"] = C.now_utc(); write_status(st)
        if now - t_wait > a.max_wait_hours * 3600:
            st["state"] = f"stopped: waited {a.max_wait_hours} h before {name}"; write_status(st); return None
        time.sleep(60)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", required=True, help="comma list, run in order")
    ap.add_argument("--min-free-ram-gb", type=float, default=4.0)
    ap.add_argument("--gpu-quiet-minutes", type=float, default=15.0,
                    help="foreign GPU work must have been absent this long before a job starts")
    ap.add_argument("--wait-cmdline", default="",
                    help="comma list of substrings; any process whose command line contains one counts as GPU work")
    ap.add_argument("--wait-pids", default="", help="comma list of PIDs that must exit before the first job")
    ap.add_argument("--max-wait-hours", type=float, default=96.0)
    a = ap.parse_args()
    patterns = [x.strip() for x in a.wait_cmdline.split(",") if x.strip()]
    LOGS.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    # A WMI-launched process has no console: keep the runner's own output (incl. any traceback) on disk.
    console = open(LOGS / f"runner_console_{stamp}.log", "a", encoding="utf-8", buffering=1)
    sys.stdout = sys.stderr = console
    print(f"runner pid={os.getpid()} args={vars(a)} git={C.git_info()['commit']}", flush=True)
    st = {"runner_pid": os.getpid(), "started": C.now_utc(), "stages": a.stages, "state": "starting",
          "jobs": [], "min_free_ram_gb": a.min_free_ram_gb, "gpu_quiet_minutes": a.gpu_quiet_minutes,
          "wait_cmdline": patterns}
    write_status(st)
    waits = [proc_identity(int(x)) for x in a.wait_pids.split(",") if x.strip()]
    st["wait_pids"] = [{"pid": p, "create_time": c} for p, c in waits]
    t_wait = time.time()
    while waits and any(pid_alive(w) for w in waits):
        st["state"] = f"waiting for PIDs {[w[0] for w in waits if pid_alive(w)]} to exit"; write_status(st)
        if STOPFILE.exists() or time.time() - t_wait > a.max_wait_hours * 3600:
            st["state"] = "stopped while waiting"; write_status(st); return 3
        time.sleep(120)
    last_seen = time.time()          # the first job always waits one full quiet window
    for stage in [s.strip() for s in a.stages.split(",") if s.strip()]:
        for name, cmd in stage_jobs(stage):
            last_seen = gate(st, name, a, patterns, last_seen)
            if last_seen is None:
                return 3
            log = LOGS / f"{stamp}_{name}.log"
            job = {"name": name, "stage": stage, "cmd": " ".join(map(str, cmd)), "log": str(log),
                   "start": C.now_utc(), "free_ram_gb_at_start": round(C.free_ram_gb(), 2)}
            st["jobs"].append(job); st["state"] = f"running {name}"; write_status(st)
            t0 = time.time()
            with open(log, "w", encoding="utf-8") as f:
                p = subprocess.Popen([str(c) for c in cmd], cwd=str(C.ROOT), stdout=f, stderr=subprocess.STDOUT,
                                     stdin=subprocess.DEVNULL, creationflags=NO_WINDOW,
                                     env=dict(os.environ, PYTHONUNBUFFERED="1"))
                while True:
                    try:
                        rc = p.wait(timeout=120)
                        break
                    except subprocess.TimeoutExpired:
                        busy = foreign_gpu_work(patterns)
                        if busy:
                            last_seen = time.time()
                            seen = job.setdefault("foreign_gpu_work_during_job", [])
                            if len(seen) < 20:
                                seen.append(f"{C.now_utc()} {busy[0]}")
                            write_status(st)
            job.update({"end": C.now_utc(), "exit": rc, "minutes": round((time.time() - t0) / 60, 1)})
            write_status(st)
            if rc != 0:
                st["state"] = f"FAILED at {name} (exit {rc}); runner stopped"; write_status(st)
                return rc
    st["state"] = "all requested stages complete"; st["finished"] = C.now_utc(); write_status(st)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
