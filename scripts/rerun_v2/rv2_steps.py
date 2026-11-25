"""Step-by-step driver for the clean-outer v2 rerun: every remaining GPU stage and analysis, in order, one at a time.

    python scripts/rerun_v2/rv2_steps.py plan                  # numbered steps, live status, evidence on disk
    python scripts/rerun_v2/rv2_steps.py run --dry-run         # print what would run, in order, and stop
    python scripts/rerun_v2/rv2_steps.py launch                # start the driver DETACHED (WMI); returns at once
    python scripts/rerun_v2/rv2_steps.py approve H1 --note "gate reviewed"   # release the review hold
    python scripts/rerun_v2/rv2_steps.py retry S10 --note "why"               # re-arm a failed step

Rules
  * Strictly serial: one step at a time. GPU stages run through rv2_runner.py, so its GPU-quiet window, RAM gate,
    fail-fast exit and DONE-record resume all apply; consecutive GPU steps share one runner invocation. Analyses
    (CPU, minutes) run as soon as their inputs exist, so the outer results arrive hours, not days, after approval.
  * Primary work first: outer models -> outer analyses -> inner extractors -> nested analyses; the long GPU work of
    the secondary addenda (six-seed PRISM, leave-one-site-out) follows. The order changes no result: every fit is
    a function of (seed, data) only (D3) and every analysis is frozen.
  * A step counts as DONE only from evidence on disk (DONE records, PASS gate verdicts, results manifests, a
    recorded approval), never from the driver's memory, so a relaunch resumes exactly where the work stopped.
  * HOLD H1: nothing after the outer P0 gate starts until `approve H1` records your review, bound to the sha256 of
    p0_gate_outer.json (paper-team decision 2026-11-20: stop for review before any model training).
  * A failed step blocks only the steps that depend on it; independent steps continue. Nothing is retried
    automatically, except a GPU job that failed while foreign GPU work was recorded during it (at most twice per
    step, never a gate). `retry` re-arms a failed step after someone has looked at it.
  * Nothing is overwritten: analyses use the never-overwrite writer, and a retried analysis step's partial outputs
    are moved to _failed_attempts/steps/ first; GPU jobs move their own failed attempts aside.
  * Waits while any other rerun process (e.g. an earlier runner) is alive; one driver at a time (lock file).
  * logs/STOP halts the runner before its next job and the driver before its next step.
Status: logs/STEPS_STATUS.json (live), logs/steps_ledger.jsonl (append-only event log), logs/steps/ (driver,
runner and analysis logs, runner-status snapshots), logs/approvals/ (review records).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rv2_common as C  # noqa: E402

NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
WAIT_CMDLINE = "converge.py,train_ldm_ae.py"   # the other GPU job's launchers, as for the runner since 27cf3d5
POLL_S = 60.0
MAX_AUTO_RETRY = 2
ANALYSIS_MIN_RAM_GB = 2.5
ANALYSIS_TIMEOUT_H = 8.0
# heavy or driver-owned trees that analysis steps never write (skipped when recording what a step wrote)
SNAP_SKIP = {"models", "extractors", "prism_clean", "prism_clean_seeds", "prism_loso", "logs", "_failed_attempts",
             "loso_manifests", "inventory"}


class _Paths:
    pass


P = _Paths()


def configure(out) -> None:
    """Every location derives from the output root (the self-test points it at a scratch directory)."""
    P.OUT = Path(out)
    P.LOGS = P.OUT / "logs"
    P.STEPLOGS = P.LOGS / "steps"
    P.APPROVALS = P.LOGS / "approvals"
    P.STATUS = P.LOGS / "STEPS_STATUS.json"
    P.LEDGER = P.LOGS / "steps_ledger.jsonl"
    P.LOCK = P.LOGS / "STEPS.lock"
    P.STOP = P.LOGS / "STOP"
    P.RUNNER_STATUS = P.LOGS / "RUNNER_STATUS.json"


configure(C.OUT)


# --------------------------------------------------------------------------------------------- #
# The steps
# --------------------------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Step:
    sid: str
    kind: str                  # "runner" (rv2_runner.py stages) | "analysis" (one CPU script) | "hold"
    title: str
    deps: tuple = ()
    stages: tuple = ()         # runner: rv2_runner.py --stages
    argv: tuple = ()           # analysis: script in scripts/rerun_v2 + arguments
    est: str = "minutes"


OUTER = tuple(f"outer{k}" for k in range(C.N_FOLDS))
INNER = tuple(f"outer{k}_inner{j}" for k in range(C.N_FOLDS) for j in range(C.N_INNER))
SITES = ("CC", "ICMH", "UHC")
LOSO = tuple(f"loso_{s}" for s in SITES)
SEEDS = tuple(range(6))
PRISM_SEEDS = (43, 44, 45, 46, 47)
A10_CONDITIONS = ("natural",) + tuple(f"minus_G{i}" for i in range(1, 8))   # as rv2_train_a10.CONDITIONS (no torch here)
A10_SEEDS = 9                                                                # rv2_train_a10.K_SEEDS

STEPS = (
    # -- already queued in the runner launched 2026-11-21 (PID 26284); the driver waits for it ---------------
    Step("S01", "runner", "Outer extractors x5 (after a 1-minute GPU smoke test)", (), ("smoke", "outer_extractors"),
         est="~23 h"),
    Step("S02", "runner", "Outer P0 signal gate", ("S01",), ("gate_outer",)),
    Step("H1", "hold", "YOUR REVIEW of p0_gate_outer.json; no model trains before it", ("S02",), est="you"),
    # -- block B: outer models and the short addendum jobs (one runner call) ----------------------------------
    Step("S03", "runner", "Outer models: RespSalience primary x30, repeat x5, matched85 x30; PRISM seed 42 x5",
         ("H1",), ("outer_models",), est="~3.5 h"),
    Step("S04", "runner", "A1.5 regression-head control x30", ("H1",), ("addendum_reghead",)),
    Step("S05", "runner", "A2.2 motion index from the flow cache (CPU; reads 104 GB)", ("H1",), ("motion_index",),
         est="~1 h"),
    Step("S06", "runner", "A4 NCHSDB windows -> pretraining -> 30 fine-tunes", ("H1",), ("pretrain_models",),
         est="~1 h"),
    # -- outer analyses (CPU) --------------------------------------------------------------------------------
    Step("S07", "analysis", "Frozen outer analysis: metrics, F-family paired tests, calibration, site/sex",
         ("S03",), argv=("rv2_analyze.py", "outer")),
    Step("S08", "analysis", "Frozen spectral-peak test on clean flow (F6)", ("S07",),
         argv=("rv2_analyze.py", "spectral")),
    Step("S09", "analysis", "Secondary matched298 benchmark", ("S07",), argv=("rv2_analyze.py", "matched298")),
    Step("S28", "analysis", "A6 matched-298 WHO-decision McNemar x6 and RespSalience vs PRISM DeLong (Table III)",
         ("S09",), argv=("rv2_addendum_a6.py",)),
    Step("S10", "analysis", "A1 outer: read-out isolation, failure table, two-level bootstrap, borderline, ladder",
         ("S03", "S04"), argv=("rv2_addendum.py", "outer")),
    Step("S11", "analysis", "A2.2 movement-leakage check", ("S05", "S07", "S10"),
         argv=("rv2_addendum_a2.py", "motion")),
    Step("S12", "analysis", "A4 pretrained vs from-scratch", ("S03", "S06"), argv=("rv2_addendum_a4.py",)),
    Step("S25", "analysis", "A5.4 decision curve (Fig. 10b)", ("S07",), argv=("rv2_addendum_a5.py", "dca")),
    Step("S26", "analysis", "A5.5 nine heads on the clean frozen PRISM encoders (Table VI; CPU)", ("S03",),
         argv=("rv2_addendum_a5.py", "ninehead"), est="~30 min"),
    # -- block C: inner pipeline (one runner call) -------------------------------------------------------------
    Step("S13", "runner", "Inner extractors x20", ("H1",), ("inner_extractors",), est="~70 h"),
    Step("S14", "runner", "Inner P0 signal gate", ("S13",), ("gate_inner",)),
    Step("S15", "runner", "Inner RespSalience x120", ("S14",), ("inner_models",), est="~30 min"),
    # -- nested analyses (CPU) ---------------------------------------------------------------------------------
    Step("S16", "analysis", "Frozen nested analysis: operating points, triage, intervals (F2-F5)", ("S07", "S15"),
         argv=("rv2_analyze.py", "nested")),
    Step("S17", "analysis", "A1 nested: failure table, borderline, ladder rung 3", ("S10", "S16"),
         argv=("rv2_addendum.py", "nested")),
    # -- addendum A7: extended model, selected on the inner folds, evaluated once on the outer folds ------------------
    Step("S29", "runner", "A7 extended model: 8 configurations x 20 inner folds x 6 seeds (960 fits)", ("S14", "S15"),
         ("a7_inner",), est="~2 h"),
    # -- addendum A9: training-group attribution, inner folds only, descriptive (LinMix-style vertex design) -----------
    Step("S36", "runner", "A9 attribution proxies: 20 inner folds x (56 vertex mixes + 1 natural check)", ("S14", "S15"),
         ("a9_swarm",), est="~3 h"),
    Step("S37", "analysis", "A9 linear training-group attribution (descriptive)", ("S36",),
         argv=("rv2_addendum_a9.py",), est="~15 min"),
    Step("S30", "analysis", "A7 mechanical selection on the inner folds", ("S29", "S16"),
         argv=("rv2_addendum_a7.py", "select")),
    Step("S31", "runner", "A7 selected configuration on the outer folds (30 fits, or none)", ("S30",), ("a7_outer",),
         est="~5 min"),
    Step("S32", "analysis", "A7 final tests T1-T5 and descriptive comparison", ("S31", "S07", "S09", "S28"),
         argv=("rv2_addendum_a7.py", "evaluate")),
    # -- block D: long addendum GPU work (one runner call) -----------------------------------------------------
    Step("S18", "runner", "A1.6 PRISM seeds 43-47 x25", ("H1",), ("addendum_prism_seeds",), est="~12.5 h"),
    Step("S19", "runner", "A3 leave-one-site-out extractors x3", ("H1",), ("loso_extractors",), est="~13.5 h"),
    Step("S20", "runner", "A3 leave-one-site-out P0 signal gate", ("S19",), ("gate_loso",)),
    Step("S21", "runner", "A3 leave-one-site-out models: RespSalience x18, PRISM x3", ("S20",), ("loso_models",),
         est="~2 h"),
    # -- addendum analyses (CPU); MDE80 last ----------------------------------------------------------------------
    Step("S22", "analysis", "A1.6 six-seed PRISM", ("S03", "S18"), argv=("rv2_addendum.py", "prism6")),
    Step("S23", "analysis", "A3 leave-one-site-out", ("S07", "S21"), argv=("rv2_addendum_a3.py",)),
    Step("S24", "analysis", "A2.1 MDE80 beside every test (runs last)", ("S07", "S08", "S10", "S16", "S22"),
         argv=("rv2_addendum_a2.py", "mde")),
    Step("S27", "analysis", "A5.1-A5.3 positive controls: power at MDE80, planted peak, planted motion leakage",
         ("S24", "S08", "S11"), argv=("rv2_addendum_a5.py", "controls"), est="~20 min"),
    Step("S33", "analysis", "Paper: Tables II, III, V-VIII, A7, controls; Figs 3, 5, 6, 7, 9, 10; central results manifest",
         ("S07", "S08", "S09", "S10", "S16", "S17", "S22", "S23", "S24", "S25", "S26", "S27", "S28", "S32"),
         argv=("rv2_paper.py",)),
    # -- addendum A10: leave-one-group-out contributions (the powered follow-up of A9), inner folds only, before A8 ------
    Step("S38", "runner", "A10 leave-one-group-out fits: 20 inner folds x 8 conditions x 9 seeds (1,440 fits)",
         ("S14", "S15"), ("a10_logo",), est="~1.5 h"),
    Step("S39", "analysis", "A10 leave-one-group-out contributions: two-level bootstrap, BH per outcome, equivalence",
         ("S38", "S37"), argv=("rv2_addendum_a10.py", "analyze"), est="~10 min"),
    # -- addendum A8 last: ~12-24 h of CPU optical flow on AIR clips; it never delays the paper outputs ------------------
    Step("S34", "runner", "A8 external AIR-125/AIR-400: optical flow once per clip, five clean extractors (CPU-heavy)",
         ("S33",), ("a8_air_extract",), est="~12-24 h"),
    Step("S35", "analysis", "A8 external rate check: 30 primary models, infant cluster-bootstrap metrics", ("S34", "S03"),
         argv=("rv2_external_air.py", "analyze")),
    # -- deviation D24, addendum A8R (registered after A8's result): A8's clips lost to 180-frame chunking ---------------
    Step("S40", "runner", "A8R: A8's 215 length failures again, with one block-aligned 180-frame chunk (CPU-heavy)",
         ("S34",), ("a8r_air_recover",), est="~4.5 h"),
    Step("S41", "analysis", "A8R recovered and combined external rate check (A8's 37-clip result unchanged)",
         ("S40", "S35"), argv=("rv2_external_air_recover.py", "analyze"), est="~10 min"),
    # -- deviation D25, addendum A11 (registered after A5.1's result): model check + calibrated MDE80 (CPU) ------------
    Step("S42", "analysis", "A11: A5.1 model check and calibrated MDE80 (shifted paired bootstrap) for the 48 DeLong tests",
         ("S12", "S23", "S24", "S26", "S27", "S28", "S32"), argv=("rv2_addendum_a11.py",), est="~45 min"),
    # -- deviation D26, addendum A12: when does a decision-aware read-out beat regression? (theory, reliability profile,
    #    NCHSDB dose-response; CPU). After A8R so the two never compete for memory -----------------------------------
    Step("S43", "analysis", "A12 mechanism: theory, camera vs belt reliability, NCHSDB dose-response (H1, H2)",
         ("S02", "S41"), argv=("rv2_addendum_a12.py",), est="~15 min"),
    # -- deviation D27, addendum A13: clinical framing of the registered predictions (population, measurement range,
    #    imperfect reference, human comparators and screen-and-defer; CPU) -------------------------------------------
    Step("S44", "analysis", "A13 clinical framing: IMCI population, effective alert threshold, imperfect reference, human comparators",
         ("S16", "S43"), argv=("rv2_addendum_a13.py",), est="~5 min"),
    # -- deviation D28, addendum A14: A12's dose-response replicated on ETNA neonates (Kenya; capnogram and pleth) ----
    Step("S45", "analysis", "A14 replication of A12 on ETNA neonates: capnogram (confirmatory), plethysmogram (descriptive)",
         ("S44",), argv=("rv2_addendum_a14.py",), est="~1 h"),
    # -- deviation D29, addendum A15: youngest-band alert rules on the inner folds only (exploratory; CPU) -------------
    Step("S46", "analysis", "A15 youngest band (exploratory, inner folds): age-unified cut-offs and FFT fallback vs the registered rule",
         ("S15",), argv=("rv2_addendum_a15.py",), est="~5 min"),
    # -- deviation D30, addendum A16: speed augmentation of the read-out, inner folds only (exploratory; GPU, run by hand)
    Step("S47", "analysis", "A16 speed augmentation (exploratory, inner folds): augmented vs registered inner ensemble",
         ("S15", "S46"), argv=("rv2_addendum_a16.py", "analyze"), est="~5 min after ~45 min of GPU training"),
    # -- deviation D31, addendum A17 (POST HOC): H2 retest by rate jitter + misspecification test (CPU) ----------------
    Step("S48", "analysis", "A17 (post hoc) mechanism: H2 retest by rate jitter (leak-guarded) and a misspecification test",
         ("S43", "S45"), argv=("rv2_addendum_a17.py",), est="~20 min"),
)
BY_ID = {s.sid: s for s in STEPS}
GATES = {"S02": ("outer", OUTER), "S14": ("inner", INNER), "S20": ("loso", LOSO)}
HOLD_GATE = {"H1": "S02"}


def _fits(role, scopes, seeds):
    return [P.OUT / "models" / role / sc / f"seed{s}" / "DONE.json" for sc in scopes for s in seeds]


def markers(step: Step) -> list:
    """Files whose joint existence proves a runner or analysis step complete."""
    O = P.OUT
    m = {
        "S01": [O / "extractors" / sc / "DONE.json" for sc in OUTER],
        "S03": (_fits("primary", OUTER, SEEDS) + _fits("repeat", OUTER, (0,)) + _fits("matched85", OUTER, SEEDS)
                + [O / "prism_clean" / f"fold{k}" / "DONE.json" for k in range(C.N_FOLDS)]),
        "S04": _fits("reghead", OUTER, SEEDS),
        "S05": [O / "addendum_A2" / "motion_index_DONE.json"],
        "S06": ([O / "addendum_A4" / "nchsdb_windows_DONE.json", O / "addendum_A4" / "pretrained" / "DONE.json"]
                + _fits("pretrained", OUTER, SEEDS)),
        "S07": [O / "results_manifest_outer.csv"],
        "S08": [O / "results_manifest_spectral.csv"],
        "S09": [O / "results_manifest_matched298.csv"],
        "S10": [O / "addendum_A1" / "results_manifest_addendum_outer.csv"],
        "S11": [O / "addendum_A2" / "results_manifest_addendum_A2_motion.csv"],
        "S12": [O / "addendum_A4" / "results_manifest_addendum_A4.csv"],
        "S13": [O / "extractors" / sc / "DONE.json" for sc in INNER],
        "S15": _fits("inner", INNER, SEEDS),
        "S16": [O / "results_manifest_nested.csv"],
        # S17: the nested A1 stage is descriptive only (no tests, so rv2_addendum.py writes no manifest for it);
        # ladder_rung3_nested.csv is the last of its five tables. Was results_manifest_addendum_nested.csv (2026-11-23).
        "S17": [O / "addendum_A1" / "ladder_rung3_nested.csv"],
        "S18": [O / "prism_clean_seeds" / f"seed{s}" / f"fold{k}" / "DONE.json"
                for s in PRISM_SEEDS for k in range(C.N_FOLDS)],
        "S19": [O / "extractors" / sc / "DONE.json" for sc in LOSO],
        "S21": _fits("loso", LOSO, SEEDS) + [O / "prism_loso" / sc / "DONE.json" for sc in LOSO],
        "S22": [O / "addendum_A1" / "results_manifest_addendum_prism6.csv"],
        "S23": [O / "addendum_A3" / "results_manifest_addendum_A3.csv"],
        "S24": [O / "addendum_A2" / "results_manifest_addendum_A2_mde.csv"],
        "S25": [O / "addendum_A5" / "results_manifest_addendum_A5_dca.csv"],
        "S26": [O / "addendum_A5" / "results_manifest_addendum_A5_ninehead.csv"],
        "S27": [O / "addendum_A5" / "results_manifest_addendum_A5_controls.csv"],
        "S28": [O / "addendum_A6" / "results_manifest_addendum_A6.csv"],
        "S29": [O / "models" / "a7" / f"cfg{c:03b}" / f"outer{k}_inner{j}" / f"seed{s}" / "DONE.json"
                for c in range(8) for k in range(5) for j in range(4) for s in range(6)],
        "S30": [O / "addendum_A7" / "results_manifest_addendum_A7_select.csv"],
        "S31": [O / "models" / "a7_outer" / "ALL_DONE.json"],
        "S32": [O / "addendum_A7" / "results_manifest_addendum_A7_evaluate.csv"],
        "S33": [O / "paper" / "results_manifest.csv"],
        "S34": [O / "addendum_A8" / "extract_DONE.json"],
        "S35": [O / "addendum_A8" / "results_manifest_addendum_A8.csv"],
        "S36": [O / "models" / "a9" / sc / run / "DONE.json"
                for sc in INNER for run in ["natural_check"] + [f"run{i:02d}" for i in range(56)]],
        "S37": [O / "addendum_A9" / "results_manifest_addendum_A9.csv"],
        "S38": [O / "models" / "a10" / sc / cond / f"seed{s}" / "DONE.json"
                for sc in INNER for cond in A10_CONDITIONS for s in range(A10_SEEDS)],
        "S39": [O / "addendum_A10" / "results_manifest_addendum_A10.csv"],
        "S40": [O / "addendum_A8R" / "extract_DONE.json"],
        "S41": [O / "addendum_A8R" / "results_manifest_addendum_A8R.csv"],
        "S42": [O / "addendum_A11" / "results_manifest_addendum_A11.csv"],
        "S43": [O / "addendum_A12" / "results_manifest_addendum_A12.csv"],
        "S44": [O / "addendum_A13" / "results_manifest_addendum_A13.csv"],
        "S45": [O / "addendum_A14" / "results_manifest_addendum_A14.csv"],
        "S46": [O / "addendum_A15" / "results_manifest_addendum_A15.csv"],
        "S47": [O / "addendum_A16" / "results_manifest_addendum_A16.csv"],
        "S48": [O / "addendum_A17" / "results_manifest_addendum_A17.csv"],
    }
    return m.get(step.sid, [])


def read_json(p) -> dict:
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def gate_state(sid: str):
    kind, scopes = GATES[sid]
    v = read_json(P.OUT / f"p0_gate_{kind}.json")
    if not v:
        fails = sorted(P.LOGS.glob(f"p0_gate_{kind}_FAIL_*.json"))
        return False, (f"FAIL ({fails[-1].name})" if fails else "-")
    ok = v.get("verdict") == "PASS" and set(scopes) <= set(v.get("passed_scopes", []))
    return ok, ("PASS" if ok else f"verdict {v.get('verdict')}")


def approval(hold: str):
    """The approval record bound to the current gate verdict file, or None."""
    gate_file = P.OUT / f"p0_gate_{GATES[HOLD_GATE[hold]][0]}.json"
    if not gate_file.is_file():
        return None
    sha = C.sha256_file(gate_file)
    for f in sorted(P.APPROVALS.glob(f"{hold}_*.json")):
        d = read_json(f)
        if d.get("gate_sha256") == sha:
            return d
    return None


def evidence(step: Step):
    """(done, short evidence string) from files on disk only."""
    if step.kind == "hold":
        d = approval(step.sid)
        return d is not None, (f"approved {d.get('approved_utc')}" if d else "-")
    if step.sid in GATES:
        return gate_state(step.sid)
    ms = markers(step)
    n = sum(1 for m in ms if m.is_file())
    return bool(ms) and n == len(ms), f"{n}/{len(ms)}"


# --------------------------------------------------------------------------------------------- #
# Ledger and status
# --------------------------------------------------------------------------------------------- #
def ledger(event: str, **kw) -> None:
    P.LOGS.mkdir(parents=True, exist_ok=True)
    rec = {"utc": C.now_utc(), "event": event, "pid": os.getpid(), **kw}
    with open(P.LEDGER, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, default=str) + "\n")


def read_ledger() -> list:
    if not P.LEDGER.is_file():
        return []
    out = []
    for line in P.LEDGER.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
    return out


def failures(events):
    """Steps whose latest failure has not been followed by a retry, and auto-retry counts."""
    failed, auto = {}, {}
    for e in events:
        s = e.get("step")
        if e.get("event") == "step_failed":
            failed[s] = e
        elif e.get("event") in ("retry", "auto_retry"):
            failed.pop(s, None)
            if e["event"] == "auto_retry":
                auto[s] = auto.get(s, 0) + 1
    return failed, auto


def derive(done, failed, running=()) -> dict:
    st = {}
    for s in STEPS:
        if s.sid in done:
            st[s.sid] = "done"
        elif s.sid in running:
            st[s.sid] = "running"
        elif s.sid in failed:
            st[s.sid] = "failed"
        elif any(st[d] in ("failed", "blocked") for d in s.deps):
            st[s.sid] = "blocked"
        elif s.kind == "hold" and all(st[d] == "done" for d in s.deps):
            st[s.sid] = "awaiting approval"
        else:
            st[s.sid] = "pending"
    return st


def compute(events, running=()):
    ev = {s.sid: evidence(s) for s in STEPS}
    failed, auto = failures(events)
    st = derive({k for k, v in ev.items() if v[0]}, failed, running)
    return st, {k: v[1] for k, v in ev.items()}, failed, auto


def next_step(st):
    for s in STEPS:
        if st[s.sid] == "pending" and all(st[d] == "done" for d in s.deps):
            return s
    return None


def batch_from(first: Step, st) -> list:
    """`first` plus the runner steps that directly follow it and can run in the same runner invocation."""
    batch, ids = [first], {first.sid}
    for s in STEPS[STEPS.index(first) + 1:]:
        if s.kind != "runner" or st[s.sid] != "pending" or not all(st[d] == "done" or d in ids for d in s.deps):
            break
        batch.append(s); ids.add(s.sid)
    return batch


def write_status(info: dict, st, ev, state: str, running=()) -> None:
    rec = dict(info)
    rec.update({"state": state, "updated": C.now_utc(), "running": sorted(running),
                "steps": [{"id": s.sid, "status": st[s.sid], "evidence": ev[s.sid], "est": s.est, "title": s.title}
                          for s in STEPS]})
    P.LOGS.mkdir(parents=True, exist_ok=True)
    tmp = P.STATUS.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    os.replace(tmp, P.STATUS)


def stamp() -> str:
    return time.strftime("%Y%m%d-%H%M%S")


def unique(path: Path) -> Path:
    if not path.exists():
        return path
    for i in range(2, 1000):
        q = path.with_name(f"{path.stem}-{i}{path.suffix}")
        if not q.exists():
            return q
    raise RuntimeError(f"no free name for {path}")


# --------------------------------------------------------------------------------------------- #
# Processes
# --------------------------------------------------------------------------------------------- #
def _create_time(pid: int):
    import psutil
    try:
        return psutil.Process(pid).create_time()
    except (psutil.Error, ValueError):
        return None


def lock_holder():
    """The lock record of a live driver, or None."""
    d = read_json(P.LOCK)
    if not d:
        return None
    ct = _create_time(int(d.get("pid", -1)))
    return d if ct is not None and abs(ct - float(d.get("create_time", -1))) < 1e-3 else None


def take_lock() -> bool:
    if lock_holder():
        return False
    import psutil
    me = psutil.Process(os.getpid())
    P.LOGS.mkdir(parents=True, exist_ok=True)
    P.LOCK.write_text(json.dumps({"pid": me.pid, "create_time": me.create_time(), "started": C.now_utc()}),
                      encoding="utf-8")
    return True


def release_lock() -> None:
    d = lock_holder()
    if d and d.get("pid") == os.getpid():
        P.LOCK.unlink(missing_ok=True)


def other_rerun_processes() -> list:
    """Live rerun processes that are not this driver or its descendants (an earlier runner, a manual job)."""
    import psutil
    me = psutil.Process(os.getpid())
    try:
        mine = {me.pid} | {c.pid for c in me.children(recursive=True)}
    except psutil.Error:
        mine = {me.pid}
    found = []
    for p in psutil.process_iter(["pid", "cmdline"]):
        try:
            if p.info["pid"] in mine:
                continue
            cmd = " ".join(p.info["cmdline"] or [])
        except (psutil.Error, TypeError):
            continue
        norm = cmd.replace("\\", "/")
        if "rerun_v2/rv2_" in norm and "rv2_steps.py" not in norm:
            found.append({"pid": p.info["pid"], "cmd": cmd[:200]})
    return found


def runner_cmd(stages) -> list:
    return [C.PY, HERE / "rv2_runner.py", "--stages", ",".join(stages), "--wait-cmdline", WAIT_CMDLINE]


def analysis_cmd(step: Step) -> list:
    return [C.PY, HERE / step.argv[0], *step.argv[1:]]


def snapshot() -> set:
    """Relative paths of the files analysis steps can write (heavy trees skipped)."""
    out = set()
    for dp, dns, fns in os.walk(P.OUT):
        rel = Path(dp).relative_to(P.OUT)
        if not rel.parts:
            dns[:] = [d for d in dns if d not in SNAP_SKIP]
        elif rel.parts == ("addendum_A4",):
            dns[:] = [d for d in dns if d != "pretrained"]
        out.update((rel / f).as_posix() for f in fns)
    return out


# --------------------------------------------------------------------------------------------- #
# Running steps
# --------------------------------------------------------------------------------------------- #
def register_runner_failure(batch, rs: dict, rc, source: str) -> None:
    """Attribute a runner failure to the step whose job failed; auto-retry only for GPU contention."""
    jobs = rs.get("jobs", []) if rs else []
    bad = next((j for j in reversed(jobs) if j.get("exit") not in (0, None)), None)
    step = next((s for s in batch if bad and bad.get("stage") in s.stages), None)
    if step is None:
        step = next((s for s in batch if not evidence(s)[0]), batch[0])
    for s in batch:                       # steps the runner finished before the failure
        if s is step:
            break
        done, e = evidence(s)
        if done:
            ledger("step_done", step=s.sid, evidence=e, runner=source)
    bad = bad or {}
    foreign = bad.get("foreign_gpu_work_during_job", [])
    n_auto = failures(read_ledger())[1].get(step.sid, 0)
    ledger("step_failed", step=step.sid, job=bad.get("name"), exit=bad.get("exit", rc), job_log=bad.get("log"),
           runner=source, runner_state=(rs or {}).get("state"), foreign_gpu_work_during_job=foreign)
    if foreign and step.sid not in GATES and n_auto < MAX_AUTO_RETRY:
        ledger("auto_retry", step=step.sid, attempt=n_auto + 1,
               reason="foreign GPU work was recorded during the failed job (GPU contention)")


def absorb_runner_status(waited_pids=None) -> None:
    """Take over the outcome of a runner this driver did not start (e.g. PID 26284), exactly once."""
    rs = read_json(P.RUNNER_STATUS)
    pid = rs.get("runner_pid")
    if not rs or pid is None:
        return
    if waited_pids is not None and pid not in waited_pids:
        return
    if waited_pids is None and _create_time(int(pid)) is not None and any(
            o["pid"] == pid for o in other_rerun_processes()):
        return                                # still alive: the main loop waits for it
    key = f"{pid}|{rs.get('started')}"
    if any(e.get("event") == "runner_status_absorbed" and e.get("key") == key for e in read_ledger()):
        return
    stages = [x.strip() for x in str(rs.get("stages", "")).split(",") if x.strip()]
    batch = [s for s in STEPS if s.kind == "runner" and set(s.stages) & set(stages)]
    snap = unique(P.STEPLOGS / f"external_runner_{pid}_RUNNER_STATUS.json")
    P.STEPLOGS.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(P.RUNNER_STATUS, snap)
    ledger("runner_status_absorbed", key=key, state=rs.get("state"), stages=stages, snapshot=str(snap))
    if batch and str(rs.get("state", "")).startswith("FAILED"):
        register_runner_failure(batch, rs, None, f"external runner pid {pid}")


def run_runner_batch(batch, info) -> None:
    stages = [x for s in batch for x in s.stages]
    cmd = [str(c) for c in runner_cmd(stages)]
    tag = f"{stamp()}_runner_{batch[0].sid}-{batch[-1].sid}"
    P.STEPLOGS.mkdir(parents=True, exist_ok=True)
    log = unique(P.STEPLOGS / f"{tag}.log")
    ids = [s.sid for s in batch]
    ledger("runner_started", steps=ids, cmd=" ".join(cmd), log=str(log))
    with open(log, "w", encoding="utf-8") as f:
        p = subprocess.Popen(cmd, cwd=str(C.ROOT), stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                             creationflags=NO_WINDOW, env=dict(os.environ, PYTHONUNBUFFERED="1"))
        while True:
            try:
                rc = p.wait(timeout=POLL_S)
                break
            except subprocess.TimeoutExpired:
                rs = read_json(P.RUNNER_STATUS)
                rstate = rs.get("state", "?") if rs.get("runner_pid") == p.pid else "starting"
                st, ev, _, _ = compute(read_ledger(), running=set(ids))
                write_status(info, st, ev, f"running {','.join(ids)} via rv2_runner.py (pid {p.pid}): {rstate}", ids)
    rs = read_json(P.RUNNER_STATUS)
    rs = rs if rs.get("runner_pid") == p.pid else {}
    if rs:
        shutil.copyfile(P.RUNNER_STATUS, unique(P.STEPLOGS / f"{tag}_RUNNER_STATUS.json"))
        ledger("runner_status_absorbed", key=f"{p.pid}|{rs.get('started')}", state=rs.get("state"), stages=stages)
    if rc == 3:                            # STOP file, or the runner's max wait elapsed
        ledger("runner_halted", steps=ids, exit=rc, state=rs.get("state"), stop_file=P.STOP.exists())
        if not P.STOP.exists():
            time.sleep(POLL_S)             # max wait elapsed: the main loop starts a fresh runner
        return
    if rc == 0:
        for s in batch:
            done, e = evidence(s)
            if done:
                ledger("step_done", step=s.sid, evidence=e, runner=tag)
            else:
                ledger("step_failed", step=s.sid, exit=0, runner=tag,
                       reason=f"runner finished but the evidence is incomplete ({e})")
        return
    register_runner_failure(batch, rs, rc, tag)


def run_analysis(step: Step, info) -> None:
    while C.free_ram_gb() < ANALYSIS_MIN_RAM_GB:
        if P.STOP.exists():
            return
        st, ev, _, _ = compute(read_ledger())
        write_status(info, st, ev, f"waiting before {step.sid}: free RAM {C.free_ram_gb():.1f} GB "
                                   f"< {ANALYSIS_MIN_RAM_GB} GB")
        time.sleep(POLL_S)
    cmd = [str(c) for c in analysis_cmd(step)]
    P.STEPLOGS.mkdir(parents=True, exist_ok=True)
    log = unique(P.STEPLOGS / f"{stamp()}_{step.sid}.log")
    before = snapshot()
    ledger("step_started", step=step.sid, cmd=" ".join(cmd), log=str(log))
    t0 = time.time()
    with open(log, "w", encoding="utf-8") as f:
        f.write(f"# {step.sid} {step.title}\n# cmd: {' '.join(cmd)}\n# git: {info.get('git_commit')}\n")
        f.flush()
        p = subprocess.Popen(cmd, cwd=str(C.ROOT), stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                             creationflags=NO_WINDOW, env=dict(os.environ, PYTHONUNBUFFERED="1"))
        while True:
            try:
                rc = p.wait(timeout=POLL_S)
                break
            except subprocess.TimeoutExpired:
                if time.time() - t0 > ANALYSIS_TIMEOUT_H * 3600:
                    p.kill(); p.wait(); rc = "timeout"
                    break
                st, ev, _, _ = compute(read_ledger(), running={step.sid})
                write_status(info, st, ev, f"running {step.sid} (pid {p.pid}, {(time.time() - t0) / 60:.0f} min)",
                             [step.sid])
    written = sorted(snapshot() - before)
    done, e = evidence(step)
    minutes = round((time.time() - t0) / 60, 1)
    if rc == 0 and done:
        ledger("step_done", step=step.sid, minutes=minutes, files_written=written, log=str(log))
    else:
        ledger("step_failed", step=step.sid, exit=rc, minutes=minutes, files_written=written, log=str(log),
               reason="exit 0 but the results manifest is missing" if rc == 0 else f"exit {rc}")


def loop(a) -> int:
    info = {"driver_pid": os.getpid(), "started": C.now_utc(), "git_commit": C.git_info()["commit"]}
    ledger("driver_started", git_commit=info["git_commit"])
    absorb_runner_status()                 # a runner that ended before this driver started
    waited = set()
    while True:
        st, ev, failed, _ = compute(read_ledger())
        if P.STOP.exists():
            write_status(info, st, ev, "halted: logs/STOP is present (delete it, then relaunch)")
            ledger("driver_halted", reason="STOP file")
            return 3
        if all(v == "done" for v in st.values()):
            write_status(info, st, ev, "ALL STEPS COMPLETE")
            ledger("driver_finished")
            return 0
        others = other_rerun_processes()
        if others:
            waited |= {o["pid"] for o in others}
            write_status(info, st, ev, "waiting: another rerun process is running ("
                         + "; ".join(f"pid {o['pid']}: {o['cmd'][-110:]}" for o in others[:2]) + ")")
            time.sleep(POLL_S)
            continue
        if waited:
            absorb_runner_status(waited)
            waited = set()
            continue
        nxt = next_step(st)
        if nxt is None:
            held = [s.sid for s in STEPS if st[s.sid] == "awaiting approval"]
            if held:
                write_status(info, st, ev, f"HOLD {held[0]}: awaiting your review of p0_gate_outer.json "
                                           f"(release with: rv2_steps.py approve {held[0]})")
                if a.exit_on_hold:
                    return 0
                time.sleep(POLL_S)
                continue
            bad = {k: v for k, v in st.items() if v in ("failed", "blocked")}
            write_status(info, st, ev, "STOPPED: nothing else can run. Failed: "
                         + ", ".join(k for k, v in bad.items() if v == "failed") + "; blocked: "
                         + (", ".join(k for k, v in bad.items() if v == "blocked") or "none")
                         + ". Inspect, then `rv2_steps.py retry <step>` and `rv2_steps.py launch`.")
            ledger("driver_stopped", failed=[k for k, v in bad.items() if v == "failed"],
                   blocked=[k for k, v in bad.items() if v == "blocked"])
            return 1
        if nxt.kind == "runner":
            run_runner_batch(batch_from(nxt, st), info)
        else:
            run_analysis(nxt, info)


# --------------------------------------------------------------------------------------------- #
# Commands
# --------------------------------------------------------------------------------------------- #
def cmd_run(a) -> int:
    if a.dry_run:
        return dry_run()
    if not take_lock():
        print(f"another driver is running (pid {lock_holder()['pid']}); nothing to do")
        return 0
    try:
        if not a.foreground:               # a WMI-launched process has no console: keep everything on disk
            P.STEPLOGS.mkdir(parents=True, exist_ok=True)
            console = open(unique(P.STEPLOGS / f"driver_console_{stamp()}.log"), "a", encoding="utf-8", buffering=1)
            sys.stdout = sys.stderr = console
        print(f"driver pid={os.getpid()} out={P.OUT} git={C.git_info()['commit']}", flush=True)
        try:
            return loop(a)
        except Exception as e:             # never die silently: leave the cause in the ledger
            import traceback
            ledger("driver_crashed", error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc())
            raise
    finally:
        release_lock()


def dry_run() -> int:
    st, ev, failed, _ = compute(read_ledger())
    done = {k for k, v in st.items() if v == "done"}
    print("Next actions, assuming every step succeeds:")
    while True:
        sim = derive(done, set(failed))
        nxt = next_step(sim)
        if nxt is None:
            held = [s.sid for s in STEPS if sim[s.sid] == "awaiting approval"]
            if held:
                print(f"  HOLD {held[0]}  {BY_ID[held[0]].title}  -> `rv2_steps.py approve {held[0]}`")
                done.add(held[0])
                continue
            break
        if nxt.kind == "runner":
            b = batch_from(nxt, sim)
            print(f"  [{', '.join(s.sid for s in b)}] rv2_runner.py --stages {','.join(x for s in b for x in s.stages)}")
            done |= {s.sid for s in b}
        else:
            print(f"  [{nxt.sid}] {' '.join(nxt.argv)}")
            done.add(nxt.sid)
    rest = {k: v for k, v in derive(done, set(failed)).items() if v != "done"}
    if rest:
        print("Cannot run until fixed:", ", ".join(f"{k} ({v})" for k, v in rest.items()))
    return 0


def cmd_plan(a) -> int:
    st, ev, failed, auto = compute(read_ledger())
    live, holder = read_json(P.STATUS), lock_holder()
    if holder and live.get("driver_pid") == holder.get("pid"):
        print(f"Driver pid {holder['pid']} (since {holder.get('started')}): {live.get('state')}")
        for sid in live.get("running", []):
            st[sid] = "running"
    else:
        print("Driver: not running" + (f" (last state: {live.get('state')})" if live else ""))
    rs = read_json(P.RUNNER_STATUS)
    if rs:
        print(f"Runner pid {rs.get('runner_pid')} [{rs.get('stages')}]: {rs.get('state')}")
    print()
    print(f"{'step':<5}{'status':<19}{'evidence':<22}{'time':<10}what")
    for s in STEPS:
        extra = f"  (auto-retries {auto[s.sid]})" if auto.get(s.sid) else ""
        print(f"{s.sid:<5}{st[s.sid]:<19}{ev[s.sid]:<22}{s.est:<10}{s.title}{extra}")
    for sid, e in failed.items():
        if st.get(sid) == "failed":
            print(f"\n{sid} failed {e.get('utc')}: {e.get('reason') or ''} exit={e.get('exit')} "
                  f"job={e.get('job')} log={e.get('job_log') or e.get('log')}")
    return 0


def cmd_approve(a) -> int:
    if a.hold not in HOLD_GATE:
        print(f"unknown hold {a.hold}; holds: {', '.join(HOLD_GATE)}")
        return 2
    gate_sid = HOLD_GATE[a.hold]
    ok, e = gate_state(gate_sid)
    if not ok:
        print(f"{gate_sid} has not passed ({e}); there is nothing to approve")
        return 1
    if approval(a.hold):
        print(f"{a.hold} is already approved for the current gate verdict")
        return 0
    gate_file = P.OUT / f"p0_gate_{GATES[gate_sid][0]}.json"
    rec = {"hold": a.hold, "what": BY_ID[a.hold].title, "approved_utc": C.now_utc(), "note": a.note,
           "gate_file": gate_file.name, "gate_sha256": C.sha256_file(gate_file),
           "git_commit": C.git_info()["commit"], "recorded_by": "rv2_steps.py approve"}
    f = P.APPROVALS / f"{a.hold}_{stamp()}.json"
    C.write_new_json(f, rec)
    ledger("approved", step=a.hold, gate_sha256=rec["gate_sha256"], note=a.note, record=str(f))
    print(f"{a.hold} approved -> {f}")
    if not lock_holder():
        print("The driver is not running; start it with: rv2_steps.py launch")
    return 0


def cmd_retry(a) -> int:
    st, ev, failed, _ = compute(read_ledger())
    if a.step not in st:
        print(f"unknown step {a.step}")
        return 2
    if st[a.step] != "failed":
        print(f"{a.step} is {st[a.step]}, not failed; nothing to retry")
        return 1
    files = [r for r in failed[a.step].get("files_written", []) if (P.OUT / r).exists()]
    dest = P.OUT / "_failed_attempts" / "steps" / f"{a.step}_{stamp()}" if files else None
    for r in files:                       # partial outputs of the failed attempt: moved aside, never deleted
        (dest / r).parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(P.OUT / r), str(dest / r))
    ledger("retry", step=a.step, note=a.note, moved_files=len(files), moved_to=str(dest) if dest else None)
    print(f"{a.step} re-armed" + (f"; {len(files)} partial output file(s) moved to {dest}" if files else ""))
    if not lock_holder():
        print("The driver is not running; start it with: rv2_steps.py launch")
    return 0


def wmi_create(cmdline: str, cwd: str):
    """Start a process through WMI (Win32_Process.Create) so it survives the launching session.
    Returns its PID, or None. The PowerShell text is passed base64-encoded, so no quoting can break it."""
    import base64
    ps = ("$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine = '"
          + cmdline.replace("'", "''") + "'; CurrentDirectory = '" + cwd.replace("'", "''") + "'}; "
          + "Write-Output \"$($r.ReturnValue) $($r.ProcessId)\"")
    enc = base64.b64encode(ps.encode("utf-16-le")).decode("ascii")
    out = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-EncodedCommand", enc],
                         capture_output=True, text=True, timeout=120, creationflags=NO_WINDOW)
    parts = out.stdout.split()
    if out.returncode != 0 or len(parts) < 2 or parts[0] != "0":
        print(f"WMI create failed: rc={out.returncode} out={out.stdout.strip()} err={out.stderr.strip()[:500]}")
        return None
    return int(parts[1])


def cmd_launch(a) -> int:
    holder = lock_holder()
    if holder:
        print(f"driver already running (pid {holder['pid']}, since {holder.get('started')})")
        return 0
    if P.STOP.exists():
        print(f"{P.STOP} exists; delete it first")
        return 3
    pid = wmi_create(f'"{C.PY}" "{HERE / "rv2_steps.py"}" run', str(C.ROOT))
    if pid is None:
        return 1
    print(f"driver launched detached: pid {pid}; status: {P.STATUS}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="the driver loop (what `launch` starts)")
    r.add_argument("--dry-run", action="store_true", help="print the next actions and exit")
    r.add_argument("--foreground", action="store_true", help="keep output on the console")
    r.add_argument("--exit-on-hold", action="store_true", help="exit instead of waiting at a review hold")
    sub.add_parser("plan", help="steps, status and evidence")
    sub.add_parser("launch", help="start the driver detached (WMI)")
    ap_ = sub.add_parser("approve", help="record your review and release a hold")
    ap_.add_argument("hold")
    ap_.add_argument("--note", default="")
    rt = sub.add_parser("retry", help="re-arm a failed step")
    rt.add_argument("step")
    rt.add_argument("--note", default="")
    a = ap.parse_args()
    return {"run": cmd_run, "plan": cmd_plan, "launch": cmd_launch, "approve": cmd_approve,
            "retry": cmd_retry}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
