"""Shared constants, the authoritative cohort table, frozen fold structures and STOP guards.

Every script in ``scripts/rerun_v2/`` imports this module.  It implements the parts of the
"RespSalience Final Rerun Execution Plan" (engineer handoff, supersedes v1) that every stage
needs: one definition of the cohort and labels, one definition of the outer and inner folds,
exact subject-ID-set assertions, content hashing, and the never-overwrite rule.

Design rules (from the handoff, section 10 "Stop conditions"):
  * Nothing here filters, skips or silently repairs.  A missing file, a duplicate row, a label or
    ID mismatch, or a non-finite value raises :class:`StopCondition`.
  * Subject-ID SETS are compared, never just counts.
  * Outputs are written to new paths only; :func:`write_new` refuses to overwrite.
"""
from __future__ import annotations

import ctypes
import datetime as _dt
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "rerun_cleanouter_v2"
KF = ROOT / "data" / "organized" / "kfold_learned"
DTA = (ROOT / "data" / "Video Dataset for Respiratory Rate Counting in Children" / "Stata File"
       / "Data Respiratory Rate Counting from Video Recording.dta")
INDIST = [ROOT / "data" / "organized" / f"pedrr_indist_{s}.json" for s in ("train", "val", "test")]
COMBINED_MANIFEST = ROOT / "data" / "pedrr_learned_cache" / "pedrr_combined_manifest.json"
CACHE_ROOT = ROOT / "data" / "pedrr_learned_cache" / "full"
CACHE_HASH = "4ab759328c87a63b22ebe41e6a33c41f4eddbf1602d2961c7b6b71889aef323e"
CACHE_SUB = CACHE_ROOT / "PEDRR" / CACHE_HASH
CHUNKS_PER_CLIP = 8
INPUT_CHUNK_BYTES = 39_813_248          # 180 frames x 96 x 96 x 6 ch x float32
V3_DIR = ROOT / "data" / "pedrr_signals_v3"      # source of the (non-learned) depth/audio channels
OUTER_SIG_ROOT = ROOT / "data" / "pedrr_signals_learned_outerfold"   # fold{k}/
INNER_SIG_ROOT = ROOT / "data" / "pedrr_signals_learned_innerfold"   # outer{k}_inner{j}/
EXTRACTOR_ROOT = OUT / "extractors"
PY = Path(os.environ.get("RV2_PYTHON") or sys.executable)   # interpreter for child jobs (was a machine-specific path)

N_FOLDS = 5
N_INNER = 4
SIGNAL_LEN = 1440                        # 8 chunks x 180 frames at 25 fps = 57.6 s
FPS = 25
BANDS = ("<2mo", "2-12mo", "12-60mo")

# Expected cohort facts (handoff section 1).  Any deviation is a STOP condition.
EXPECTED = {
    "n": 332,
    "positives": 84,
    "band_n": {"<2mo": 38, "2-12mo": 134, "12-60mo": 160},
    "band_pos": {"<2mo": 10, "2-12mo": 45, "12-60mo": 29},
    "site_n": {"ICMH": 137, "UHC": 92, "CC": 103},
    "sex_n": {"Male": 195, "Female": 137},
    "newborn_corrections": 9,
}
SITE_SHORT = {1: "ICMH", 2: "UHC", 3: "CC"}


class StopCondition(RuntimeError):
    """A handoff section-10 stop condition.  Never caught inside the pipeline."""


def stop(msg: str) -> None:
    raise StopCondition("[STOP] " + msg)


# --------------------------------------------------------------------------------------------- #
# Clinical definitions (kept identical to src/core/diagnosis.py::ARIDiagnostic and
# src/core/prism_breath_model.py::tensor_tachypnea_threshold)
# --------------------------------------------------------------------------------------------- #
def who_threshold(age_months: float) -> float:
    a = float(age_months)
    if not np.isfinite(a) or a < 0:
        stop(f"invalid age {age_months!r}")
    return 60.0 if a < 2 else (50.0 if a < 12 else 40.0)


def age_band(age_months: float) -> str:
    a = float(age_months)
    return "<2mo" if a < 2 else ("2-12mo" if a < 12 else "12-60mo")


# --------------------------------------------------------------------------------------------- #
# Hashing / provenance
# --------------------------------------------------------------------------------------------- #
def sha256_file(path: Path | str, bufsize: int = 16 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(bufsize)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def id_hash(ids: Iterable[str]) -> str:
    """Order-independent hash of a subject-ID set.  Duplicates are a STOP condition."""
    ids = [str(i) for i in ids]
    if len(ids) != len(set(ids)):
        dup = sorted({i for i in ids if ids.count(i) > 1})
        stop(f"duplicate subject IDs in a set to be hashed: {dup[:10]}")
    return sha256_text("\n".join(sorted(ids)))


def state_dict_sha256(sd) -> str:
    """Content hash of a torch state_dict (tensor bytes in key order), independent of zip metadata."""
    import torch  # local: keep this module importable without torch
    h = hashlib.sha256()
    for k in sorted(sd.keys()):
        v = sd[k]
        h.update(k.encode())
        if isinstance(v, torch.Tensor):
            t = v.detach().cpu().contiguous()
            h.update(str(t.dtype).encode()); h.update(str(tuple(t.shape)).encode())
            h.update(t.numpy().tobytes() if t.dtype != torch.bfloat16 else t.float().numpy().tobytes())
        else:
            h.update(repr(v).encode())
    return h.hexdigest()


def signal_name(subject_id: str, video_id: str) -> str:
    return f"Pediatric-RR_{subject_id}_{video_id}.npz"


def now_utc() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def git_info() -> Dict[str, str]:
    def _git(*args):
        try:
            return subprocess.run(["git", *args], cwd=str(ROOT), capture_output=True, text=True,
                                  check=True).stdout.strip()
        except Exception as e:  # pragma: no cover - git missing is itself worth recording
            return f"<git error: {e}>"
    return {"commit": _git("rev-parse", "HEAD"), "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
            "status_porcelain": _git("status", "--porcelain")}


def write_new(path: Path, text: str) -> None:
    """Write a NEW file; refuse to overwrite (handoff: never overwrite artifacts)."""
    path = Path(path)
    if path.exists():
        stop(f"refusing to overwrite existing artifact {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def write_new_json(path: Path, obj) -> None:
    write_new(path, json.dumps(obj, indent=2, sort_keys=False, default=str) + "\n")


def write_new_csv(path: Path, df: pd.DataFrame) -> None:
    write_new(path, df.to_csv(index=False, lineterminator="\n"))


def free_ram_gb() -> float:
    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]
    m = MEMORYSTATUSEX(); m.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.ullAvailPhys / 1024 ** 3


# --------------------------------------------------------------------------------------------- #
# ID-set assertions
# --------------------------------------------------------------------------------------------- #
def assert_same_ids(required: Iterable[str], observed: Sequence[str], ctx: str) -> None:
    observed = [str(x) for x in observed]
    req = {str(x) for x in required}
    if len(observed) != len(set(observed)):
        dup = sorted({x for x in observed if observed.count(x) > 1})
        stop(f"{ctx}: duplicate subject IDs observed: {dup[:10]}")
    obs = set(observed)
    if req != obs:
        stop(f"{ctx}: required/observed subject-ID sets differ: missing={sorted(req - obs)[:20]} "
             f"(n={len(req - obs)}), unexpected={sorted(obs - req)[:20]} (n={len(obs - req)})")


def assert_disjoint(a: Iterable[str], b: Iterable[str], ctx: str) -> None:
    inter = set(map(str, a)) & set(map(str, b))
    if inter:
        stop(f"{ctx}: sets must be disjoint but share {len(inter)} subject(s): {sorted(inter)[:20]}")


# --------------------------------------------------------------------------------------------- #
# Authoritative cohort table
# --------------------------------------------------------------------------------------------- #
def _read_json(p: Path):
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def load_cohort(check_expected: bool = True) -> pd.DataFrame:
    """One row per child: IDs, corrected age, site, sex, reference RR, WHO threshold, label.

    Sources and cross-checks:
      * subject/video IDs, age (Stata-sourced), RR and site from the five EXISTING outer-fold test
        manifests (data/organized/kfold_learned/fold*/test.json; each child appears in exactly one);
      * sex, facility code and the same age/RR re-read from the Mendeley Stata file, joined on
        video_id == filename and child_id == numeric part of subject_id.  Any disagreement STOPs.
    """
    rows = {}
    for k in range(N_FOLDS):
        for r in _read_json(KF / f"fold{k}" / "test.json"):
            sid = str(r["subject_id"])
            if sid in rows:
                stop(f"{sid} appears in more than one outer test fold")
            rows[sid] = {"subject_id": sid, "video_id": str(r["video_id"]), "outer_fold": k,
                         "age_months_manifest": r["age_months"], "age_source": r.get("age_source"),
                         "gt_rr_bpm": float(r["gt_rr_bpm"]), "site_id": r.get("site_id"),
                         "full_path": r.get("full_path"), "relative_path": r.get("relative_path")}
    man = pd.DataFrame(sorted(rows.values(), key=lambda d: d["subject_id"]))

    dta_raw = pd.read_stata(DTA, convert_categoricals=False)
    dta_lab = pd.read_stata(DTA, convert_categoricals=True)
    dta = pd.DataFrame({
        "video_id": dta_raw["filename"].astype(str), "child_id": dta_raw["child_id"].astype(int),
        "age_months": dta_raw["age"].astype(int), "rr_dta": dta_raw["respiratory_rate"].astype(float),
        "facility_code": dta_raw["facility_code"].astype(int), "sex": dta_lab["sex"].astype(str),
        "facility_label": dta_lab["facility_code"].astype(str), "rr_method": dta_lab["RR_method"].astype(str),
    })
    if dta["video_id"].duplicated().any():
        stop("duplicate filename in Stata metadata")
    d = man.merge(dta, on="video_id", how="outer", indicator=True, validate="one_to_one")
    if (d["_merge"] != "both").any():
        stop(f"manifest/Stata join mismatch: {d.loc[d['_merge'] != 'both', ['subject_id', 'video_id', '_merge']].to_dict('records')[:10]}")
    d = d.drop(columns="_merge")
    bad_child = d[d["subject_id"] != "ID-" + d["child_id"].astype(str)]
    if len(bad_child):
        stop(f"child_id/subject_id mismatch: {bad_child[['subject_id', 'child_id']].to_dict('records')[:10]}")
    bad_age = d[d["age_months"].astype(float) != d["age_months_manifest"].astype(float)]
    if len(bad_age):
        stop(f"manifest age != Stata age for {len(bad_age)} children: {bad_age[['subject_id', 'age_months', 'age_months_manifest']].to_dict('records')[:10]}")
    bad_rr = d[np.abs(d["rr_dta"] - d["gt_rr_bpm"]) > 1e-6]
    if len(bad_rr):
        stop(f"manifest RR != Stata RR for {len(bad_rr)} children")
    site_digit = d["site_id"].astype(str).str.extract(r"^(\d)\.")[0].astype(int)
    if (site_digit != d["facility_code"]).any():
        stop("manifest site_id disagrees with Stata facility_code")
    d["site"] = d["facility_code"].map(SITE_SHORT)
    d["threshold_bpm"] = d["age_months"].map(who_threshold)
    d["age_band"] = d["age_months"].map(age_band)
    d["gt_tachy"] = (d["gt_rr_bpm"] >= d["threshold_bpm"]).astype(int)
    d = d.drop(columns=["age_months_manifest", "rr_dta"]).sort_values("subject_id").reset_index(drop=True)
    if check_expected:
        check_cohort_expected(d)
    return d


def check_cohort_expected(d: pd.DataFrame) -> Dict[str, object]:
    got = {
        "n": int(len(d)), "unique_subjects": int(d["subject_id"].nunique()),
        "positives": int(d["gt_tachy"].sum()),
        "band_n": {b: int((d["age_band"] == b).sum()) for b in BANDS},
        "band_pos": {b: int(d.loc[d["age_band"] == b, "gt_tachy"].sum()) for b in BANDS},
        "site_n": {s: int((d["site"] == s).sum()) for s in ("ICMH", "UHC", "CC")},
        "sex_n": {s: int((d["sex"] == s).sum()) for s in ("Male", "Female")},
    }
    for key in ("n", "positives", "band_n", "band_pos", "site_n", "sex_n"):
        if got[key] != EXPECTED[key]:
            stop(f"cohort check failed for {key}: expected {EXPECTED[key]}, got {got[key]}")
    if got["unique_subjects"] != EXPECTED["n"]:
        stop("subject IDs are not unique")
    return got


# --------------------------------------------------------------------------------------------- #
# Outer folds (the five EXISTING subject-disjoint folds)
# --------------------------------------------------------------------------------------------- #
def load_outer_folds(cohort: pd.DataFrame | None = None) -> Dict[int, Dict[str, List[str]]]:
    cohort = load_cohort() if cohort is None else cohort
    allids = set(cohort["subject_id"])
    vid = dict(zip(cohort["subject_id"], cohort["video_id"]))
    folds: Dict[int, Dict[str, List[str]]] = {}
    test_count = {s: 0 for s in allids}
    for k in range(N_FOLDS):
        folds[k] = {}
        for role in ("train", "val", "test"):
            recs = _read_json(KF / f"fold{k}" / f"{role}.json")
            ids = [str(r["subject_id"]) for r in recs]
            for r in recs:
                if vid.get(str(r["subject_id"])) != str(r["video_id"]):
                    stop(f"fold{k}/{role}: video_id mismatch for {r['subject_id']}")
            if len(ids) != len(set(ids)):
                stop(f"fold{k}/{role}: duplicate rows")
            folds[k][role] = sorted(ids)
        tr, va, te = (set(folds[k][r]) for r in ("train", "val", "test"))
        assert_disjoint(tr, va, f"fold{k} train/val")
        assert_disjoint(tr, te, f"fold{k} train/test")
        assert_disjoint(va, te, f"fold{k} val/test")
        assert_same_ids(allids, sorted(tr | va | te), f"fold{k} train+val+test coverage")
        for s in te:
            test_count[s] += 1
        folds[k]["outer_train"] = sorted(tr | va)
    once = {s for s, c in test_count.items() if c != 1}
    if once:
        stop(f"{len(once)} subjects are not in exactly one outer test fold: {sorted(once)[:10]}")
    return folds


# --------------------------------------------------------------------------------------------- #
# Inner folds (frozen by rv2_make_inner_folds.py before any new metric is viewed)
# --------------------------------------------------------------------------------------------- #
INNER_MANIFEST = OUT / "inner_fold_manifest.csv"
INNER_FREEZE = OUT / "inner_fold_freeze.json"


def load_inner_folds() -> pd.DataFrame:
    if not INNER_MANIFEST.exists() or not INNER_FREEZE.exists():
        stop("inner folds are not frozen yet (run rv2_make_inner_folds.py)")
    frz = _read_json(INNER_FREEZE)
    if sha256_file(INNER_MANIFEST) != frz["inner_fold_manifest_sha256"]:
        stop("inner_fold_manifest.csv changed after it was frozen")
    return pd.read_csv(INNER_MANIFEST, dtype={"subject_id": str})


def inner_sets(k: int, j: int, outer: Dict[int, Dict[str, List[str]]], inner: pd.DataFrame) -> Dict[str, List[str]]:
    """ID sets for strict nested cross-fitting of inner fold j inside outer fold k.

    iv            inner-validation children (held out from BOTH the inner extractor and inner models)
    model_train   inner RespSalience optimisation set = outer-training population minus iv
    extr_opt      inner extractor optimisation set   = outer train.json minus iv
    extr_mon      inner extractor monitoring set     = outer val.json  minus iv (val loss only; the
                  frozen extractor protocol uses FINAL-epoch weights, so it never selects weights)
    extract       children whose signals the inner extractor must produce = outer-training population
    """
    sub = inner[inner["outer_fold"] == k]
    assert_same_ids(outer[k]["outer_train"], sub["subject_id"].tolist(), f"inner manifest outer{k} population")
    iv = sorted(sub.loc[sub["inner_fold"] == j, "subject_id"])
    rest = set(outer[k]["outer_train"]) - set(iv)
    sets = {
        "iv": iv,
        "model_train": sorted(rest),
        "extr_opt": sorted(set(outer[k]["train"]) - set(iv)),
        "extr_mon": sorted(set(outer[k]["val"]) - set(iv)),
        "extract": sorted(outer[k]["outer_train"]),
    }
    assert_disjoint(sets["iv"], sets["model_train"], f"outer{k}/inner{j} iv vs model_train")
    assert_disjoint(sets["iv"], sets["extr_opt"] + sets["extr_mon"], f"outer{k}/inner{j} iv vs extractor")
    assert_disjoint(outer[k]["test"], sets["extract"] + sets["model_train"], f"outer{k}/inner{j} outer-test leakage")
    return sets
