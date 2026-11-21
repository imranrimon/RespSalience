"""Addendum A3 (leave-one-site-out) helpers: frozen site splits, ID sets and PRISM manifests.

For each held-out site s in {CC, ICMH, UHC}:
  test      children of site s (never seen by the site-s extractor or by any site-s model)
  pool      every other child (the training population)
  extr_mon  ~15% of the pool, stratified by age band x tachypnea: within a stratum, children ordered by
            SHA-256("rv2-loso-v1|{s}|{subject_id}"); the first round(0.15 n) are monitoring children
            (extractor validation loss only, weights are final-epoch; PRISM checkpoint selection, as val.json)
  extr_opt  pool minus extr_mon (extractor and PRISM optimisation, as train.json)
  model_train (RespSalience) = the whole pool (as the primary role trains on the whole outer-training population)
  extract   all 332 children
Labels of pool children are used only to stratify the monitoring split (as the frozen inner folds do).

    python scripts/rerun_v2/rv2_loso.py freeze      # writes the split manifest + freeze record (once)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rv2_common as C  # noqa: E402

SITES = ("CC", "ICMH", "UHC")
SALT = "rv2-loso-v1"
MON_FRACTION = 0.15
STRATUM_ORDER = [("<2mo", 1), ("<2mo", 0), ("2-12mo", 1), ("2-12mo", 0), ("12-60mo", 1), ("12-60mo", 0)]
LOSO_SIG_ROOT = C.ROOT / "data" / "pedrr_signals_learned_loso"      # loso_{site}/
MANIFEST = C.OUT / "loso_split_manifest.csv"
FREEZE = C.OUT / "loso_split_freeze.json"
PRISM_MANIFEST_ROOT = C.OUT / "loso_manifests"                      # loso_{site}/{train,val,test}.json


def make_splits(cohort: pd.DataFrame) -> pd.DataFrame:
    if sorted(cohort["site"].unique()) != sorted(SITES):
        C.stop(f"cohort sites {sorted(cohort['site'].unique())} differ from {SITES}")
    lab = cohort.set_index("subject_id"); rows = []
    for s in SITES:
        pool = sorted(cohort.loc[cohort["site"] != s, "subject_id"])
        for sid in sorted(cohort.loc[cohort["site"] == s, "subject_id"]):
            rows.append({"held_out_site": s, "subject_id": sid, "role": "test"})
        for band, y in STRATUM_ORDER:
            mem = [x for x in pool if lab.at[x, "age_band"] == band and int(lab.at[x, "gt_tachy"]) == y]
            mem.sort(key=lambda x: C.sha256_text(f"{SALT}|{s}|{x}"))
            n_mon = int(round(MON_FRACTION * len(mem)))
            for i, x in enumerate(mem):
                rows.append({"held_out_site": s, "subject_id": x, "role": "extr_mon" if i < n_mon else "extr_opt",
                             "stratum": f"{band}|tachy={y}", "order_key": C.sha256_text(f"{SALT}|{s}|{x}")})
    man = pd.DataFrame(rows).sort_values(["held_out_site", "subject_id"]).reset_index(drop=True)
    for s in SITES:
        g = man[man["held_out_site"] == s]
        C.assert_same_ids(cohort["subject_id"], g["subject_id"].tolist(), f"loso {s}: every child exactly once")
    return man


def freeze() -> int:
    cohort = C.load_cohort()
    man = make_splits(cohort)
    lab = cohort.set_index("subject_id")
    summ = []
    for (s, role), g in man.groupby(["held_out_site", "role"]):
        rec = {"held_out_site": s, "role": role, "n": len(g), "positives": int(lab.loc[g["subject_id"], "gt_tachy"].sum())}
        for b in C.BANDS:
            gb = lab.loc[g["subject_id"]]; gb = gb[gb["age_band"] == b]
            rec[f"n_{b}"] = len(gb); rec[f"pos_{b}"] = int(gb["gt_tachy"].sum())
        summ.append(rec)
    C.write_new_csv(MANIFEST, man)
    C.write_new_csv(C.OUT / "loso_split_summary.csv", pd.DataFrame(summ))
    C.write_new_json(FREEZE, {"frozen_utc": C.now_utc(), "loso_split_manifest_sha256": C.sha256_file(MANIFEST),
                              "salt": SALT, "mon_fraction": MON_FRACTION, "stratum_order": STRATUM_ORDER, "sites": SITES,
                              "statement": "Leave-one-site-out splits frozen before any rerun_cleanouter_v2 model was trained "
                                           "or any clean metric was computed (addendum A3).",
                              "git": C.git_info()["commit"]})
    print(pd.DataFrame(summ).to_string(index=False))
    return 0


def load_splits() -> pd.DataFrame:
    if not MANIFEST.exists() or not FREEZE.exists():
        C.stop("leave-one-site-out splits are not frozen (python scripts/rerun_v2/rv2_loso.py freeze)")
    if C.sha256_file(MANIFEST) != json.load(open(FREEZE, encoding="utf-8"))["loso_split_manifest_sha256"]:
        C.stop("loso_split_manifest.csv changed after it was frozen")
    return pd.read_csv(MANIFEST, dtype={"subject_id": str})


def loso_sets(site: str, cohort: pd.DataFrame, man: pd.DataFrame) -> dict:
    if site not in SITES:
        C.stop(f"unknown site {site}")
    g = man[man["held_out_site"] == site]
    test = sorted(g.loc[g["role"] == "test", "subject_id"])
    opt = sorted(g.loc[g["role"] == "extr_opt", "subject_id"]); mon = sorted(g.loc[g["role"] == "extr_mon", "subject_id"])
    C.assert_same_ids(test, cohort.loc[cohort["site"] == site, "subject_id"].tolist(), f"loso {site}: test = site children")
    C.assert_disjoint(test, opt + mon, f"loso {site}: held-out site child in the training pool")
    C.assert_disjoint(opt, mon, f"loso {site}: optimisation vs monitoring")
    pool = sorted(opt + mon)
    roles = {x: "extr_opt" for x in opt} | {x: "extr_mon" for x in mon} | {x: "test" for x in test}
    extract = sorted(cohort["subject_id"])
    C.assert_same_ids(extract, list(roles), f"loso {site}: roles cover all children")
    return {"site": site, "test": test, "opt": opt, "mon": mon, "pool": pool, "extract": extract, "roles": roles}


def write_prism_manifests(site: str, cohort: pd.DataFrame, man: pd.DataFrame) -> dict:
    """PRISM manifests for held-out site s (train = extr_opt, val = extr_mon, test = site), built from the frozen
    fold test manifests (each child appears in exactly one). Written once; later calls verify the content."""
    entries = {}
    for k in range(C.N_FOLDS):
        for e in json.load(open(C.KF / f"fold{k}" / "test.json", encoding="utf-8")):
            sid = str(e["subject_id"])
            if sid in entries:
                C.stop(f"{sid} appears in two fold test manifests")
            entries[sid] = e
    C.assert_same_ids(cohort["subject_id"], list(entries), "fold test manifests cover the 332 children")
    S = loso_sets(site, cohort, man)
    d = PRISM_MANIFEST_ROOT / f"loso_{site}"; d.mkdir(parents=True, exist_ok=True)
    paths = {}
    for role, ids in (("train", S["opt"]), ("val", S["mon"]), ("test", S["test"])):
        p = d / f"{role}.json"
        text = json.dumps([entries[i] for i in ids], indent=2)
        if p.exists():
            if p.read_text(encoding="utf-8") != text:
                C.stop(f"{p} exists with different content")
        else:
            p.write_text(text, encoding="utf-8")
        paths[role] = p
    return paths


if __name__ == "__main__":
    if sys.argv[1:] == ["freeze"]:
        raise SystemExit(freeze())
    print(__doc__)
    raise SystemExit(2)
