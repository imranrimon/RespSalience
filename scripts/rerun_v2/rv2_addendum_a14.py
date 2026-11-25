"""Addendum A14 (analysis_protocol_addendum_A14.yaml, deviation D28) -- SECONDARY, REPLICATION: A12's dose-response on
an independent neonatal cohort (ETNA, Aga Khan University Hospital Nairobi, Kenya; Coleman et al., Dryad
doi:10.5061/dryad.1c59zw3vb, CC0), registered BEFORE A12's result existed.

Infants under 2 months (WHO cut-off 60/min). Non-overlapping 60-s windows of the raw Masimo Rad-97 capnogram (~20 Hz)
and plethysmogram (62.5 Hz), on the device's shared clock. Reference rate: two independent breath-count rules on the
clean capnogram (peak detection; hysteresis crossings), averaged, in windows where both are valid and agree within
5/min and the capnogram is strong and regular. Up to 40 such windows per infant, evenly spaced through the recording.
Arm C (confirmatory replication): the capnogram as the input, A12's cells, read-outs and hypotheses exactly
(rv2_addendum_a12, imported unchanged). Arm P (descriptive): the plethysmogram as the input -- an indirect front end
whose breathing information is weak and varies naturally, like the camera's. Also the SNR profile of both inputs.

    python scripts/rerun_v2/rv2_addendum_a14.py            # step S45; CPU only (~1 h)
    ... --out <dir> --synthetic --draws N --n-boot N        (pre-freeze tests only; real outputs refuse them)
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np
import pandas as pd
from scipy import signal as ss

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import rv2_common as C               # noqa: E402
import rv2_addendum_a12 as A12       # noqa: E402  frozen A12 (commit 0b0e213): read-outs, cells, hypotheses

ADDENDUM = HERE / "analysis_protocol_addendum_A14.yaml"
ETNA = C.ROOT / "data" / "external_downloads" / "etna_coleman" / "dataset"
ZIP_SHA256 = None                    # recorded at run time from the downloaded archive (data/external_downloads/etna_coleman)
FS = 32.0
WIN = 60.0
N = int(FS * WIN)
AGE_MAX_WEEKS = 8.7                  # < 2 months
MAX_WINDOWS_PER_INFANT = 40
QC = {"p95_min": 15.0, "swing_min": 10.0, "min_breaths": 8, "rule_agreement": 5.0, "max_pause_s": 3.0,
      "max_interval_cv": 0.35, "coverage": 0.90, "max_gap_s": 1.0}


def adir(a) -> Path:
    return Path(a.out) / "addendum_A14"


def record_protocol(a) -> str:
    d = adir(a); d.mkdir(parents=True, exist_ok=True)
    dst, sha = d / ADDENDUM.name, C.sha256_file(ADDENDUM)
    if dst.exists():
        if C.sha256_file(dst) != sha:
            C.stop("analysis_protocol_addendum_A14.yaml differs from the copy used for earlier A14 outputs")
    else:
        shutil.copyfile(ADDENDUM, dst)
    return sha


# --------------------------------------------------------------------------------------------- #
# Reference rules on the clean capnogram (32 Hz, 60 s)
# --------------------------------------------------------------------------------------------- #
def peak_rule(x):
    lo, hi = np.percentile(x, [5, 95])
    xs = np.convolve(x, np.ones(5) / 5, mode="same")
    pk, _ = ss.find_peaks(xs, prominence=max(3.0, 0.3 * (hi - lo)), distance=int(0.35 * FS))
    return (60.0 / np.median(np.diff(pk) / FS) if len(pk) >= QC["min_breaths"] else np.nan), pk


def hysteresis_rule(x):
    """A breath = CO2 falls below lo + 0.3 * swing (inspiration), then rises above lo + 0.6 * swing (expiration)."""
    lo, hi = np.percentile(x, [5, 95])
    a, b = lo + 0.3 * (hi - lo), lo + 0.6 * (hi - lo)
    state, on = ("high" if x[0] > b else "low"), []
    for i, v in enumerate(x):
        if state == "high" and v < a:
            state = "low"
        elif state == "low" and v > b:
            state = "high"; on.append(i)
    on = np.asarray(on)
    return (60.0 / np.median(np.diff(on) / FS) if len(on) >= QC["min_breaths"] else np.nan), on


def reference(x):
    """(rate or nan, reason). The window qualifies only if the capnogram is strong and regular and both rules agree."""
    lo, hi = np.percentile(x, [5, 95])
    if hi < QC["p95_min"] or hi - lo < QC["swing_min"]:
        return np.nan, "weak capnogram"
    a, _ = peak_rule(x); b, on = hysteresis_rule(x)
    if not (np.isfinite(a) and np.isfinite(b)):
        return np.nan, "too few breaths"
    iv = np.diff(on) / FS
    if iv.max() > QC["max_pause_s"]:
        return np.nan, "pause"
    if iv.std() / iv.mean() > QC["max_interval_cv"]:
        return np.nan, "irregular"
    if abs(a - b) > QC["rule_agreement"]:
        return np.nan, "rules disagree"
    return 0.5 * (a + b), "ok"


# --------------------------------------------------------------------------------------------- #
def read_series(path, tcol, vcol):
    d = pd.read_csv(path)
    t = pd.to_timedelta(d[tcol]).dt.total_seconds().to_numpy()
    t = t + 86400 * np.cumsum(np.diff(t, prepend=t[0]) < -40000)        # midnight wrap
    return t, d[vcol].to_numpy(float)


def on_grid(t, y, w0, fs_native):
    m = (t >= w0) & (t < w0 + WIN)
    if m.sum() < QC["coverage"] * fs_native * WIN or np.max(np.diff(t[m])) > QC["max_gap_s"]:
        return None
    return np.interp(w0 + np.arange(N) / FS, t[m], y[m])


def build(log):
    demo = pd.read_csv(ETNA / "Coleman-2021-ETNA-DemographicData.csv")
    age_col = [c for c in demo.columns if "chronological" in c.lower()][0]
    rows, Xc, Xp = [], [], []
    for pt, age in zip(demo.PTID.astype(int), demo[age_col].astype(float)):
        if age >= AGE_MAX_WEEKS:
            rows.append({"ptid": pt, "age_weeks": age, "excluded": "age >= 2 months"}); continue
        tc, yc = read_series(ETNA / "Data" / "Raw" / f"PTID{pt:03d}_Capnography.csv", "CO2 Time", "CO2")
        tp, yp = read_series(ETNA / "Data" / "Raw" / f"PTID{pt:03d}_Pleth.csv", "Pleth Time", "Pleth")
        t0 = max(tc[0], tp[0]); t1 = min(tc[-1], tp[-1])
        cand, reasons = [], {}
        for w0 in np.arange(t0, t1 - WIN, WIN):
            c = on_grid(tc, yc, w0, 20.0)
            if c is None:
                reasons["capnogram gap"] = reasons.get("capnogram gap", 0) + 1; continue
            rr, why = reference(c)
            if not np.isfinite(rr):
                reasons[why] = reasons.get(why, 0) + 1; continue
            p = on_grid(tp, yp, w0, 62.5)
            if p is None:
                reasons["pleth gap"] = reasons.get("pleth gap", 0) + 1; continue
            cand.append((w0 - t0, rr, c, p))
        k = len(cand)
        pick = sorted(set(np.round(np.linspace(0, k - 1, MAX_WINDOWS_PER_INFANT)).astype(int))) if k > MAX_WINDOWS_PER_INFANT \
            else list(range(k))
        for i in pick:
            w, rr, c, p = cand[i]
            Xc.append(c); Xp.append(p)
            rows.append({"ptid": pt, "age_weeks": age, "excluded": "", "window_start_s": w, "rr_reference": rr})
        log(f"[A14] PTID{pt:03d}: {k} qualifying windows, {len(pick)} used; rejected {reasons}")
    W = pd.DataFrame(rows)
    used = W[W.excluded == ""].reset_index(drop=True)
    return used, np.asarray(Xc, np.float32), np.asarray(Xp, np.float32), W[W.excluded != ""]


def synth(log):
    X, rec, rr = A12.synth_belt()
    used = pd.DataFrame({"ptid": rec, "age_weeks": 1.0, "excluded": "", "window_start_s": 0.0, "rr_reference": rr})
    rng = np.random.default_rng(3)
    return used, X, (X + rng.standard_normal(X.shape) * 2.0).astype(np.float32), used.iloc[:0]


# --------------------------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(C.OUT))
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--draws", type=int, default=A12.N_DRAWS)
    ap.add_argument("--n-boot", type=int, default=A12.N_BOOT)
    ap.add_argument("--cells", default="")
    a = ap.parse_args()
    real = Path(a.out).resolve() == C.OUT.resolve()
    if real and (a.synthetic or a.draws != A12.N_DRAWS or a.n_boot != A12.N_BOOT or a.cells):
        C.stop("real outputs refuse every override (synthetic, draws, n-boot, cells)")
    t0 = time.time(); log = lambda s: print(s, flush=True)
    sha = record_protocol(a)
    archive = C.ROOT / "data" / "external_downloads" / "etna_coleman" / "doi_10_5061_dryad_1c59zw3vb__v20211003.zip"
    archive_sha = C.sha256_file(archive) if (not a.synthetic and archive.exists()) else ""
    used, Xc, Xp, excl = synth(log) if a.synthetic else build(log)
    rec, rr = used.ptid.astype(str).to_numpy(), used.rr_reference.to_numpy(float)
    if len(used) == 0 or not (np.isfinite(Xc).all() and np.isfinite(Xp).all()):
        C.stop("A14: no usable windows, or non-finite inputs")
    C.write_new_csv(adir(a) / "windows.csv", used)
    C.write_new_csv(adir(a) / "excluded_infants.csv", excl if len(excl) else pd.DataFrame(columns=["ptid"]))
    log(f"[A14] {len(used)} windows from {used.ptid.nunique()} infants; tachypneic windows {int((rr >= 60).sum())} "
        f"in {used[rr >= 60].ptid.nunique()} infants ({time.time() - t0:.0f} s)")
    prof = []
    for arm, X in (("capnogram", Xc), ("plethysmogram", Xp)):
        snr = np.array([A12.snr_db(x, FS, r) for x, r in zip(X, rr)])
        per = pd.DataFrame({"ptid": rec, "snr": snr}).groupby("ptid").snr.median()
        prof.append({"input": arm, "windows": len(snr), "median_snr_db": float(np.nanmedian(snr)),
                     "sd_snr_db_across_infants": float(per.std(ddof=1)),
                     "spearman_snr_vs_rate_windows": float(pd.Series(snr).corr(pd.Series(rr), method="spearman"))})
    C.write_new_csv(adir(a) / "reliability_profile.csv", pd.DataFrame(prof))
    cells = [c for c in A12.CELLS if not a.cells or c[0] in a.cells.split(",")]
    results, mf = {}, []
    for arm, X in (("C_capnogram", Xc), ("P_plethysmogram", Xp)):
        S, R, H = A12.dose_response((X, rec, rr), cells, a.draws, a.n_boot, log)
        C.write_new_csv(adir(a) / f"dose_response_{arm}.csv", R)
        C.write_new_csv(adir(a) / f"hypotheses_{arm}.csv", H if len(H) else pd.DataFrame(columns=["hypothesis"]))
        C.write_new_csv(adir(a) / f"window_scores_{arm}.csv", S)
        results[arm] = H.to_dict("records") if len(H) else []
        role = "confirmatory replication" if arm.startswith("C") else "descriptive"
        mf += [{"claim_id": f"A14|{arm}|{r.cell}", "analysis": f"addendum A14 ETNA dose-response ({role})",
                "method": "A12 read-outs (ROCKET + ridge on rate vs indicator), infant-cluster bootstrap",
                "metric": "delta_auroc_decision_minus_regression", "value": r.delta, "ci_low": r.ci_low, "ci_high": r.ci_high,
                "n": len(rr), "p_value": np.nan, "source_table": f"addendum_A14/dose_response_{arm}.csv"} for r in R.itertuples()]
        mf += [{"claim_id": f"A14|{arm}|{r.hypothesis}", "analysis": f"addendum A14 ETNA hypothesis ({role})",
                "method": f"contrast with {r.reference}; one-sided infant-cluster bootstrap, Holm", "metric": "delta_contrast",
                "value": r.contrast, "ci_low": r.ci_low, "ci_high": r.ci_high, "n": len(rr), "p_value": r.p_holm,
                "source_table": f"addendum_A14/hypotheses_{arm}.csv"} for r in (H.itertuples() if len(H) else [])]
    C.write_new_json(adir(a) / "summary.json", {
        "windows": int(len(used)), "infants": int(used.ptid.nunique()), "tachypneic_windows": int((rr >= 60).sum()),
        "tachypneic_infants": int(used[rr >= 60].ptid.nunique()), "archive_sha256": archive_sha,
        "hypotheses": results, "reliability": prof, "synthetic": bool(a.synthetic),
        "minutes": round((time.time() - t0) / 60, 1), "finished_utc": C.now_utc()})
    M = pd.DataFrame(mf)
    M["age_band"] = "<2mo"; M["cohort"] = "ETNA (Kenya) neonates"
    M["script_commit"] = C.git_info()["commit"]; M["addendum_sha256"] = sha
    M["figure_or_table_target"] = "mechanism section (supplement)"
    C.write_new_csv(adir(a) / "results_manifest_addendum_A14.csv", M)
    log(f"[A14] done ({(time.time() - t0) / 60:.1f} min)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
