"""Addendum A15 (analysis_protocol_addendum_A15.yaml, deviation D29) -- EXPLORATORY, INNER FOLDS ONLY: the youngest
band's alert rule. No outer-test prediction, signal or label is read.

Inputs: the registered inner out-of-fold ensemble scores (predictions/inner_oof/inner_oof_ensemble_full_6seed.csv; for
each outer fold, every outer-training child scored by the inner model that did not train on it) and each child's inner
flow waveform (the inner extractor of the inner fold in which the child is 'inner_val').
Rules, each fitted on three inner folds of an outer fold and applied to the fourth (leave-one-inner-fold-out):
  R0  the registered rule: per band, the largest score cut-off whose sensitivity is >= 0.70 (pooled cut-off if the
      band has < 5 positives);
  R1  one model across the three WHO cut-offs: logistic regression of tachypnea on logit(score) with a common slope and
      one intercept per band; per band, the largest cut-off whose MODEL-based sensitivity (sum of fitted probabilities
      above the cut-off over their total, over the band's fitting children) is >= 0.70 -- the youngest band borrows the
      slope from the others;
  R2  R0, plus an alert for every child under 2 months whose FFT-argmax rate (the frozen F6 rule,
      acquisition_limit_probe.analyse_signal, 0.15-1.80 Hz) is >= 60.
Outcome: sensitivity and specificity per band and pooled over the 1,328 held-out decisions (each child once per outer
fold), with child-cluster bootstrap intervals, and the paired differences R1 - R0 and R2 - R0. Descriptive.

    python scripts/rerun_v2/rv2_addendum_a15.py           # step S46; CPU, minutes
    ... --out <dir> --synthetic --n-boot N                 (pre-freeze tests only; real outputs refuse them)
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import rv2_common as C                       # noqa: E402

ADDENDUM = HERE / "analysis_protocol_addendum_A15.yaml"
SEED = 20261125
OOF = C.OUT / "predictions" / "inner_oof" / "inner_oof_ensemble_full_6seed.csv"
BANDS = ("<2mo", "2-12mo", "12-60mo")
TARGET_SENS, MIN_POS = 0.70, 5
FFT_ARGS = (0.15, 1.80, 0.10, 3.0, 3)       # the frozen F6 call
N_BOOT = 2000


def adir(a) -> Path:
    return Path(a.out) / "addendum_A15"


def record_protocol(a) -> str:
    d = adir(a); d.mkdir(parents=True, exist_ok=True)
    dst, sha = d / ADDENDUM.name, C.sha256_file(ADDENDUM)
    if dst.exists():
        if C.sha256_file(dst) != sha:
            C.stop("analysis_protocol_addendum_A15.yaml differs from the copy used for earlier A15 outputs")
    else:
        shutil.copyfile(ADDENDUM, dst)
    return sha


def load(synthetic: bool):
    if synthetic:
        rng = np.random.default_rng(5); rows = []
        for k in range(5):
            for i in range(264):
                b = BANDS[rng.choice(3, p=[0.12, 0.4, 0.48])]; thr = {"<2mo": 60, "2-12mo": 50, "12-60mo": 40}[b]
                y = rng.random() < 0.26; s = 1 / (1 + np.exp(-(2.2 * y - 1.4 + rng.normal(0, 1))))
                rows.append({"subject_id": f"S{i}", "video_id": "v", "outer_fold": k, "inner_fold": i % 4, "age_band": b,
                             "threshold_bpm": float(thr), "gt_tachy": int(y), "tachy_score": s,
                             "fft_bpm": float(rng.normal(70 if y else 45, 15))})
        return pd.DataFrame(rows)
    import acquisition_limit_probe as AL                 # frozen F6 detection rule (imported, not copied)
    o = pd.read_csv(OOF, dtype={"subject_id": str, "video_id": str})
    need = {"subject_id", "video_id", "outer_fold", "age_band", "threshold_bpm", "gt_tachy", "tachy_score"}
    if need - set(o.columns) or len(o) != 1328:
        C.stop("A15: the inner out-of-fold file is not the expected 1,328-row registered table")
    where, flows = {}, {}
    for k in range(C.N_FOLDS):
        for j in range(4):
            dd = C.INNER_SIG_ROOT / f"outer{k}_inner{j}"
            for f in sorted(dd.glob("*.npz")):
                z = np.load(f, allow_pickle=False)
                if str(z["rv2_scope"]) == "inner_val":
                    key = (k, str(z["subject_id"]), str(z["video_id"]))
                    if key in where:
                        C.stop(f"A15: {key} is inner_val in two inner folds")
                    where[key] = j; flows[key] = np.asarray(z["flow"], float)
    o["inner_fold"] = [where.get((int(r.outer_fold), r.subject_id, r.video_id), -1) for r in o.itertuples()]
    if (o.inner_fold < 0).any():
        C.stop(f"A15: {int((o.inner_fold < 0).sum())} inner predictions have no inner_val waveform")
    o["fft_bpm"] = [AL.analyse_signal(flows[(int(r.outer_fold), r.subject_id, r.video_id)], 0.0, *FFT_ARGS)["argmax_bpm"]
                    for r in o.itertuples()]
    return o


def cut_r0(fit: pd.DataFrame) -> dict:
    """The registered rule (analysis_protocol_frozen.yaml, operating_point)."""
    def largest(sub):
        y, s = sub.gt_tachy.to_numpy().astype(bool), sub.tachy_score.to_numpy()
        for c in np.sort(np.unique(s))[::-1]:
            if np.mean(s[y] >= c) >= TARGET_SENS:
                return float(c)
        return float(s.min())
    pooled = largest(fit)
    return {b: (largest(fit[fit.age_band == b]) if fit[fit.age_band == b].gt_tachy.sum() >= MIN_POS else pooled)
            for b in BANDS}


def cut_r1(fit: pd.DataFrame) -> dict:
    from sklearn.linear_model import LogisticRegression
    s = np.clip(fit.tachy_score.to_numpy(), 1e-6, 1 - 1e-6)
    X = np.column_stack([np.log(s / (1 - s))] + [(fit.age_band == b).to_numpy(float) for b in BANDS])
    m = LogisticRegression(C=1e6, fit_intercept=False, max_iter=5000).fit(X, fit.gt_tachy.to_numpy())
    p = m.predict_proba(X)[:, 1]
    out = {}
    for b in BANDS:
        sel = (fit.age_band == b).to_numpy(); sb, pb = fit.tachy_score.to_numpy()[sel], p[sel]
        out[b] = float(sb.min())
        for c in np.sort(np.unique(sb))[::-1]:
            if pb[sb >= c].sum() / pb.sum() >= TARGET_SENS:
                out[b] = float(c); break
    return out


def decisions(o: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for k in sorted(o.outer_fold.unique()):
        ok = o[o.outer_fold == k]
        for j in sorted(ok.inner_fold.unique()):
            fit, ev = ok[ok.inner_fold != j], ok[ok.inner_fold == j]
            c0, c1 = cut_r0(fit), cut_r1(fit)
            th0 = ev.age_band.map(c0).to_numpy(); th1 = ev.age_band.map(c1).to_numpy()
            r0 = ev.tachy_score.to_numpy() >= th0
            r2 = r0 | ((ev.age_band == "<2mo").to_numpy() & (ev.fft_bpm.to_numpy() >= 60))
            rows.append(ev.assign(R0=r0.astype(int), R1=(ev.tachy_score.to_numpy() >= th1).astype(int), R2=r2.astype(int),
                                  cut_R0=th0, cut_R1=th1))
    return pd.concat(rows, ignore_index=True)


def summarise(Dd: pd.DataFrame, n_boot: int) -> pd.DataFrame:
    ids = Dd.subject_id.to_numpy() + "|" + Dd.video_id.to_numpy()
    uniq = np.unique(ids); rows_of = {u: np.flatnonzero(ids == u) for u in uniq}
    rng = np.random.default_rng([SEED, 50])
    boots = [np.concatenate([rows_of[u] for u in rng.choice(uniq, len(uniq), replace=True)]) for _ in range(n_boot)]
    out = []
    for b in BANDS + ("pooled",):
        sel = np.ones(len(Dd), bool) if b == "pooled" else (Dd.age_band == b).to_numpy()
        y = Dd.gt_tachy.to_numpy().astype(bool)

        def ss(ix, rule):
            m = sel[ix]; yy, aa = y[ix][m], Dd[rule].to_numpy()[ix][m].astype(bool)
            return (aa[yy].mean() if yy.any() else np.nan), ((~aa[~yy]).mean() if (~yy).any() else np.nan)
        full = np.arange(len(Dd))
        for rule in ("R0", "R1", "R2"):
            se, sp = ss(full, rule)
            bs = np.array([ss(ix, rule) for ix in boots]); r = {"age_band": b, "rule": rule, "n_decisions": int(sel.sum()),
                                                                "n_positive": int((sel & y).sum()), "sens": se, "spec": sp,
                                                                "sens_ci": f"[{np.nanpercentile(bs[:, 0], 2.5):.3f}, {np.nanpercentile(bs[:, 0], 97.5):.3f}]",
                                                                "spec_ci": f"[{np.nanpercentile(bs[:, 1], 2.5):.3f}, {np.nanpercentile(bs[:, 1], 97.5):.3f}]"}
            if rule != "R0":
                d0 = np.array([ss(ix, "R0") for ix in boots]); dd = bs - d0
                se0, sp0 = ss(full, "R0")
                r.update({"sens_minus_R0": se - se0, "spec_minus_R0": sp - sp0,
                          "sens_diff_ci": f"[{np.nanpercentile(dd[:, 0], 2.5):.3f}, {np.nanpercentile(dd[:, 0], 97.5):.3f}]",
                          "spec_diff_ci": f"[{np.nanpercentile(dd[:, 1], 2.5):.3f}, {np.nanpercentile(dd[:, 1], 97.5):.3f}]"})
            out.append(r)
    return pd.DataFrame(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(C.OUT))
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    a = ap.parse_args()
    real = Path(a.out).resolve() == C.OUT.resolve()
    if real and (a.synthetic or a.n_boot != N_BOOT):
        C.stop("real outputs refuse every override (synthetic, n-boot)")
    t0 = time.time()
    sha = record_protocol(a)
    o = load(a.synthetic)
    Dd = decisions(o)
    S = summarise(Dd, a.n_boot)
    C.write_new_csv(adir(a) / "inner_decisions.csv", Dd.drop(columns=[c for c in ("signal_path",) if c in Dd.columns]))
    C.write_new_csv(adir(a) / "rules_inner_loo.csv", S)
    C.write_new_json(adir(a) / "summary.json", {"n_decisions": int(len(Dd)), "rules": S.to_dict("records"),
                                                "synthetic": bool(a.synthetic), "minutes": round((time.time() - t0) / 60, 1),
                                                "finished_utc": C.now_utc()})
    M = pd.DataFrame([{"claim_id": f"A15|{r.rule}|{r.age_band}|{m}", "analysis": "addendum A15 youngest-band rules (exploratory, inner folds)",
                       "method": "leave-one-inner-fold-out; child-cluster bootstrap", "metric": m, "value": getattr(r, m),
                       "ci_low": np.nan, "ci_high": np.nan, "n": r.n_decisions, "age_band": r.age_band, "p_value": np.nan,
                       "source_table": "addendum_A15/rules_inner_loo.csv"} for r in S.itertuples() for m in ("sens", "spec")])
    M["cohort"] = "Pediatric-RR inner folds"; M["script_commit"] = C.git_info()["commit"]; M["addendum_sha256"] = sha
    M["figure_or_table_target"] = "exploratory (supplement)"
    C.write_new_csv(adir(a) / "results_manifest_addendum_A15.csv", M)
    print(f"[A15] done ({(time.time() - t0) / 60:.1f} min)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
