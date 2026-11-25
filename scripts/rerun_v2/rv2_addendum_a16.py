"""Addendum A16 (analysis_protocol_addendum_A16.yaml, deviation D30) -- EXPLORATORY, INNER FOLDS ONLY: speed
augmentation of the RespSalience read-out for the high-rate blind spot. No outer-test prediction, signal or label is read.

The read-out is trained as registered (rv2_train_salience.py: plan, signals, network, target, seeding, 70 epochs, batch
16, Adam 1e-3 / 1e-4, all imported unchanged), with one change in the training loop: each training waveform, with
probability 0.5 in each epoch, is replaced by a sped-up copy -- time compressed by s ~ U(1, min(2, 88 / rate)),
mirror-extended back to 57.6 s, re-filtered and re-standardised by the registered prep() -- whose target is the
Gaussian at rate x s. The augmentation draws come from their own generator, so with augmentation off the fit is the
registered one; a built-in check reproduces the registered inner fit outer0_inner0 seed 0 exactly before any augmented
fit runs. 20 inner folds x 6 seeds = 120 fits, predicting each inner-validation child as registered.

Analysis: the augmented and the registered inner out-of-fold ensembles (mean of the 6 seeds), each through A15's
leave-one-inner-fold-out rules R0 (registered per-band rule) and R1 (one model across the cut-offs), and the regression
rule (estimated rate >= the WHO cut-off); per band sensitivity, specificity and AUROC, detection and bias at rates >= 60,
paired differences with child-cluster bootstrap intervals. Descriptive.

    python scripts/rerun_v2/rv2_addendum_a16.py train      # GPU; waits for >= 4 GB free RAM; ~45 min
    python scripts/rerun_v2/rv2_addendum_a16.py analyze    # CPU, minutes
    python scripts/rerun_v2/rv2_addendum_a16.py unittest   # CPU, seconds (the speed-up transform)
    ... --out <dir> --folds k:j,.. --seeds s,.. --n-boot N  (pre-freeze tests only; real outputs refuse them)
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import numpy as np                      # noqa: E402
import pandas as pd                     # noqa: E402
import rv2_common as C                  # noqa: E402

ADDENDUM = HERE / "analysis_protocol_addendum_A16.yaml"
SEED = 20261125
P_AUG, S_MAX, RATE_CAP, S_MIN_EFFECT = 0.5, 2.0, 88.0, 1.05
SEEDS = (0, 1, 2, 3, 4, 5)
CHECK = (0, 0, 0)                       # outer, inner, seed of the reproduction check
MIN_FREE_RAM_GB = 4.0
N_BOOT = 2000
BANDS = ("<2mo", "2-12mo", "12-60mo")


def adir(a) -> Path:
    return Path(a.out) / "addendum_A16"


def model_root(a) -> Path:
    return Path(a.out) / "models" / "a16_speedaug"


def record_protocol(a) -> str:
    d = adir(a); d.mkdir(parents=True, exist_ok=True)
    dst, sha = d / ADDENDUM.name, C.sha256_file(ADDENDUM)
    if dst.exists():
        if C.sha256_file(dst) != sha:
            C.stop("analysis_protocol_addendum_A16.yaml differs from the copy used for earlier A16 outputs")
    else:
        shutil.copyfile(ADDENDUM, dst)
    return sha


def speed_up(x: np.ndarray, s: float) -> np.ndarray:
    """A waveform whose breathing is s times faster: the 57.6-s window compressed in time by s (linear interpolation of
    the first N/s seconds' worth onto the whole), mirror-extended back to N samples, then the registered prep()."""
    import train_resp_salience_ssl as RS
    n = RS.N
    m = int(np.floor((n - 1) / s)) + 1
    xc = np.interp(np.arange(m) * s, np.arange(n), x)
    reps = int(np.ceil(n / m)) + 1
    ext = np.concatenate([xc if i % 2 == 0 else xc[::-1] for i in range(reps)])[:n]
    return RS.prep(ext)


# --------------------------------------------------------------------------------------------- #
def fit(k, j, seed, cohort, outer, inner, p_aug, out_root: Path, log):
    import torch
    import torch.nn as nn
    import rv2_train_salience as T          # frozen trainer: plan and signal loading, constants (imported, unchanged)
    import train_resp_salience_ssl as RS
    from rv2_signal_gate import require_gate
    plan = T.fit_plan("inner", k, j, cohort, outer, inner)
    out = out_root / plan["scope"] / f"seed{seed}"
    if (out / "DONE.json").exists():
        return out
    if out.exists():
        C.stop(f"A16: {out} exists without DONE.json; move it aside before retrying")
    require_gate(plan["gate"], plan["scope"])
    t0 = time.time()
    Xtr, _ = T.load_signals(plan["train"], plan["sig_dir"], plan["scope"], cohort)
    Xte, mte = T.load_signals(plan["pred"], plan["sig_dir"], plan["scope"], cohort)
    coh = cohort.set_index("subject_id")
    rtr = np.array([float(coh.at[s, "gt_rr_bpm"]) for s in plan["train"]])
    Ytr = np.stack([RS.gauss(r) for r in rtr])
    dev = RS.DEV
    RS.set_seed(seed, deterministic=True)
    enc, head = RS.Encoder().to(dev), RS.SalHead().to(dev)
    opt = torch.optim.Adam(list(enc.parameters()) + list(head.parameters()), T.LR, weight_decay=T.WD)
    lf = nn.BCELoss()
    Xtr_t, Ytr_t, Xte_t = (torch.tensor(Xtr, device=dev), torch.tensor(Ytr, device=dev), torch.tensor(Xte, device=dev))
    aug = np.random.default_rng([SEED, k, j, seed])     # separate from the registered shuffle RNG
    idx = np.arange(len(Xtr_t)); n_aug = 0
    for ep in range(T.EPOCHS):
        enc.train(); head.train(); np.random.shuffle(idx)
        for i in range(0, len(idx), T.BATCH):
            b = idx[i:i + T.BATCH]
            if p_aug > 0:
                xb, yb = Xtr[b].copy(), Ytr[b].copy()
                for q, ii in enumerate(b):
                    smax = min(S_MAX, RATE_CAP / rtr[ii])
                    if smax > S_MIN_EFFECT and aug.random() < p_aug:
                        s = aug.uniform(1.0, smax); xb[q] = speed_up(Xtr[ii], s); yb[q] = RS.gauss(rtr[ii] * s); n_aug += 1
                xb_t, yb_t = torch.tensor(xb, device=dev), torch.tensor(yb, device=dev)
            else:
                xb_t, yb_t = Xtr_t[b], Ytr_t[b]
            opt.zero_grad(); lf(head(enc(xb_t.unsqueeze(1))), yb_t).backward(); opt.step()
    enc.eval(); head.eval()
    binsT = torch.tensor(RS.BINS, device=dev)
    with torch.no_grad():
        sal = head(enc(Xte_t.unsqueeze(1))); saln = sal / (sal.sum(1, keepdim=True) + 1e-8)
        pr = (saln * binsT).sum(1).cpu().numpy()
        thr = torch.tensor(coh.loc[plan["pred"], "threshold_bpm"].to_numpy(float), device=dev)
        pb = torch.stack([saln[q, binsT >= thr[q]].sum() for q in range(len(saln))]).cpu().numpy()
    if not (np.all(np.isfinite(pr)) and np.all(np.isfinite(pb))):
        C.stop(f"A16 {plan['scope']} seed{seed}: non-finite predictions")
    out.mkdir(parents=True)
    P = coh.loc[plan["pred"]].reset_index()
    pd.DataFrame({"subject_id": P["subject_id"], "video_id": P["video_id"], "outer_fold": k, "inner_fold": j,
                  "age_months": P["age_months"], "age_band": P["age_band"], "threshold_bpm": P["threshold_bpm"],
                  "gt_rr_bpm": P["gt_rr_bpm"], "gt_tachy": P["gt_tachy"], "pred_rr_bpm": pr, "tachy_score": pb,
                  "model_seed": seed, "p_aug": p_aug}).to_csv(out / "predictions.csv", index=False, lineterminator="\n")
    C.write_new_json(out / "DONE.json", {"scope": plan["scope"], "seed": seed, "p_aug": p_aug, "augmented_examples": n_aug,
                                          "n_train": len(plan["train"]), "n_pred": len(plan["pred"]),
                                          "seconds": round(time.time() - t0, 1), "finished_utc": C.now_utc(),
                                          "git_head": C.git_info()["commit"], "torch": torch.__version__})
    log(f"[A16] {plan['scope']} seed{seed} p_aug {p_aug}: {n_aug} augmented examples, {time.time() - t0:.0f} s")
    del enc, head, Xtr_t, Ytr_t, Xte_t
    if dev == "cuda":
        torch.cuda.empty_cache()
    return out


def stage_train(a, log):
    while C.free_ram_gb() < MIN_FREE_RAM_GB:                      # memory gate (the runner's rule)
        log(f"[A16] waiting: {C.free_ram_gb():.1f} GB free < {MIN_FREE_RAM_GB}"); time.sleep(60)
    cohort = C.load_cohort(); outer = C.load_outer_folds(cohort); inner = C.load_inner_folds()
    # built-in check: augmentation off must reproduce the registered inner fit exactly
    k, j, s = CHECK
    chk = fit(k, j, s, cohort, outer, inner, 0.0, adir(a) / "reproduction_check", log)
    mine = pd.read_csv(chk / "predictions.csv").set_index("subject_id")
    reg = pd.read_csv(C.OUT / "models" / "inner" / f"outer{k}_inner{j}" / f"seed{s}" / "predictions.csv").set_index("subject_id")
    reg = reg.loc[mine.index]
    dev = max(float(np.max(np.abs(mine.pred_rr_bpm - reg.pred_rr_bpm))), float(np.max(np.abs(mine.tachy_score - reg.tachy_score))))
    C.write_new_json(adir(a) / "reproduction_check.json", {"fit": f"outer{k}_inner{j} seed{s}", "max_abs_diff": dev,
                                                             "tolerance": 1e-6, "passed": bool(dev <= 1e-6),
                                                             "checked_utc": C.now_utc()}) \
        if not (adir(a) / "reproduction_check.json").exists() else None
    if dev > 1e-6:
        C.stop(f"A16 reproduction check FAILED: augmentation-off fit differs from the registered one by {dev:.3g}")
    log(f"[A16] reproduction check passed (max |diff| {dev:.1e})")
    folds = [tuple(int(x) for x in f.split(":")) for f in a.folds.split(",")] if a.folds else \
        [(k, j) for k in range(C.N_FOLDS) for j in range(4)]
    seeds = [int(x) for x in a.seeds.split(",")] if a.seeds else list(SEEDS)
    for k, j in folds:
        for s in seeds:
            fit(k, j, s, cohort, outer, inner, P_AUG, model_root(a), log)
    C.write_new_json(adir(a) / "train_DONE.json", {"fits": len(folds) * len(seeds), "finished_utc": C.now_utc()}) \
        if not (adir(a) / "train_DONE.json").exists() else None


# --------------------------------------------------------------------------------------------- #
def ensemble(root: Path, pattern_cols) -> pd.DataFrame:
    rows = []
    for f in sorted(root.glob("outer*_inner*/seed*/predictions.csv")):
        d = pd.read_csv(f, dtype={"subject_id": str, "video_id": str})
        if "outer_fold" not in d.columns:                          # registered files name it 'fold'
            d = d.rename(columns={"fold": "outer_fold"})
        rows.append(d[pattern_cols])
    D = pd.concat(rows, ignore_index=True)
    g = D.groupby(["outer_fold", "inner_fold", "subject_id", "video_id", "age_band", "threshold_bpm", "gt_rr_bpm", "gt_tachy"],
                  as_index=False).agg(tachy_score=("tachy_score", "mean"), pred_rr_bpm=("pred_rr_bpm", "mean"),
                                      n_seeds=("tachy_score", "size"))
    return g


def stage_analyze(a, log, sha):
    import rv2_addendum_a15 as A15
    from scipy.stats import rankdata
    cols = ["subject_id", "video_id", "outer_fold", "inner_fold", "age_band", "threshold_bpm", "gt_rr_bpm", "gt_tachy",
            "pred_rr_bpm", "tachy_score"]
    reg_root = Path(a.reg_root) if a.reg_root else C.OUT / "models" / "inner"
    R = ensemble(reg_root, cols); Aug = ensemble(model_root(a), cols)
    if len(R) != len(Aug) or (R.n_seeds != 6).any() or (Aug.n_seeds != 6).any():
        C.stop(f"A16: incomplete ensembles (registered {len(R)}, augmented {len(Aug)})")
    if reg_root.resolve() == (C.OUT / "models" / "inner").resolve():   # the reconstruction must equal the saved table
        saved = pd.read_csv(C.OUT / "predictions" / "inner_oof" / "inner_oof_ensemble_full_6seed.csv", dtype={"subject_id": str})
        m = R.merge(saved, left_on=["outer_fold", "subject_id"], right_on=["fold", "subject_id"], suffixes=("", "_s"))
        if len(m) != 1328 or np.max(np.abs(m.tachy_score - m.tachy_score_s)) > 1e-9:
            C.stop("A16: the registered inner ensemble is not reproduced by this code")
    key = ["outer_fold", "subject_id", "video_id"]
    Aug = Aug.set_index(key).loc[R.set_index(key).index].reset_index()
    out = {}
    for name, D in (("registered", R), ("augmented", Aug)):
        dd = A15.decisions(D.assign(fft_bpm=np.nan))
        dd["WHO"] = (dd.pred_rr_bpm >= dd.threshold_bpm).astype(int)
        out[name] = dd.sort_values(key).reset_index(drop=True)
    ids = (out["registered"].subject_id + "|" + out["registered"].video_id).to_numpy()
    uniq = np.unique(ids); rows_of = {u: np.flatnonzero(ids == u) for u in uniq}
    rng = np.random.default_rng([SEED, 60])
    boots = [np.concatenate([rows_of[u] for u in rng.choice(uniq, len(uniq), replace=True)]) for _ in range(a.n_boot)]

    def auc(y, s):
        y = np.asarray(y, bool); n1 = y.sum(); n0 = len(y) - n1
        return float((rankdata(s)[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else np.nan

    def metrics(dd, ix, sel):
        d = dd.iloc[ix][sel[ix]]; y = d.gt_tachy.to_numpy().astype(bool); r = {}
        for rule in ("R0", "R1", "WHO"):
            a_ = d[rule].to_numpy().astype(bool)
            r[f"{rule}_sens"] = a_[y].mean() if y.any() else np.nan; r[f"{rule}_spec"] = (~a_[~y]).mean() if (~y).any() else np.nan
        r["auroc"] = auc(y, d.tachy_score); fast = d.gt_rr_bpm.to_numpy() >= 60
        r["fast_detected_by_rate"] = (d.pred_rr_bpm.to_numpy()[fast] >= 60).mean() if fast.any() else np.nan
        r["bias_at_rate_ge_60"] = (d.pred_rr_bpm.to_numpy()[fast] - d.gt_rr_bpm.to_numpy()[fast]).mean() if fast.any() else np.nan
        return r
    rows = []
    full = np.arange(len(out["registered"]))
    for b in BANDS + ("pooled",):
        sel = np.ones(len(full), bool) if b == "pooled" else (out["registered"].age_band == b).to_numpy()
        mr, ma = metrics(out["registered"], full, sel), metrics(out["augmented"], full, sel)
        br = [metrics(out["registered"], ix, sel) for ix in boots]; ba = [metrics(out["augmented"], ix, sel) for ix in boots]
        for m in mr:
            dlt = np.array([x[m] for x in ba]) - np.array([x[m] for x in br])
            rows.append({"age_band": b, "metric": m, "registered": mr[m], "augmented": ma[m], "difference": ma[m] - mr[m],
                         "diff_ci_low": float(np.nanpercentile(dlt, 2.5)), "diff_ci_high": float(np.nanpercentile(dlt, 97.5)),
                         "n_decisions": int(sel.sum()), "n_positive": int(out["registered"].gt_tachy.to_numpy()[sel].sum())})
    S = pd.DataFrame(rows)
    C.write_new_csv(adir(a) / "augmented_vs_registered_inner.csv", S)
    C.write_new_csv(adir(a) / "inner_decisions_augmented.csv", out["augmented"])
    C.write_new_json(adir(a) / "summary.json", {"n_decisions": int(len(full)), "rows": S.to_dict("records"),
                                                "finished_utc": C.now_utc()})
    M = pd.DataFrame([{"claim_id": f"A16|{r.metric}|{r.age_band}", "analysis": "addendum A16 speed augmentation (exploratory, inner folds)",
                       "method": "augmented minus registered inner ensemble; child-cluster bootstrap", "metric": r.metric,
                       "value": r.difference, "ci_low": r.diff_ci_low, "ci_high": r.diff_ci_high, "n": r.n_decisions,
                       "age_band": r.age_band, "p_value": np.nan, "source_table": "addendum_A16/augmented_vs_registered_inner.csv"}
                      for r in S.itertuples()])
    M["cohort"] = "Pediatric-RR inner folds"; M["script_commit"] = C.git_info()["commit"]; M["addendum_sha256"] = sha
    M["figure_or_table_target"] = "exploratory (supplement)"
    C.write_new_csv(adir(a) / "results_manifest_addendum_A16.csv", M)
    log(f"[A16] analysis done")


def stage_unittest(log):
    import train_resp_salience_ssl as RS
    t = np.arange(RS.N) / RS.FS; bad = 0
    for rate in (24.0, 30.0, 40.0):
        x = RS.prep(np.sin(2 * np.pi * rate / 60 * t) + 0.2 * np.sin(4 * np.pi * rate / 60 * t))
        for s in (1.0, 1.3, 1.7, 2.0):
            y = speed_up(x, s)
            f = np.fft.rfftfreq(RS.N, 1 / RS.FS); p = np.abs(np.fft.rfft(y)) ** 2; band = (f > 0.1) & (f < 1.7)
            peak = 60 * f[band][np.argmax(p[band])]
            ok = abs(peak - rate * s) <= 1.5 and y.shape == (RS.N,) and np.isfinite(y).all() and abs(y.std() - 1) < 0.01
            bad += not ok
            log(f"  rate {rate} x {s}: peak {peak:.1f} (expected {rate * s:.1f}) {'ok' if ok else 'FAIL'}")
    log("UNITTEST " + ("PASS" if not bad else f"{bad} FAILED"))
    return bad


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["train", "analyze", "unittest"])
    ap.add_argument("--out", default=str(C.OUT))
    ap.add_argument("--folds", default="", help="tests only: k:j list")
    ap.add_argument("--seeds", default="", help="tests only")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--reg-root", default="", help="tests only: a stand-in for the registered inner models")
    a = ap.parse_args()
    log = lambda s: print(s, flush=True)
    if a.stage == "unittest":
        return int(stage_unittest(log) > 0)
    real = Path(a.out).resolve() == C.OUT.resolve()
    if real and (a.folds or a.seeds or a.n_boot != N_BOOT or a.reg_root):
        C.stop("real outputs refuse every override (folds, seeds, n-boot, reg-root)")
    sha = record_protocol(a)
    if a.stage == "train":
        stage_train(a, log)
    else:
        stage_analyze(a, log, sha)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
