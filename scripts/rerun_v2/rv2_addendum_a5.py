"""Addendum A5 analyses (scripts/rerun_v2/analysis_protocol_addendum_A5.yaml).

Pre-registered and committed 2026-11-22 BEFORE any clean rerun prediction or clean signal file existed. Writes to
<out>/addendum_A5/ with the never-overwrite writer.

    python scripts/rerun_v2/rv2_addendum_a5.py dca        # A5.4, after rv2_analyze.py outer (S07)
    python scripts/rerun_v2/rv2_addendum_a5.py ninehead   # A5.5, after the clean PRISM fits (S03); CPU only
    python scripts/rerun_v2/rv2_addendum_a5.py controls   # A5.1-A5.3, after A2.1 (S24), F6 (S08) and A2.2 (S11)
    ... --out <dir> --signal-root <dir> --motion-csv <file> --ckpt-template <t> --n-boot N --n-sim N --folds 0
        (legacy stand-ins only; real outputs refuse every override)
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"   # every A5 stage is CPU-only: never open a CUDA context beside the GPU jobs

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import rv2_common as C          # noqa: E402
import rv2_stats as S           # noqa: E402
import rv2_addendum as A1       # noqa: E402
import rv2_addendum_a2 as A2    # noqa: E402
from compare_clinical_models import delong_test  # noqa: E402  (frozen DeLong arithmetic)

ADDENDUM = HERE / "analysis_protocol_addendum_A5.yaml"
MANIFEST: list = []
N_SIM = 2000
DELTA_MULT = (0.0, 0.5, 1.0, 1.5)
PLANT_LEVELS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0)
LEAK_TARGETS = (0.65, 0.75)
LEAK_LAMBDAS = (0.0, 0.5, 1.0)
PT_GRID = np.round(np.arange(0.05, 0.50 + 1e-9, 0.01), 2)
CKPT_TEMPLATE = str(C.OUT / "prism_clean" / "fold{fold}" / "run" / "prism_breath_best.pt")


def adir(a) -> Path:
    return Path(a.out) / "addendum_A5"


def record_protocol(a) -> str:
    d = adir(a); d.mkdir(parents=True, exist_ok=True)
    dst, sha = d / ADDENDUM.name, C.sha256_file(ADDENDUM)
    if dst.exists():
        if C.sha256_file(dst) != sha:
            C.stop("analysis_protocol_addendum_A5.yaml differs from the copy used for earlier addendum outputs")
    else:
        shutil.copyfile(ADDENDUM, dst)
    return sha


def read_pred(path: Path) -> pd.DataFrame:
    if not path.is_file():
        C.stop(f"{path} missing")
    return pd.read_csv(path, dtype={"subject_id": str}).sort_values("subject_id").reset_index(drop=True)


def wilson(k: int, n: int, z: float = 1.959964):
    if n == 0:
        return np.nan, np.nan
    p = k / n; den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return float(c - h), float(c + h)


# --------------------------------------------------------------------------------------------- #
# A5.4 decision curve
# --------------------------------------------------------------------------------------------- #
def stage_dca(a, cohort):
    out = Path(a.out)
    E = read_pred(out / "predictions" / "primary_ensemble" / "primary_ensemble.csv")
    P = read_pred(out / "predictions" / "prism_clean" / "prism_clean.csv")
    C.assert_same_ids(cohort["subject_id"], E["subject_id"], "decision curve: primary ensemble = 332 children")
    C.assert_same_ids(E["subject_id"], P["subject_id"], "decision curve: PRISM = primary ensemble children")
    coh = cohort.set_index("subject_id").loc[E["subject_id"]]
    y = coh["gt_tachy"].to_numpy(int)
    for name, d in (("E", E), ("P42", P)):
        if not np.array_equal(d["gt_tachy"].to_numpy(int), y):
            C.stop(f"decision curve: {name} labels disagree with the cohort table")
    sc = {"E": E["tachy_score"].to_numpy(float), "P42": P["tachy_score"].to_numpy(float)}
    for k, v in sc.items():
        if not np.all(np.isfinite(v)):
            C.stop(f"decision curve: non-finite {k} scores")
    n = len(y)
    idx = S.boot_indices(n, a.n_boot)
    Y = y[idx]
    prev_b = Y.mean(1)

    def nb(yv, sv, pt, axis=None):
        al = sv >= pt
        tp = (al & (yv == 1)).sum(axis=axis); fp = (al & (yv == 0)).sum(axis=axis)
        return tp / n - fp / n * pt / (1 - pt)

    rows = []
    for pt in PT_GRID:
        w = pt / (1 - pt)
        pe, pp = nb(y, sc["E"], pt), nb(y, sc["P42"], pt)
        pa = y.mean() - (1 - y.mean()) * w
        be, bp = nb(Y, sc["E"][idx], pt, axis=1), nb(Y, sc["P42"][idx], pt, axis=1)
        ba = prev_b - (1 - prev_b) * w
        ci = {k: S.percentile_ci(v)[:2] for k, v in (("E", be), ("P42", bp), ("all", ba), ("E_P", be - bp),
                                                     ("E_all", be - ba))}
        rows.append({"p_t": pt, "primary_region": bool(pt <= 0.20 + 1e-9), "n": n, "n_positive": int(y.sum()),
                     "nb_E": pe, "nb_E_ci_low": ci["E"][0], "nb_E_ci_high": ci["E"][1],
                     "nb_P42": pp, "nb_P42_ci_low": ci["P42"][0], "nb_P42_ci_high": ci["P42"][1],
                     "nb_treat_all": pa, "nb_treat_all_ci_low": ci["all"][0], "nb_treat_all_ci_high": ci["all"][1],
                     "nb_treat_none": 0.0,
                     "E_minus_P42": pe - pp, "E_minus_P42_ci_low": ci["E_P"][0], "E_minus_P42_ci_high": ci["E_P"][1],
                     "E_minus_treat_all": pe - pa, "E_minus_treat_all_ci_low": ci["E_all"][0],
                     "E_minus_treat_all_ci_high": ci["E_all"][1]})
    df = pd.DataFrame(rows)
    C.write_new_csv(adir(a) / "decision_curve.csv", df)
    for r in df[df["p_t"].isin([0.05, 0.10, 0.15, 0.20])].itertuples():
        for sys_, v, lo, hi in (("E", r.nb_E, r.nb_E_ci_low, r.nb_E_ci_high), ("P42", r.nb_P42, r.nb_P42_ci_low, r.nb_P42_ci_high)):
            MANIFEST.append({"claim_id": f"A5.4|{sys_}|p_t={r.p_t:.2f}", "analysis": "addendum A5 decision curve (descriptive)",
                             "method": "net benefit, 10,000 subject-bootstrap percentile CI", "metric": "net_benefit",
                             "value": v, "ci_low": lo, "ci_high": hi, "n": r.n, "age_band": "pooled", "p_value": np.nan,
                             "source_table": "addendum_A5/decision_curve.csv"})
    print(df[["p_t", "nb_E", "nb_P42", "nb_treat_all", "E_minus_P42", "E_minus_P42_ci_low", "E_minus_P42_ci_high"]]
          .iloc[::5].to_string(index=False))


# --------------------------------------------------------------------------------------------- #
# A5.5 nine-head frozen-encoder experiment on the clean encoders
# --------------------------------------------------------------------------------------------- #
def stage_ninehead(a, cohort):
    folds = [int(f) for f in a.folds.split(",")]
    dest = adir(a) / "ninehead"
    if dest.exists():
        C.stop(f"{dest} exists: never overwritten (move a failed attempt aside first)")
    sig_root = Path(a.signal_root)
    for k in folds:
        ck = Path(a.ckpt_template.format(fold=k))
        if not ck.is_file():
            C.stop(f"A5.5: clean PRISM checkpoint missing for fold {k}: {ck}")
        sd = sig_root if a.flat_signals else sig_root / f"fold{k}"
        if not sd.is_dir():
            C.stop(f"A5.5: signal dir missing for fold {k}: {sd}")
    os.environ["PRISM_STRICT_SIGNALS"] = "1"          # a missing signal is an error, never a silent drop
    import objective_comparison as OC                 # imported UNCHANGED
    import torch
    OC.DEVICE = torch.device("cpu")                    # pin the harness to the CPU (its module global)
    orig = OC.get_fold_features

    def per_fold(model, seq_len, signal_dir, fold, cache_dir, batch_size, refresh):
        sd = sig_root if a.flat_signals else sig_root / f"fold{fold}"
        return orig(model, seq_len, str(sd), fold, cache_dir, batch_size, refresh)
    OC.get_fold_features = per_fold
    argv = ["objective_comparison.py", "--signal-dir", "(per fold, see rv2_addendum_a5.py)",
            "--checkpoint", a.ckpt_template, "--output-dir", str(dest.resolve()),   # absolute: ROOT / absolute path = the absolute path
           
            "--folds", ",".join(map(str, folds))] + (["--heads", a.heads] if a.heads else [])
    old, sys.argv = sys.argv, argv
    try:
        rc = OC.main()
    finally:
        sys.argv = old
    if rc:
        C.stop(f"objective_comparison.main() returned {rc}")

    coh = cohort.set_index("subject_id")
    expect = sorted(cohort.loc[cohort["outer_fold"].isin(folds), "subject_id"])
    preds = {}
    heads = a.heads.split(",") if a.heads else OC.HEADS
    for h in heads:
        p = pd.read_csv(dest / f"predictions_{h}.csv", dtype={"subject": str}).sort_values("subject").reset_index(drop=True)
        C.assert_same_ids(expect, p["subject"], f"A5.5 head {h}: pooled test children")
        c = coh.loc[p["subject"]]
        if not (np.array_equal(p["gt_tachy"].to_numpy(int), c["gt_tachy"].to_numpy(int))
                and np.allclose(p["gt_rr"].to_numpy(float), c["gt_rr_bpm"].to_numpy(float), atol=1e-3)
                and np.array_equal(p["fold"].to_numpy(int), c["outer_fold"].to_numpy(int))):
            C.stop(f"A5.5 head {h}: labels, reference rates or folds disagree with the cohort table")
        if not np.all(np.isfinite(p["tachy_score"].to_numpy(float))):
            C.stop(f"A5.5 head {h}: non-finite tachy scores")
        preds[h] = p
    y = preds["l1"]["gt_tachy"].to_numpy(int)
    n = len(y)
    idx = S.boot_indices(n, a.n_boot)
    table, tests = [], []
    for h in heads:
        p = preds[h]; s = p["tachy_score"].to_numpy(float)
        lo, hi, _ = S.percentile_ci(S.auroc_rows(y[idx], s[idx]))
        row = {"head": h, "n": n, "n_positive": int(y.sum()), "auroc": S.auroc(y, s), "auroc_ci_low": lo, "auroc_ci_high": hi}
        rr = p["pred_rr"].to_numpy(float)
        if np.all(np.isfinite(rr)):
            err = np.abs(rr - p["gt_rr"].to_numpy(float))
            ml, mh, _ = S.percentile_ci(err[idx].mean(1))
            row.update({"rr_mae": float(err.mean()), "rr_mae_ci_low": ml, "rr_mae_ci_high": mh})
        table.append(row)
        if h != "l1":
            sl = preds["l1"]["tachy_score"].to_numpy(float)
            a_l1, a_h, pv = delong_test(y, sl, s)
            _, var = A2.delong_var(y, s, sl)
            se = float(np.sqrt(var)) if var > 0 else np.nan
            tests.append({"family": "A5_heads", "comparison": f"{h} head vs L1 head (frozen clean encoder)", "age_band": "pooled",
                          "n": n, "n_positive": int(y.sum()), "auroc_a": a_h, "auroc_b": a_l1, "delta": a_h - a_l1,
                          "test": "paired DeLong", "p_value": pv, "se": se, "mde80": A2.Z_MDE * se if var > 0 else np.nan})
    tt = pd.DataFrame(tests); tt["q_value"] = S.bh(tt["p_value"].to_numpy(float))
    tb = pd.DataFrame(table)
    C.write_new_csv(adir(a) / "ninehead_table.csv", tb)
    C.write_new_csv(adir(a) / "paired_tests_addendum_A5_heads.csv", tt)
    for r in tt.itertuples():
        MANIFEST.append({"claim_id": f"A5.5|{r.comparison}", "analysis": "addendum A5 nine heads on clean frozen encoders",
                         "method": "paired DeLong vs L1, BH within A5_heads", "metric": "delta_auroc", "value": r.delta,
                         "n": r.n, "age_band": "pooled", "p_value": r.p_value, "q_value": r.q_value,
                         "source_table": "addendum_A5/paired_tests_addendum_A5_heads.csv"})
    print(tb.to_string(index=False)); print(tt[["comparison", "delta", "p_value", "q_value", "mde80"]].to_string(index=False))


# --------------------------------------------------------------------------------------------- #
# A5.1 simulated power at MDE80
# --------------------------------------------------------------------------------------------- #
def normal_scores(x: np.ndarray) -> np.ndarray:
    return norm.ppf((rankdata(x) - 0.5) / len(x))


def binormal_auc(mu1, mu0, v1, v0) -> float:
    return float(norm.cdf((mu1 - mu0) / np.sqrt(v1 + v0)))


def power_rows(a, sy):
    mde = pd.read_csv(Path(a.out) / "addendum_A2" / "mde80_all_tests.csv")
    rows = []
    rngs = np.random.SeedSequence(S.BOOT_SEED).spawn(len(mde))
    for i, r in enumerate(mde.to_dict("records")):
        if r["test"] != "paired DeLong" or not np.isfinite(r["mde80"]):
            continue
        sa, sb, subset = A2.AUROC_SPECS[(r["family"], r["comparison"])]
        A, B = sy[sa], sy[sb]
        keep = np.ones(len(A), bool)
        if subset == "borderline":
            keep &= (A["gt_rr_bpm"] - A["threshold_bpm"]).abs().to_numpy() > A1.BORDER_W
        if r["age_band"] != "pooled":
            keep &= A["age_band"].to_numpy() == r["age_band"]
        y = A.loc[keep, "gt_tachy"].to_numpy(int)
        if keep.sum() != r["n"]:
            C.stop(f"A5.1: {r['family']}/{r['comparison']}/{r['age_band']}: n {keep.sum()} vs {r['n']}")
        u = np.column_stack([normal_scores(A.loc[keep, "tachy_score"].to_numpy(float)),
                             normal_scores(B.loc[keep, "tachy_score"].to_numpy(float))])
        u1, u0 = u[y == 1], u[y == 0]
        m1, m0 = u1.mean(0), u0.mean(0)
        c1, c0 = np.cov(u1, rowvar=False), np.cov(u0, rowvar=False)
        th = [binormal_auc(m1[j], m0[j], c1[j, j], c0[j, j]) for j in range(2)]
        tbar = float(np.mean(th))
        rng = np.random.default_rng(rngs[i])
        for mult in DELTA_MULT:
            d = mult * r["mde80"]
            ta, tb = min(tbar + d / 2, 0.999), max(tbar - d / 2, 0.501)
            mu1 = np.array([m0[j] + norm.ppf(t) * np.sqrt(c1[j, j] + c0[j, j]) for j, t in enumerate((ta, tb))])
            yy = np.r_[np.ones(len(u1), int), np.zeros(len(u0), int)]
            rej = 0
            for _ in range(a.n_sim):
                x1 = rng.multivariate_normal(mu1, c1, size=len(u1))
                x0 = rng.multivariate_normal(m0, c0, size=len(u0))
                x = np.vstack([x1, x0])
                rej += int(delong_test(yy, x[:, 0], x[:, 1])[2] < 0.05)
            lo, hi = wilson(rej, a.n_sim)
            rows.append({"family": r["family"], "comparison": r["comparison"], "age_band": r["age_band"], "n": int(keep.sum()),
                         "n_positive": int(y.sum()), "observed_delta": r["observed_delta"], "mde80": r["mde80"],
                         "delta_multiple_of_mde80": mult, "planted_delta": ta - tb, "clipped": bool(ta != tbar + d / 2 or tb != tbar - d / 2),
                         "binormal_auc_a_obs": th[0], "binormal_auc_b_obs": th[1], "rho_pos": float(np.corrcoef(u1.T)[0, 1]),
                         "rho_neg": float(np.corrcoef(u0.T)[0, 1]), "n_sim": a.n_sim, "rejections": rej,
                         "rejection_rate": rej / a.n_sim, "rate_ci_low": lo, "rate_ci_high": hi})
    df = pd.DataFrame(rows)
    flags = []
    for key, g in df.groupby(["family", "comparison", "age_band"], sort=False):
        pw = g.loc[g["delta_multiple_of_mde80"] == 1.0, "rejection_rate"].iloc[0]
        sz = g.loc[g["delta_multiple_of_mde80"] == 0.0, "rejection_rate"].iloc[0]
        flags.append({"family": key[0], "comparison": key[1], "age_band": key[2], "power_at_mde80": pw,
                      "size_at_zero": sz, "mde80_off": bool(not (0.70 <= pw <= 0.90)), "size_inflated": bool(sz > 0.075)})
    return df, pd.DataFrame(flags)


# --------------------------------------------------------------------------------------------- #
# A5.2 planted spectral peak and decoy negative control
# --------------------------------------------------------------------------------------------- #
def planted_peak(a, cohort):
    import acquisition_limit_probe as AL               # frozen detection rule (imported, not copied)
    sp = pd.read_csv(Path(a.out) / "spectral_peak_cleanflow.csv", dtype={"subject_id": str})
    coh = cohort.set_index("subject_id")
    fast = sorted(cohort.loc[cohort["gt_rr_bpm"] >= 60, "subject_id"])
    C.assert_same_ids(fast, sp["subject_id"], "A5.2: F6 children (reference rate >= 60)")
    rngs = np.random.SeedSequence(S.BOOT_SEED + 1).spawn(len(sp))
    rows = []
    for i, r in enumerate(sp.sort_values("subject_id").itertuples()):
        k = int(coh.at[r.subject_id, "outer_fold"])
        f = Path(a.signal_root) / f"fold{k}" / C.signal_name(r.subject_id, coh.at[r.subject_id, "video_id"])
        z = np.load(f, allow_pickle=False)
        if str(z["rv2_extractor_id"]) != f"outer{k}":
            C.stop(f"A5.2: {r.subject_id} must use its own outer-test-fold extractor signal")
        x = np.asarray(z["flow"], float); rr = float(r.gt_rr_bpm)
        t = np.arange(len(x)) / 25.0
        rng = np.random.default_rng(rngs[i])
        base = {"subject_id": r.subject_id, "age_band": coh.at[r.subject_id, "age_band"], "gt_rr_bpm": rr, "extractor": f"outer{k}"}
        for lev in PLANT_LEVELS:
            phi = rng.uniform(0, 2 * np.pi)
            xp = x + lev * np.std(x) * np.sin(2 * np.pi * rr / 60.0 * t + phi)
            m = AL.analyse_signal(xp, rr, 0.15, 1.80, 0.10, 3.0, 3)
            if not m:
                C.stop(f"A5.2: spectrum could not be computed for {r.subject_id}")
            rows.append({**base, "kind": "planted", "level": lev, "target_bpm": rr, "phase": phi,
                         "loose_hit": bool(m["any_peak_at_true"]), "strict_hit": bool(m["in_top_k"]),
                         "argmax_hit": bool(m["argmax_hit"]), "rank_true": m["rank_true"], "snr_true": m["snr_true"]})
        for name, target in (("decoy_minus20", rr - 20.0), ("decoy_half", rr / 2.0)):
            m = AL.analyse_signal(x, target, 0.15, 1.80, 0.10, 3.0, 3)
            rows.append({**base, "kind": name, "level": 0.0, "target_bpm": target, "phase": np.nan,
                         "loose_hit": bool(m["any_peak_at_true"]), "strict_hit": bool(m["in_top_k"]),
                         "argmax_hit": bool(m["argmax_hit"]), "rank_true": m["rank_true"], "snr_true": m["snr_true"]})
    det = pd.DataFrame(rows)
    summ = []
    for band in ("pooled", "<2mo"):
        g0 = det if band == "pooled" else det[det["age_band"] == "<2mo"]
        for (kind, lev), g in g0.groupby(["kind", "level"], sort=False):
            for rule in ("loose_hit", "strict_hit", "argmax_hit"):
                kk = int(g[rule].sum()); lo, hi = wilson(kk, len(g))
                summ.append({"age_band": band, "kind": kind, "level": lev, "rule": rule.replace("_hit", ""), "n": len(g),
                             "detected": kk, "rate": kk / len(g), "ci_low": lo, "ci_high": hi})
    return det, pd.DataFrame(summ)


# --------------------------------------------------------------------------------------------- #
# A5.3 planted motion leakage
# --------------------------------------------------------------------------------------------- #
def zscore(v):
    v = np.asarray(v, float)
    return (v - v.mean()) / v.std()


def planted_leakage(a, sy):
    mf = Path(a.motion_csv) if a.motion_csv else Path(a.out) / "addendum_A2" / "motion_index.csv"
    if not mf.is_file():
        C.stop(f"{mf} missing (A2.2 motion index)")
    mi = pd.read_csv(mf, dtype={"subject_id": str}).set_index("subject_id")
    E = sy["E"]; ids = E["subject_id"].tolist()
    C.assert_same_ids(ids, mi.index.tolist(), "A5.3 motion index: 332 children")
    y = E["gt_tachy"].to_numpy(int)
    z = normal_scores(mi.loc[ids, A2.INDICES[0]].to_numpy(float))
    ge = zscore(S.logit_clip(E["tachy_score"].to_numpy(float)))
    idx = S.boot_indices(len(y), a.n_boot)
    Y = y[idx]
    rows, verdicts = [], []
    for target in LEAK_TARGETS:
        lo_b, hi_b = 0.0, 10.0
        for _ in range(80):
            mid = (lo_b + hi_b) / 2
            lo_b, hi_b = (mid, hi_b) if S.auroc(y, z + mid * y) < target else (lo_b, mid)
        beta = (lo_b + hi_b) / 2
        m = z + beta * y
        st = A2.strata_of(m)
        al_lo, al_hi, _ = S.percentile_ci(S.auroc_rows(Y, m[idx]))
        for lam in LEAK_LAMBDAS:
            s = (1 - lam) * ge + lam * zscore(m)
            raw, adj = S.auroc(y, s), A2.adjusted_auroc(y, s, st)
            res, _ = A2.residual(s, m)
            X, G = m[idx], s[idx]
            xm, gm = X.mean(1, keepdims=True), G.mean(1, keepdims=True)
            vx = ((X - xm) ** 2).sum(1, keepdims=True)
            b = np.where(vx > 0, ((X - xm) * (G - gm)).sum(1, keepdims=True) / np.where(vx > 0, vx, 1), 0.0)
            RES = G - gm - b * (X - xm)
            # a score that is an exact linear function of the index leaves only rounding noise as residual:
            # round so those residuals tie (AUROC 0.5 = no information) instead of ranking floating-point noise
            res, RES = np.round(res, 9), np.round(RES, 9)
            d_raw = S.auroc_rows(Y, G); d_res = S.auroc_rows(Y, RES)
            d_adj = np.array([A2.adjusted_auroc(y[r], s[r], st[r]) for r in idx])
            ci = {k: S.percentile_ci(v)[:2] for k, v in (("raw", d_raw), ("adj", d_adj), ("res", d_res),
                                                         ("adj_raw", d_adj - d_raw), ("res_raw", d_res - d_raw))}
            disc = not (al_lo <= 0.5 <= al_hi)
            drops = ci["adj_raw"][1] < 0 or ci["res_raw"][1] < 0
            verdict = "leakage suggested" if disc and drops else "no evidence that movement explains the score"
            rows.append({"target_index_auroc": target, "beta": beta, "index_auroc": S.auroc(y, m), "index_auroc_ci_low": al_lo,
                         "index_auroc_ci_high": al_hi, "mix_lambda": lam, "score": "pure planted-motion score" if lam == 1 else
                         ("real primary ensemble" if lam == 0 else "half motion, half primary ensemble"),
                         "auroc_raw": raw, "auroc_raw_ci_low": ci["raw"][0], "auroc_raw_ci_high": ci["raw"][1],
                         "auroc_adjusted": adj, "adjusted_minus_raw": adj - raw, "adjusted_minus_raw_ci_low": ci["adj_raw"][0],
                         "adjusted_minus_raw_ci_high": ci["adj_raw"][1], "auroc_residualised": S.auroc(y, res),
                         "residualised_minus_raw": S.auroc(y, res) - raw, "residualised_minus_raw_ci_low": ci["res_raw"][0],
                         "residualised_minus_raw_ci_high": ci["res_raw"][1], "verdict": verdict})
            verdicts.append({"target_index_auroc": target, "mix_lambda": lam, "verdict": verdict})
    return pd.DataFrame(rows), verdicts


def stage_controls(a, cohort):
    out = Path(a.out)
    for f in ("addendum_A2/mde80_all_tests.csv", "spectral_peak_cleanflow.csv"):
        if not (out / f).is_file():
            C.stop(f"A5 controls run after A2.1 and F6; missing {f}")
    sy = A2.systems(a)
    pw, flags = power_rows(a, sy)
    C.write_new_csv(adir(a) / "power_simulation.csv", pw)
    det, summ = planted_peak(a, cohort)
    C.write_new_csv(adir(a) / "planted_peak_detection.csv", det)
    C.write_new_csv(adir(a) / "planted_peak_summary.csv", summ)
    lk, lv = planted_leakage(a, sy)
    C.write_new_csv(adir(a) / "planted_motion_leakage.csv", lk)
    dec = summ[(summ["age_band"] == "pooled") & (summ["kind"].str.startswith("decoy")) & (summ["rule"] == "loose")]
    loose_fdr = float(dec["rate"].max()) if len(dec) else np.nan
    pure = [v for v in lv if v["mix_lambda"] == 1.0]
    C.write_new_json(adir(a) / "controls_verdicts.json", {
        "A5.1": {"rows": int(len(flags)), "mde80_off": int(flags["mde80_off"].sum()), "size_inflated": int(flags["size_inflated"].sum()),
                 "per_row": flags.to_dict("records")},
        "A5.2": {"loose_rule_max_decoy_false_detection_rate": loose_fdr,
                 "loose_rule_uninformative": bool(loose_fdr >= 0.5) if np.isfinite(loose_fdr) else None},
        "A5.3": {"check_flags_pure_motion_score": bool(all(v["verdict"] == "leakage suggested" for v in pure)), "verdicts": lv},
        "n_boot": a.n_boot, "n_sim": a.n_sim})
    for r in flags.itertuples():
        MANIFEST.append({"claim_id": f"A5.1|{r.family}|{r.comparison}|{r.age_band}", "analysis": "addendum A5 positive control (descriptive)",
                         "method": "binormal simulation, 2,000 replicates", "metric": "power_at_mde80", "value": r.power_at_mde80,
                         "age_band": r.age_band, "p_value": np.nan, "source_table": "addendum_A5/power_simulation.csv"})
    for r in summ[summ["age_band"] == "pooled"].itertuples():
        MANIFEST.append({"claim_id": f"A5.2|{r.kind}|{r.level}|{r.rule}", "analysis": "addendum A5 positive control (descriptive)",
                         "method": "planted sinusoid / decoy rate, frozen spectral rule", "metric": "detection_rate", "value": r.rate,
                         "ci_low": r.ci_low, "ci_high": r.ci_high, "n": r.n, "age_band": "pooled", "p_value": np.nan,
                         "source_table": "addendum_A5/planted_peak_summary.csv"})
    for r in lk.itertuples():
        MANIFEST.append({"claim_id": f"A5.3|AUC{r.target_index_auroc}|lambda{r.mix_lambda}",
                         "analysis": "addendum A5 positive control (descriptive)", "method": "planted motion leakage, A2.2 rule",
                         "metric": "residualised_minus_raw", "value": r.residualised_minus_raw, "age_band": "pooled",
                         "p_value": np.nan, "source_table": "addendum_A5/planted_motion_leakage.csv"})
    print(flags.to_string(index=False))
    print(summ[summ["age_band"] == "pooled"].pivot_table(index=["kind", "level"], columns="rule", values="rate").to_string())
    print(lk[["target_index_auroc", "mix_lambda", "auroc_raw", "adjusted_minus_raw", "residualised_minus_raw", "verdict"]].to_string(index=False))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["dca", "ninehead", "controls"])
    ap.add_argument("--out", default=str(C.OUT))
    ap.add_argument("--signal-root", default=str(C.OUTER_SIG_ROOT))
    ap.add_argument("--flat-signals", action="store_true", help="stand-ins only: one signal dir for every fold")
    ap.add_argument("--ckpt-template", default=CKPT_TEMPLATE)
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--heads", default="", help="stand-ins only: subset of heads (must include l1)")
    ap.add_argument("--motion-csv", default="")
    ap.add_argument("--n-boot", type=int, default=S.N_BOOT)
    ap.add_argument("--n-sim", type=int, default=N_SIM)
    a = ap.parse_args()
    real = Path(a.out).resolve() == C.OUT.resolve()
    if real and (a.n_boot != S.N_BOOT or a.n_sim != N_SIM or a.motion_csv or a.flat_signals or a.folds != "0,1,2,3,4" or a.heads
                 or Path(a.signal_root).resolve() != C.OUTER_SIG_ROOT.resolve() or a.ckpt_template != CKPT_TEMPLATE):
        C.stop("real outputs refuse every override (replicates, signals, checkpoints, folds, motion file)")
    sha = record_protocol(a)
    cohort = C.load_cohort()
    {"dca": stage_dca, "ninehead": stage_ninehead, "controls": stage_controls}[a.stage](a, cohort)
    if MANIFEST:
        mf = pd.DataFrame(MANIFEST); mf["script_commit"] = C.git_info()["commit"]; mf["addendum_sha256"] = sha
        mf["figure_or_table_target"] = ""
        C.write_new_csv(adir(a) / f"results_manifest_addendum_A5_{a.stage}.csv", mf)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
