"""Addendum A18 (analysis_protocol_addendum_A18.yaml, deviation D32) -- POST HOC checks raised in manuscript review.

Part 1 (CPU; registered outputs only; descriptive):
  P1  triage costs of the two registered triage rules by age band, with paired exact McNemar tests on the
      registered decisions (full six-seed ensemble and the two half-ensembles)
  P2  the firing point of the WHO rule: A13's bootstrap replicated exactly (same generator, same order), then the
      unconditional interval in which a resample that never fires counts as 'not reached'
  P3  rate decoding: global mean (registered) vs the CREPE released-code local average (argmax +- 4 bins) vs argmax
  P4  ensemble-matched attribution: six-seed regression rung R0 vs six-seed PRISM, and single-seed AUROCs
  P5  paired differences in specificity at 90% sensitivity on the matched 298 (RespSalience minus each comparator)
Part 2 (GPU, serial; outcomes unknown at the freeze): RespSalience retrained on PRISM's 12-s input, the central 300
  of the same 1,440 flow samples (PRISM's centre crop), everything else as the registered primary role.
  H18a-H18d: paired DeLong, Benjamini-Hochberg over the four.

    python scripts/rerun_v2/rv2_addendum_a18.py --part 1
    python scripts/rerun_v2/rv2_addendum_a18.py --part 2
    python scripts/rerun_v2/rv2_addendum_a18.py --part check --out <scratch dir>     # pre-freeze code checks only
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
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import numpy as np                         # noqa: E402
import pandas as pd                        # noqa: E402
from scipy import signal as ss             # noqa: E402
from scipy.stats import beta as beta_dist, binomtest  # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402
import rv2_common as C                     # noqa: E402
import rv2_train_salience as T             # noqa: E402  (fit_plan, EPOCHS, BATCH, LR, WD, PRED_COLS)
from rv2_signal_gate import require_gate   # noqa: E402
import train_resp_salience_ssl as RS       # noqa: E402  (Encoder, SalHead, gauss, prep, set_seed, BINS, FS, N, DEV)
import rv2_addendum_a6 as A6               # noqa: E402  (load_baselines: the frozen matched 298)
import rv2_addendum_a13 as A13             # noqa: E402  (load, band_of, BANDS, BINS, SEED)
from compare_clinical_models import delong_test  # noqa: E402  (frozen arithmetic)

ADDENDUM = HERE / "analysis_protocol_addendum_A18.yaml"
SEED = 20261125
PRED = C.OUT / "predictions"
A1P = C.OUT / "addendum_A1" / "predictions"
FILES = {"E": PRED / "primary_ensemble" / "primary_ensemble.csv",
         "E_seeds": PRED / "primary_seeds" / "primary_seeds.csv",
         "P": PRED / "prism_clean" / "prism_clean.csv",
         "P6": A1P / "prism6_ensemble.csv", "P_seeds": A1P / "prism_seeds.csv",
         "R0": A1P / "reghead_ensemble.csv", "R0_seeds": A1P / "reghead_seeds.csv"}
NESTED = {"full_6seed": PRED / "primary_ensemble" / "nested_decisions_full_6seed.csv",
          "A_seeds0-2": PRED / "primary_ensemble" / "nested_decisions_A_seeds0-2.csv",
          "B_seeds3-5": PRED / "primary_ensemble" / "nested_decisions_B_seeds3-5.csv"}
TRIAGE_REG = C.OUT / "triage_metrics.csv"
RULES = {"salience score triage": "triage_salience", "rate-interval triage": "triage_rate"}
CLEAR, REFER, ALERT = 0, 1, 2
BANDS = ("<2mo", "2-12mo", "12-60mo")
REGISTERED_AUROC = {"E": 0.9608294930875576, "R0": 0.943068356374808, "P6": 0.8872407834101381}
A13_EFF = C.OUT / "addendum_A13" / "effective_alert_threshold.csv"
S10_CSV = C.ROOT / "outputs" / "manuscript_update" / "ms_v2_work" / "supp_tables" / "S10_matched298.csv"
LOCAL_HALF = 4                  # CREPE released code (to_local_average_cents): argmax +- 4 bins
OFF_PEAK_BPM = 6.0              # 'off-peak' mass: farther than 3 target SDs (2 breaths/min) from the argmax
N_BOOT_P2, N_BOOT_P5, N_BOOT_P2B = 2000, 10000, 2000
WIN = 300                                      # PRISM seq_len (prism_config_frozen.yaml)
WIN_START = (C.SIGNAL_LEN - WIN) // 2          # PRISM's centre crop (respiratory_benchmark_dataset._process_signal)
ROLE = "a18_window12"
SEEDS = (0, 1, 2, 3, 4, 5)
TOL_ID, TOL_REPRO, TOL_REG = 1e-6, 1e-6, 1e-12


# --------------------------------------------------------------------------------------------- helpers
def adir(out: Path) -> Path:
    return out / "addendum_A18"


def record_protocol(out: Path) -> str:
    d = adir(out); d.mkdir(parents=True, exist_ok=True)
    dst, sha = d / ADDENDUM.name, C.sha256_file(ADDENDUM)
    if dst.exists():
        if C.sha256_file(dst) != sha:
            C.stop("analysis_protocol_addendum_A18.yaml differs from the copy used for earlier A18 outputs")
    else:
        shutil.copyfile(ADDENDUM, dst)
    return sha


def rd(path: Path) -> pd.DataFrame:
    if not path.is_file():
        C.stop(f"A18: missing input {path}")
    return pd.read_csv(path, dtype={"subject_id": str})


def auroc(y, s) -> float:
    return float(roc_auc_score(np.asarray(y, int), np.asarray(s, float)))


def sp_at_se90(y, s) -> float:
    """Table S10's definition (make_supp_tables.metr): max specificity over ROC vertices with sensitivity >= 0.90."""
    fpr, tpr, _ = roc_curve(np.asarray(y, int), np.asarray(s, float))
    return float((1 - fpr[tpr >= 0.90]).max())


def cp(k: int, n: int, a: float = 0.05):
    if n == 0:
        return float("nan"), float("nan")
    lo = 0.0 if k == 0 else float(beta_dist.ppf(a / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(1 - a / 2, k + 1, n - k))
    return lo, hi


def mcnemar(a, b):
    """Exact two-sided McNemar on two paired binary indicators (binomial test on the discordant pairs)."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    n10, n01 = int((a & ~b).sum()), int((~a & b).sum())
    p = 1.0 if n10 + n01 == 0 else float(binomtest(min(n10, n01), n10 + n01, 0.5, alternative="two-sided").pvalue)
    return n10, n01, p


def bh(p) -> np.ndarray:
    """Benjamini-Hochberg over the DEFINED p-values (an undefined p, e.g. DeLong with zero variance, keeps q = NaN)."""
    p = np.asarray(p, float); out = np.full(len(p), np.nan); ok = np.isfinite(p)
    if ok.any():
        pv = p[ok]; m = len(pv); o = np.argsort(pv)
        q = np.minimum.accumulate((pv[o] * m / np.arange(1, m + 1))[::-1])[::-1]
        qq = np.empty(m); qq[o] = np.minimum(q, 1.0); out[ok] = qq
    return out


def cohort_aligned(d: pd.DataFrame, coh: pd.DataFrame, name: str) -> pd.DataFrame:
    """Index d by subject_id in cohort order; STOP unless it describes the 332 registered children exactly."""
    if len(d) != 332 or d.subject_id.duplicated().any() or set(d.subject_id) != set(coh.index):
        C.stop(f"A18: {name} does not hold the 332 registered children exactly once")
    d = d.set_index("subject_id").loc[coh.index]
    for col in ("gt_rr_bpm", "threshold_bpm"):
        if np.max(np.abs(d[col].to_numpy(float) - coh[col].to_numpy(float))) > 1e-9:
            C.stop(f"A18: {name}: {col} differs from the registered cohort table")
    if not np.array_equal(d.gt_tachy.to_numpy(int), coh.gt_tachy.to_numpy(int)):
        C.stop(f"A18: {name}: gt_tachy differs from the registered cohort table")
    return d


def seeds_aligned(d: pd.DataFrame, coh: pd.DataFrame, name: str):
    out = {}
    for s, g in d.groupby("model_seed"):
        out[int(s)] = cohort_aligned(g.reset_index(drop=True), coh, f"{name} seed {s}")
    if len(out) != 6:
        C.stop(f"A18: {name} holds {len(out)} seeds, expected 6")
    return out


# --------------------------------------------------------------------------------------------- P1
def p1_triage(od: Path, coh: pd.DataFrame, log):
    reg = rd(TRIAGE_REG)
    rows, tests = [], []
    for ens, path in NESTED.items():
        d = cohort_aligned(rd(path), coh, path.name)
        band = d.age_band.to_numpy(str)
        if not np.array_equal(band, A13.band_of(d.age_months.to_numpy(float))):
            C.stop(f"A18 P1: {path.name}: age_band disagrees with the WHO bands")
        y = d.gt_tachy.to_numpy(int) == 1
        for stratum in ("pooled",) + BANDS:
            m = np.ones(len(d), bool) if stratum == "pooled" else band == stratum
            dec = {}
            for pol, col in RULES.items():
                t = d[col].to_numpy(int)[m]; yy = y[m]
                if not set(np.unique(t)) <= {CLEAR, REFER, ALERT}:
                    C.stop(f"A18 P1: unexpected triage codes in {path.name}:{col}")
                n, npos = int(m.sum()), int(yy.sum()); nneg = n - npos
                cl, rf, al = int((t == CLEAR).sum()), int((t == REFER).sum()), int((t == ALERT).sum())
                tc, fa = int(((t == CLEAR) & yy).sum()), int(((t == ALERT) & ~yy).sum())
                r = reg[(reg.ensemble == ens) & (reg.policy == pol) & (reg.age_band == stratum)]
                regv = [int(r[c].iloc[0]) for c in ("n", "n_positive", "cleared", "referred", "alerted",
                                                     "tachypneic_cleared", "false_alerts")] if len(r) == 1 else None
                if regv != [n, npos, cl, rf, al, tc, fa]:
                    C.stop(f"A18 P1: {ens}/{pol}/{stratum} does not reproduce triage_metrics.csv ({regv} vs "
                           f"{[n, npos, cl, rf, al, tc, fa]})")
                on = rf + al
                rec = {"ensemble": ens, "policy": pol, "age_band": stratum, "n": n, "n_tachypneic": npos,
                       "cleared": cl, "referred": rf, "alerted": al, "onward": on,
                       "onward_share": on / n, "tachypneic_cleared": tc, "false_alerts": fa,
                       "true_alerts": al - fa, "non_tachypneic_sent_onward": int(((t != CLEAR) & ~yy).sum())}
                for key, k_, n_ in (("onward_share", on, n), ("miss_rate_among_tachypneic", tc, npos),
                                    ("false_alert_rate_among_non_tachypneic", fa, nneg),
                                    ("false_share_of_alerts", fa, al), ("tachypneic_share_of_cleared", tc, cl)):
                    rec[key] = k_ / n_ if n_ else float("nan"); rec[key + "_ci_low"], rec[key + "_ci_high"] = cp(k_, n_)
                rows.append(rec); dec[pol] = t
            a, b = dec["salience score triage"], dec["rate-interval triage"]
            yy = y[m]
            for outcome, sub, ia, ib in (("sent onward (alert or refer), all children", np.ones(int(m.sum()), bool), a != CLEAR, b != CLEAR),
                                         ("sent onward, non-tachypneic children", ~yy, a != CLEAR, b != CLEAR),
                                         ("false alert, non-tachypneic children", ~yy, a == ALERT, b == ALERT),
                                         ("cleared, tachypneic children", yy, a == CLEAR, b == CLEAR)):
                n10, n01, p = mcnemar(ia[sub], ib[sub])
                tests.append({"ensemble": ens, "age_band": stratum, "outcome": outcome, "n": int(sub.sum()),
                              "salience_score_rule": int(ia[sub].sum()), "rate_interval_rule": int(ib[sub].sum()),
                              "only_salience_score_rule": n10, "only_rate_interval_rule": n01, "exact_mcnemar_p": p})
    R, Tt = pd.DataFrame(rows), pd.DataFrame(tests)
    full = (Tt.ensemble == "full_6seed").to_numpy()
    Tt["bh_q_full_ensemble_16"] = np.nan
    Tt.loc[full, "bh_q_full_ensemble_16"] = bh(Tt.loc[full, "exact_mcnemar_p"])
    C.write_new_csv(od / "p1_triage_costs.csv", R)
    C.write_new_csv(od / "p1_triage_paired_tests.csv", Tt)
    log("[A18 P1] triage counts reproduce triage_metrics.csv for 3 ensembles x 2 rules x 4 strata")
    return R, Tt


# --------------------------------------------------------------------------------------------- P2
def p2_firing_point(od: Path, log):
    from sklearn.isotonic import IsotonicRegression
    sysd, _, _ = A13.load(False)
    reg = rd(A13_EFF)
    rng = np.random.default_rng([A13.SEED, 20])           # A13.part2's generator; same draw order below
    rows = []
    for name, d in sysd.items():
        band = A13.band_of(d.age_months)
        for b in A13.BANDS:
            sel = band == b
            x, yv, thr = d.gt_rr_bpm[sel].to_numpy(), d.pred_rr_bpm[sel].to_numpy(), float(d.threshold_bpm[sel].iloc[0])

            def effective(xx, yy):                         # A13.part2.effective, verbatim
                iso = IsotonicRegression(increasing=True, out_of_bounds="clip").fit(xx, yy)
                grid = np.linspace(xx.min(), xx.max(), 2001); f = iso.predict(grid)
                hit = np.flatnonzero(f >= thr)
                return (float(grid[hit[0]]) if len(hit) else float("inf")), float(f.max())
            r_star, top = effective(x, yv)
            bs = []
            for _ in range(N_BOOT_P2):
                i = rng.integers(0, len(x), len(x))
                bs.append(effective(x[i], yv[i])[0] if len(np.unique(x[i])) > 2 else np.nan)
            bs = np.array(bs); fin = np.isfinite(bs)
            c_lo = float(np.percentile(bs[fin], 2.5)) if fin.sum() > 20 else float("nan")
            c_hi = float(np.percentile(bs[fin], 97.5)) if fin.sum() > 20 else float("nan")
            r = reg[(reg.system == name) & (reg.age_band == b)]
            if len(r) != 1:
                C.stop(f"A18 P2: no registered A13 row for {name}/{b}")
            r = r.iloc[0]
            same = lambda u, v: (np.isinf(u) and np.isinf(v)) or (np.isnan(u) and np.isnan(v)) or abs(u - v) <= 1e-9
            if not (same(r_star, float(r.effective_alert_threshold)) and same(float(np.mean(~fin)), float(r.share_boot_not_reached))
                    and same(c_lo, float(r.eff_ci_low)) and same(c_hi, float(r.eff_ci_high))):
                C.stop(f"A18 P2: {name}/{b} does not reproduce A13's registered firing point and interval")
            valid = ~np.isnan(bs)                           # +inf (never fires) is kept; NaN (degenerate) is not
            u_lo, u_hi = (float(v) for v in np.quantile(bs[valid], [0.025, 0.975], method="inverted_cdf"))
            rows.append({"system": name, "age_band": b, "who_threshold": thr, "n": int(sel.sum()),
                         "n_tachypneic": int((x >= thr).sum()), "max_reference": float(x.max()),
                         "firing_point": r_star, "highest_fitted_estimate": top, "n_resamples": N_BOOT_P2,
                         "n_valid": int(valid.sum()), "share_never_fires": float(np.mean(np.isinf(bs[valid]))),
                         "conditional_ci_low": c_lo, "conditional_ci_high": c_hi,
                         "unconditional_ci_low": u_lo, "unconditional_ci_high": u_hi,
                         "unconditional_upper_not_reached": bool(np.isinf(u_hi)),
                         "reproduces_A13": True})
    R = pd.DataFrame(rows)
    C.write_new_csv(od / "p2_firing_point.csv", R)
    log(f"[A18 P2] A13 firing points and conditional intervals reproduced for {len(R)} system-band cells")
    return R


# --------------------------------------------------------------------------------------------- P3
def load_saln(coh: pd.DataFrame):
    per = {}
    for s in SEEDS:
        ids, mats = [], []
        for k in range(5):
            z = np.load(C.OUT / "models" / "primary" / f"outer{k}" / f"seed{s}" / "salience_distributions.npz",
                        allow_pickle=False)
            if not np.array_equal(np.asarray(z["bins_bpm"], float), RS.BINS):
                C.stop("A18 P3: stored rate grid differs from RS.BINS")
            ids += [str(v) for v in z["subject_id"]]; mats.append(np.asarray(z["saln"], float))
        df = pd.DataFrame(np.vstack(mats), index=ids)
        if len(df) != 332 or df.index.duplicated().any() or set(df.index) != set(coh.index):
            C.stop(f"A18 P3: seed {s}: stored distributions do not cover the 332 children once")
        per[s] = df.loc[coh.index].to_numpy()
    return per


def decoders(S: np.ndarray, thr: np.ndarray):
    bins = RS.BINS
    am = S.argmax(1)
    loc = np.empty(len(S))
    for i, c in enumerate(am):
        lo, hi = max(0, c - LOCAL_HALF), min(len(bins), c + LOCAL_HALF + 1)
        w = S[i, lo:hi]; loc[i] = (w * bins[lo:hi]).sum() / w.sum()
    return {"global_mean": (S * bins).sum(1), "local_average_4bins": loc, "argmax": bins[am],
            "threshold_mass": np.array([S[i, bins >= thr[i]].sum() for i in range(len(S))])}


def p3_decoding(od: Path, coh: pd.DataFrame, log):
    E = cohort_aligned(rd(FILES["E"]), coh, "primary_ensemble")
    Es = seeds_aligned(rd(FILES["E_seeds"]), coh, "primary_seeds")
    per = load_saln(coh)
    thr, gt = coh.threshold_bpm.to_numpy(float), coh.gt_rr_bpm.to_numpy(float)
    y = coh.gt_tachy.to_numpy(int); band = coh.age_band.to_numpy(str)
    dev = []
    for s in SEEDS:                                       # identity gate, per seed
        D = decoders(per[s], thr)
        dev += [np.max(np.abs(D["global_mean"] - Es[s].pred_rr_bpm.to_numpy(float))),
                np.max(np.abs(D["threshold_mass"] - Es[s].tachy_score.to_numpy(float)))]
    Sbar = np.mean([per[s] for s in SEEDS], axis=0)
    D = decoders(Sbar, thr)                               # primary: decode the seed-averaged distribution
    dev += [np.max(np.abs(D["global_mean"] - E.pred_rr_bpm.to_numpy(float))),
            np.max(np.abs(D["threshold_mass"] - E.tachy_score.to_numpy(float)))]
    if max(dev) > TOL_ID:
        C.stop(f"A18 P3: stored distributions do not reproduce the registered rates/scores (max dev {max(dev):.2e})")
    Dps = {k: np.mean([decoders(per[s], thr)[k] for s in SEEDS], axis=0) for k in D}   # sensitivity: decode per seed
    rows, tests, bias = [], [], []
    for ens_def, DD in (("decode seed-averaged distribution (primary)", D), ("decode each seed, then average", Dps)):
        for name in ("global_mean", "local_average_4bins", "argmax"):
            r = DD[name]; alert = r >= thr
            rec = {"ensemble_definition": ens_def, "read_out": name, "n": 332,
                   "auroc_rate_margin": auroc(y, r - thr), "rate_mae": float(np.abs(r - gt).mean()),
                   "who_rule_sens": float(alert[y == 1].mean()), "who_rule_spec": float((~alert[y == 0]).mean()),
                   "who_rule_tp": int((alert & (y == 1)).sum()), "who_rule_fp": int((alert & (y == 0)).sum())}
            for bnd in BANDS:
                mb = band == bnd
                rec[f"auroc_{bnd}"] = auroc(y[mb], (r - thr)[mb]); rec[f"who_sens_{bnd}"] = float(alert[mb & (y == 1)].mean())
            rows.append(rec)
            for lo, hi in zip(A13.BINS[:-1], A13.BINS[1:]):
                mb = (gt >= lo) & (gt < hi)
                bias.append({"ensemble_definition": ens_def, "read_out": name, "reference_bin": f"{lo}-{hi if hi < 200 else ''}",
                             "n": int(mb.sum()), "bias": float(np.mean(r[mb] - gt[mb])), "mae": float(np.mean(np.abs(r[mb] - gt[mb])))})
        rows.append({"ensemble_definition": ens_def, "read_out": "threshold_mass", "n": 332,
                     "auroc_rate_margin": auroc(y, DD["threshold_mass"]),
                     **{f"auroc_{bnd}": auroc(y[band == bnd], DD["threshold_mass"][band == bnd]) for bnd in BANDS}})
        for a_name, b_name in (("threshold_mass", "local_average_4bins"), ("threshold_mass", "argmax"),
                               ("threshold_mass", "global_mean"), ("local_average_4bins", "global_mean")):
            sa = DD[a_name] if a_name == "threshold_mass" else DD[a_name] - thr
            sb = DD[b_name] - thr
            aa, ab, p = delong_test(y, sa, sb)
            tests.append({"ensemble_definition": ens_def, "contrast": f"{a_name} vs {b_name}", "auroc_a": aa,
                          "auroc_b": ab, "delta": aa - ab, "paired_delong_p": p})
        ca = (DD["global_mean"] >= thr) == (y == 1); cb = (DD["local_average_4bins"] >= thr) == (y == 1)
        n10, n01, p = mcnemar(ca, cb)
        tests.append({"ensemble_definition": ens_def, "contrast": "WHO-rule correctness: global_mean vs local_average_4bins",
                      "only_a_correct": n10, "only_b_correct": n01, "exact_mcnemar_p": p})
    off = np.array([Sbar[i, np.abs(RS.BINS - RS.BINS[Sbar[i].argmax()]) > OFF_PEAK_BPM].sum() for i in range(332)])
    q25, q50, q75 = np.percentile(off, [25, 50, 75])
    from scipy.stats import spearmanr
    rho = float(spearmanr(off, np.abs(D["global_mean"] - D["local_average_4bins"]))[0])
    tests.append({"ensemble_definition": "decode seed-averaged distribution (primary)",
                  "contrast": f"off-peak salience mass (> {OFF_PEAK_BPM:g} breaths/min from the argmax)",
                  "median": q50, "q25": q25, "q75": q75, "spearman_with_abs_mean_minus_local": rho})
    C.write_new_csv(od / "p3_decoding.csv", pd.DataFrame(rows))
    C.write_new_csv(od / "p3_decoding_tests.csv", pd.DataFrame(tests))
    C.write_new_csv(od / "p3_bias_by_reference_bin.csv", pd.DataFrame(bias))
    log(f"[A18 P3] identity gate passed (max dev {max(dev):.1e}); decoding variants written")


# --------------------------------------------------------------------------------------------- P4
def p4_attribution(od: Path, coh: pd.DataFrame, log):
    y = coh.gt_tachy.to_numpy(int)
    ens = {k: cohort_aligned(rd(FILES[k]), coh, FILES[k].name) for k in ("E", "P", "P6", "R0")}
    sc = {k: d.tachy_score.to_numpy(float) for k, d in ens.items()}
    if np.max(np.abs(sc["R0"] - (ens["R0"].pred_rr_bpm.to_numpy(float) - coh.threshold_bpm.to_numpy(float)))) > 1e-9:
        C.stop("A18 P4: the registered R0 score is not the rate margin")
    au = {k: auroc(y, v) for k, v in sc.items()}
    for k, v in REGISTERED_AUROC.items():
        if abs(au[k] - v) > TOL_REG:
            C.stop(f"A18 P4: {k} AUROC {au[k]!r} does not reproduce the registered {v!r}")
    lab = {"E": "RespSalience six-seed (R2)", "R0": "regression rung R0 six-seed", "P6": "PRISM six-seed", "P": "PRISM single seed (registered comparator)"}
    tests = []
    for a, b in (("R0", "P6"), ("R0", "P"), ("E", "R0"), ("E", "P6"), ("E", "P"), ("P6", "P")):
        aa, ab, p = delong_test(y, sc[a], sc[b])
        tests.append({"contrast": f"{lab[a]} vs {lab[b]}", "auroc_a": aa, "auroc_b": ab, "delta": aa - ab, "paired_delong_p": p})
    seeds = {"RespSalience": seeds_aligned(rd(FILES["E_seeds"]), coh, "primary_seeds"),
             "R0": seeds_aligned(rd(FILES["R0_seeds"]), coh, "reghead_seeds"),
             "PRISM": seeds_aligned(rd(FILES["P_seeds"]), coh, "prism_seeds")}
    single = []
    for name, dd in seeds.items():
        for s, d in dd.items():
            single.append({"system": name, "seed": s, "auroc": auroc(y, d.tachy_score.to_numpy(float))})
    S1 = pd.DataFrame(single)
    pairs = []
    for a in ("RespSalience", "R0"):
        for sa in seeds[a]:
            for sb in seeds["PRISM"]:
                pairs.append({"a": a, "seed_a": sa, "seed_prism": sb,
                              "delta": float(S1[(S1.system == a) & (S1.seed == sa)].auroc.iloc[0]
                                             - S1[(S1.system == "PRISM") & (S1.seed == sb)].auroc.iloc[0])})
    Pp = pd.DataFrame(pairs)
    summ = []
    for name in seeds:
        v = S1[S1.system == name].auroc
        summ.append({"system": name, "single_seed_mean": v.mean(), "single_seed_sd": v.std(ddof=1),
                     "single_seed_min": v.min(), "single_seed_max": v.max()})
    for a in ("RespSalience", "R0"):
        v = Pp[Pp.a == a].delta
        summ.append({"system": f"{a} minus PRISM, all 36 single-seed pairs", "single_seed_mean": v.mean(),
                     "single_seed_sd": v.std(ddof=1), "single_seed_min": v.min(), "single_seed_max": v.max()})
    dec = [{"step": "PRISM single -> PRISM six-seed (ensembling PRISM)", "delta": au["P6"] - au["P"]},
           {"step": "PRISM six-seed -> R0 six-seed (signal window, network, loss; regression read-out)", "delta": au["R0"] - au["P6"]},
           {"step": "R0 six-seed -> RespSalience six-seed (decision-aware read-out)", "delta": au["E"] - au["R0"]},
           {"step": "total: PRISM single -> RespSalience six-seed", "delta": au["E"] - au["P"]}]
    C.write_new_csv(od / "p4_attribution_tests.csv", pd.DataFrame(tests))
    C.write_new_csv(od / "p4_single_seed_auroc.csv", S1)
    C.write_new_csv(od / "p4_single_seed_summary.csv", pd.DataFrame(summ))
    C.write_new_csv(od / "p4_decomposition.csv", pd.DataFrame(dec))
    log("[A18 P4] registered AUROCs reproduced (E, R0, P6); attribution tables written")


# --------------------------------------------------------------------------------------------- P5
def p5_spse90(od: Path, coh: pd.DataFrame, log):
    B, matched, finite = A6.load_baselines()
    if len(finite) != 298:
        C.stop(f"A18 P5: matched set holds {len(finite)} children, expected 298")
    E = rd(FILES["E"]).set_index("subject_id"); P = rd(FILES["P"]).set_index("subject_id")
    sysd = {"RespSalience": E, "PRISM-Breath": P, **B}
    ids = np.asarray(finite); y = coh.loc[ids, "gt_tachy"].to_numpy(int)
    S = {k: d.loc[ids, "tachy_score"].to_numpy(float) for k, d in sysd.items()}
    reg = rd(S10_CSV).set_index("model")
    point = {k: sp_at_se90(y, s) for k, s in S.items()}
    for k, v in point.items():
        if k not in reg.index or abs(v - float(reg.at[k, "sp_at_se90"])) > TOL_REG:
            C.stop(f"A18 P5: {k} Sp@Se90 does not reproduce Table S10")
    comps = [k for k in S if k != "RespSalience"]
    rng = np.random.default_rng([SEED, 18, 5])
    n = len(ids); deltas = {k: [] for k in comps}; skipped = 0
    for _ in range(N_BOOT_P5):
        i = rng.integers(0, n, n)
        if y[i].sum() in (0, n):
            skipped += 1; continue
        e = sp_at_se90(y[i], S["RespSalience"][i])
        for k in comps:
            deltas[k].append(e - sp_at_se90(y[i], S[k][i]))
    rows = []
    for k in comps:
        v = np.asarray(deltas[k])
        rows.append({"comparison": f"RespSalience minus {k}", "n": n, "n_tachypneic": int(y.sum()),
                     "sp_at_se90_respsalience": point["RespSalience"], "sp_at_se90_comparator": point[k],
                     "delta": point["RespSalience"] - point[k], "ci_low": float(np.percentile(v, 2.5)),
                     "ci_high": float(np.percentile(v, 97.5)), "share_resamples_delta_le_0": float(np.mean(v <= 0)),
                     "n_resamples_used": len(v), "n_resamples_skipped": skipped})
    C.write_new_csv(od / "p5_spse90_paired.csv", pd.DataFrame(rows))
    log(f"[A18 P5] Table S10 Sp@Se90 point values reproduced for {len(point)} systems; paired deltas written")


# --------------------------------------------------------------------------------------------- Part 2
def prep_core(x) -> np.ndarray:
    """RS.prep without its pad/crop step: detrend, Butterworth(3) 0.1-1.7 Hz filtfilt, z-score (same expressions)."""
    x = np.asarray(x, float)
    x = ss.detrend(x); b, a = ss.butter(3, [0.1 / (RS.FS / 2), 1.7 / (RS.FS / 2)], btype="band"); x = ss.filtfilt(b, a, x)
    x = (x - x.mean()) / (x.std() + 1e-6)
    return x.astype(np.float32)


def load_inputs(ids, sig_dir, scope, cohort, window: bool):
    """T.load_signals' checks; then the full 1,440 samples (window=False) or the central 300, preprocessed by prep_core.
    Every signal also checks that prep_core on the full signal equals RS.prep bit for bit."""
    coh = cohort.set_index("subject_id"); X, meta = [], []
    for s in ids:
        f = sig_dir / C.signal_name(s, coh.at[s, "video_id"])
        if not f.is_file():
            C.stop(f"{scope}: signal file missing for {s} ({f})")
        z = np.load(f, allow_pickle=False)
        fl = np.asarray(z["flow"], dtype=float)
        if fl.shape != (C.SIGNAL_LEN,) or not np.all(np.isfinite(fl)):
            C.stop(f"{scope}: invalid flow for {s}")
        if str(z["rv2_extractor_id"]) != scope:
            C.stop(f"{s}: signal from extractor {z['rv2_extractor_id']} used for {scope}")
        if abs(float(z["gt"]) - float(coh.at[s, "gt_rr_bpm"])) > 1e-6:
            C.stop(f"{s}: signal gt disagrees with cohort")
        full = prep_core(fl)
        if not np.array_equal(full, RS.prep(fl)):
            C.stop(f"{s}: prep_core differs from RS.prep on the full signal")
        x = prep_core(fl[WIN_START:WIN_START + WIN]) if window else full
        if x.shape != ((WIN,) if window else (RS.N,)) or not np.all(np.isfinite(x)):
            C.stop(f"{s}: invalid preprocessed input")
        X.append(x)
        meta.append({"subject_id": s, "signal_path": str(f.relative_to(C.ROOT)),
                     "extractor_checkpoint_hash": str(z["rv2_extractor_ckpt_sha256"])})
    return np.stack(X).astype(np.float32), pd.DataFrame(meta)


def fit_predict(Xtr, Ytr, Xte, thr, seed: int, epochs: int = T.EPOCHS):
    """The primary role's fit (rv2_train_salience.one_fit), statement for statement, on the given inputs."""
    import torch
    import torch.nn as nn
    dev = RS.DEV
    RS.set_seed(seed, deterministic=True)
    enc, head = RS.Encoder().to(dev), RS.SalHead().to(dev)
    opt = torch.optim.Adam(list(enc.parameters()) + list(head.parameters()), T.LR, weight_decay=T.WD)
    lf = nn.BCELoss()
    Xtr_t, Ytr_t, Xte_t = (torch.tensor(Xtr, device=dev), torch.tensor(Ytr, device=dev), torch.tensor(Xte, device=dev))
    idx = np.arange(len(Xtr_t))
    for ep in range(epochs):
        enc.train(); head.train(); np.random.shuffle(idx)
        for i in range(0, len(idx), T.BATCH):
            b = idx[i:i + T.BATCH]; opt.zero_grad(); lf(head(enc(Xtr_t[b].unsqueeze(1))), Ytr_t[b]).backward(); opt.step()
    enc.eval(); head.eval()
    binsT = torch.tensor(RS.BINS, device=dev)
    with torch.no_grad():
        sal = head(enc(Xte_t.unsqueeze(1))); saln = sal / (sal.sum(1, keepdim=True) + 1e-8)
        pr = (saln * binsT).sum(1).cpu().numpy()
        thr_t = torch.tensor(np.asarray(thr, float), device=dev)
        pb = torch.stack([saln[q, binsT >= thr_t[q]].sum() for q in range(len(saln))]).cpu().numpy()
        saln_np = saln.cpu().numpy().astype(np.float32)
    state = ({kk: v.cpu() for kk, v in enc.state_dict().items()}, {kk: v.cpu() for kk, v in head.state_dict().items()})
    del enc, head, Xtr_t, Ytr_t, Xte_t
    if dev == "cuda":
        torch.cuda.empty_cache()
    return pr, pb, saln_np, state


def fold_data(k, cohort, outer, window: bool):
    plan = T.fit_plan("primary", k, None, cohort, outer, None)     # identical subject sets to the primary role
    require_gate(plan["gate"], plan["scope"])
    Xtr, _ = load_inputs(plan["train"], plan["sig_dir"], plan["scope"], cohort, window)
    Xte, mte = load_inputs(plan["pred"], plan["sig_dir"], plan["scope"], cohort, window)
    coh = cohort.set_index("subject_id")
    Ytr = np.stack([RS.gauss(float(coh.at[s, "gt_rr_bpm"])) for s in plan["train"]])
    thr = coh.loc[plan["pred"], "threshold_bpm"].to_numpy(float)
    return plan, Xtr, Ytr, Xte, mte, thr


def code_path_check(cohort, outer, log) -> dict:
    """Positive control: the A18 loader + fit, on the FULL 57.6-s input, must reproduce registered primary outer0/seed0."""
    plan, Xtr, Ytr, Xte, _, thr = fold_data(0, cohort, outer, window=False)
    pr, pb, _, _ = fit_predict(Xtr, Ytr, Xte, thr, 0)
    reg = rd(C.OUT / "models" / "primary" / "outer0" / "seed0" / "predictions.csv")
    if list(reg.subject_id) != plan["pred"]:
        C.stop("A18 check: registered outer0/seed0 predictions are not in plan order")
    d_rate = float(np.max(np.abs(pr - reg.pred_rr_bpm.to_numpy(float))))
    d_score = float(np.max(np.abs(pb - reg.tachy_score.to_numpy(float))))
    log(f"[A18 check] 57.6-s code path vs registered primary outer0/seed0: max |d rate| {d_rate:.3e}, max |d score| {d_score:.3e}")
    if max(d_rate, d_score) > TOL_REPRO:
        C.stop("A18 check: the A18 training path does not reproduce the registered primary fit")
    return {"code_path_max_abs_rate_diff": d_rate, "code_path_max_abs_score_diff": d_score}


def train_window(out: Path, cohort, outer, log, smoke: bool = False):
    import torch
    coh = cohort.set_index("subject_id")
    for k in ([0] if smoke else range(5)):
        cache = None
        for seed in ([0] if smoke else SEEDS):
            od = out / "models" / ROLE / f"outer{k}" / f"seed{seed}"
            if (od / "DONE.json").exists():
                log(f"[skip] {ROLE} outer{k} seed{seed} (done)"); continue
            if od.exists():
                dest = od.parent / "_failed_attempts" / f"{od.name}_{time.strftime('%Y%m%d-%H%M%S')}"
                dest.parent.mkdir(parents=True, exist_ok=True); os.replace(od, dest)
            if cache is None:
                cache = fold_data(k, cohort, outer, window=True)
            plan, Xtr, Ytr, Xte, mte, thr = cache
            if Xtr.shape[1] != WIN or Xte.shape[1] != WIN:
                C.stop("A18: window inputs are not 300 samples")
            t0 = time.time()
            pr, pb, saln_np, (enc_sd, head_sd) = fit_predict(Xtr, Ytr, Xte, thr, seed, epochs=1 if smoke else T.EPOCHS)
            if not (np.all(np.isfinite(pr)) and np.all(np.isfinite(pb))):
                C.stop(f"{ROLE} outer{k} seed{seed}: non-finite predictions")
            od.mkdir(parents=True)
            ck = od / "resp_salience_window12_final.pt"
            torch.save({"format_version": RS.CKPT_FORMAT, "model": "RespSalience, 12-s input window (addendum A18)",
                        "encoder_state_dict": enc_sd, "head_state_dict": head_sd,
                        "config": {"bins_bpm": RS.BINS.tolist(), "fs_hz": RS.FS, "window_samples": WIN,
                                   "window_start_sample": WIN_START, "channel": "flow", "bandpass_hz": [0.1, 1.7],
                                   "ssl_pretrain": False, "epochs": 1 if smoke else T.EPOCHS, "seed": seed, "role": ROLE,
                                   "scope": plan["scope"], "outer_fold": k, "train_ids_sha256": C.id_hash(plan["train"]),
                                   "n_train_signals": len(plan["train"]),
                                   "signal_dir": str(plan["sig_dir"].relative_to(C.ROOT)), "weights": "final_epoch"}}, ck)
            ck_sha = C.sha256_file(ck)
            P = coh.loc[plan["pred"]].reset_index()
            df = pd.DataFrame({
                "subject_id": P["subject_id"], "video_id": P["video_id"], "fold": k, "age_months": P["age_months"],
                "site": P["site"], "threshold_bpm": P["threshold_bpm"], "gt_rr_bpm": P["gt_rr_bpm"], "gt_tachy": P["gt_tachy"],
                "pred_rr_bpm": pr, "tachy_score": pb, "model_seed": seed, "extractor_fold": plan["scope"],
                "extractor_checkpoint_hash": mte["extractor_checkpoint_hash"].to_numpy(), "model_checkpoint_hash": ck_sha,
                "signal_path": mte["signal_path"].to_numpy(), "role": ROLE, "inner_fold": "",
                "age_band": P["age_band"], "sex": P["sex"], "model_train_ids_sha256": C.id_hash(plan["train"]),
                "n_train": len(plan["train"])})[T.PRED_COLS]
            df.to_csv(od / "predictions.csv", index=False)
            np.savez_compressed(od / "salience_distributions.npz", subject_id=np.array(plan["pred"]), bins_bpm=RS.BINS,
                                saln=saln_np)
            C.write_new_json(od / "DONE.json", {"role": ROLE, "scope": plan["scope"], "seed": seed,
                                                "n_train": len(plan["train"]), "n_pred": len(plan["pred"]),
                                                "window_samples": WIN, "window_start_sample": WIN_START,
                                                "model_checkpoint_sha256": ck_sha,
                                                "predictions_sha256": C.sha256_file(od / "predictions.csv"),
                                                "seconds": round(time.time() - t0, 1), "finished_utc": C.now_utc(),
                                                "script_sha256": C.sha256_file(Path(__file__)),
                                                "trainer_source_sha256": C.sha256_file(Path(RS.__file__)),
                                                "git_head": C.git_info()["commit"], "torch": torch.__version__,
                                                "smoke": smoke})
            log(f"[{ROLE}] outer{k} seed{seed}: n_train={len(plan['train'])} n_pred={len(plan['pred'])} {time.time() - t0:.1f}s")


def boot_ci(y, scores: dict, contrasts, rng, n_boot: int):
    n = len(y); acc = {k: [] for k in list(scores) + [f"{a}-{b}" for a, b in contrasts]}
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        if y[i].sum() in (0, n):
            continue
        a_ = {k: auroc(y[i], s[i]) for k, s in scores.items()}
        for k in scores:
            acc[k].append(a_[k])
        for a, b in contrasts:
            acc[f"{a}-{b}"].append(a_[a] - a_[b])
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)), len(v)) for k, v in acc.items()}


def part2_analysis(out: Path, cohort, log, checks: dict):
    coh = cohort.set_index("subject_id")
    fs = sorted((out / "models" / ROLE).glob("outer*/seed*/predictions.csv"))
    if len(fs) != 30:
        C.stop(f"A18 Part 2: {len(fs)} window fits found, expected 30")
    W = pd.concat([rd(f) for f in fs], ignore_index=True)
    Ws = seeds_aligned(W, coh, "window12 seeds")
    ens = Ws[0][["video_id", "fold", "age_months", "age_band", "site", "sex", "threshold_bpm", "gt_rr_bpm", "gt_tachy"]].copy()
    ens["pred_rr_bpm"] = np.mean([Ws[s].pred_rr_bpm.to_numpy(float) for s in SEEDS], axis=0)
    ens["tachy_score"] = np.mean([Ws[s].tachy_score.to_numpy(float) for s in SEEDS], axis=0)
    ens = ens.reset_index()
    C.write_new_csv(adir(out) / "window12_ensemble.csv", ens)
    ens = ens.set_index("subject_id").loc[coh.index]
    y = coh.gt_tachy.to_numpy(int); thr = coh.threshold_bpm.to_numpy(float); gt = coh.gt_rr_bpm.to_numpy(float)
    band = coh.age_band.to_numpy(str)
    E = cohort_aligned(rd(FILES["E"]), coh, "primary_ensemble")
    P = cohort_aligned(rd(FILES["P"]), coh, "prism_clean"); P6 = cohort_aligned(rd(FILES["P6"]), coh, "prism6_ensemble")
    sc = {"W12": ens.tachy_score.to_numpy(float), "W12_mean": ens.pred_rr_bpm.to_numpy(float) - thr,
          "E57": E.tachy_score.to_numpy(float), "P1": P.tachy_score.to_numpy(float), "P6": P6.tachy_score.to_numpy(float)}
    if abs(auroc(y, sc["E57"]) - REGISTERED_AUROC["E"]) > TOL_REG or abs(auroc(y, sc["P6"]) - REGISTERED_AUROC["P6"]) > TOL_REG:
        C.stop("A18 Part 2: registered comparator AUROCs do not reproduce")
    H = [("H18a", "W12", "P1", "RespSalience 12-s six-seed vs PRISM single seed (registered comparator)"),
         ("H18b", "W12", "P6", "RespSalience 12-s six-seed vs PRISM six-seed"),
         ("H18c", "E57", "W12", "RespSalience 57.6-s (registered) vs RespSalience 12-s, both six-seed"),
         ("H18d", "W12", "W12_mean", "threshold mass vs global-mean margin on the 12-s weights")]
    rng = np.random.default_rng([SEED, 18, 20])
    ci = boot_ci(y, sc, [(a, b) for _, a, b, _ in H], rng, N_BOOT_P2B)
    rows = []
    for hid, a, b, desc in H:
        aa, ab, p = delong_test(y, sc[a], sc[b])
        lo, hi, nb = ci[f"{a}-{b}"]
        rows.append({"hypothesis": hid, "contrast": desc, "auroc_a": aa, "auroc_b": ab, "delta": aa - ab,
                     "delta_ci_low": lo, "delta_ci_high": hi, "n_boot_used": nb, "paired_delong_p": p})
    Ht = pd.DataFrame(rows); Ht["bh_q"] = bh(Ht.paired_delong_p); Ht["significant_q_lt_0.05"] = Ht.bh_q < 0.05
    C.write_new_csv(adir(out) / "part2_hypotheses.csv", Ht)
    met = []
    for key, lab, r in (("W12", "RespSalience 12-s six-seed", ens.pred_rr_bpm.to_numpy(float)),
                        ("E57", "RespSalience 57.6-s six-seed (registered)", E.pred_rr_bpm.to_numpy(float)),
                        ("P1", "PRISM single seed", P.pred_rr_bpm.to_numpy(float)),
                        ("P6", "PRISM six-seed", P6.pred_rr_bpm.to_numpy(float))):
        alert = r >= thr; lo, hi, _ = ci[key]
        rec = {"system": lab, "auroc": auroc(y, sc[key]), "auroc_ci_low": lo, "auroc_ci_high": hi,
               "rate_mae": float(np.abs(r - gt).mean()), "who_rule_sens": float(alert[y == 1].mean()),
               "who_rule_spec": float((~alert[y == 0]).mean()), "sp_at_se90": sp_at_se90(y, sc[key])}
        for bnd in BANDS:
            mb = band == bnd
            rec[f"auroc_{bnd}"] = auroc(y[mb], sc[key][mb])
        met.append(rec)
    for s in SEEDS:
        d = Ws[s]
        met.append({"system": f"RespSalience 12-s seed {s}", "auroc": auroc(y, d.tachy_score.to_numpy(float)),
                    "rate_mae": float(np.abs(d.pred_rr_bpm.to_numpy(float) - gt).mean())})
    C.write_new_csv(adir(out) / "part2_metrics.csv", pd.DataFrame(met))
    # determinism repeat: refit outer0/seed0 of the window role and compare with the saved fit
    cohort_df = cohort
    plan, Xtr, Ytr, Xte, _, thr0 = fold_data(0, cohort_df, C.load_outer_folds(cohort_df), window=True)
    pr, pb, _, _ = fit_predict(Xtr, Ytr, Xte, thr0, 0)
    saved = rd(out / "models" / ROLE / "outer0" / "seed0" / "predictions.csv")
    checks["repeat_outer0_seed0_max_abs_rate_diff"] = float(np.max(np.abs(pr - saved.pred_rr_bpm.to_numpy(float))))
    checks["repeat_outer0_seed0_max_abs_score_diff"] = float(np.max(np.abs(pb - saved.tachy_score.to_numpy(float))))
    checks["repeat_passes"] = max(checks["repeat_outer0_seed0_max_abs_rate_diff"], checks["repeat_outer0_seed0_max_abs_score_diff"]) <= TOL_REPRO
    C.write_new_json(adir(out) / "part2_checks.json", checks)
    log(f"[A18 Part 2] analysis written; determinism repeat passes: {checks['repeat_passes']}")


# --------------------------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("1", "2", "check"), required=True)
    ap.add_argument("--out", default=str(C.OUT))
    a = ap.parse_args()
    out = Path(a.out).resolve()
    real = out == C.OUT.resolve()
    if a.part == "check" and real:
        C.stop("--part check writes to a scratch directory only (pass --out)")
    if a.part != "check" and not real:
        C.stop("parts 1 and 2 write the registered outputs only")
    log = lambda s: print(s, flush=True)
    t0 = time.time()
    sha = record_protocol(out)
    od = adir(out)
    cohort = C.load_cohort(); coh = cohort.set_index("subject_id")
    if a.part in ("1", "check"):
        p1_triage(od, coh, log); p2_firing_point(od, log); p3_decoding(od, coh, log)
        p4_attribution(od, coh, log); p5_spse90(od, coh, log)
    if a.part in ("2", "check"):
        if C.free_ram_gb() < 3.0:
            C.stop(f"A18 Part 2: only {C.free_ram_gb():.1f} GB host RAM free (need 3)")
        outer = C.load_outer_folds(cohort)
        checks = {"addendum_sha256": sha, "script_commit": C.git_info()["commit"], "started_utc": C.now_utc()}
        checks.update(code_path_check(cohort, outer, log))
        if a.part == "check":
            train_window(out, cohort, outer, log, smoke=True)
            w = rd(out / "models" / ROLE / "outer0" / "seed0" / "predictions.csv")
            log(f"[A18 check] smoke fit wrote {len(w)} rows, finite: {bool(np.all(np.isfinite(w.pred_rr_bpm)))}")
        else:
            train_window(out, cohort, outer, log)
            part2_analysis(out, cohort, log, checks)
    log(f"[A18] part {a.part} done ({(time.time() - t0) / 60:.1f} min)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
