"""Addendum A13 (analysis_protocol_addendum_A13.yaml, deviation D27) -- SECONDARY, DESCRIPTIVE: clinical framing of the
registered Pediatric-RR predictions. No model is trained, selected or re-run; every input is a saved, registered output.

Part 1, the population. Cough and difficult breathing (history or observed) from the dataset's own metadata: how much
of the cohort is the WHO IMCI population, in which counting breaths is indicated.
Part 2, where the camera's rate estimate stops being a measurement. Per age band and system (primary RespSalience
ensemble; PRISM clean): bias and spread of the estimated rate by reference-rate bin; the linear calibration slope; and
the effective alert threshold -- the true rate at which the WHO rule applied to the estimate fires on average
(isotonic fit of the estimate on the reference), with a bootstrap interval. A WHO cut-off above the rates the estimate
can reach makes regression-then-threshold unable to alert by construction.
Part 3, performance against an imperfect reference. The reference is a two-reader video-expert-panel consensus with
its own error. Every metric is recomputed over 2,000 plausible references RR* = consensus + e, e ~ N(0, sigma^2), and
averaged, by age band (sigma 1.35 breaths/min primary; 1.0 and 2.0 as sensitivity).
Part 4, human comparators. (a) The primary score's specificity at the sensitivity that trained manual counters and the
ChARM counter reached against the same expert panel in the same RESPIRE population (and routine health workers,
pooled), beside the registered WHO rule and nested operating point. (b) Screen-and-defer: the children whose scores
lie closest to their nested cut-off (chosen on inner folds) get a simulated manual count -- reference + normal error
with the SD implied by the published share of counts within +-2 breaths/min -- instead of the camera's decision.

    python scripts/rerun_v2/rv2_addendum_a13.py              # step S44; CPU only, minutes
    ... --out <dir> --synthetic --n-draws N --n-boot N       (pre-freeze tests only; real outputs refuse them)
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
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import rv2_common as C          # noqa: E402

ADDENDUM = HERE / "analysis_protocol_addendum_A13.yaml"
SEED = 20261125
DTA = C.ROOT / "data" / "Video Dataset for Respiratory Rate Counting in Children" / "Stata File" / \
    "Data Respiratory Rate Counting from Video Recording.dta"
PRED = C.OUT / "predictions"
SYSTEMS = {"RespSalience primary ensemble": PRED / "primary_ensemble" / "primary_ensemble.csv",
           "PRISM clean": PRED / "prism_clean" / "prism_clean.csv"}
NESTED = PRED / "primary_ensemble" / "nested_decisions_full_6seed.csv"
BANDS = ("<2mo", "2-12mo", "12-60mo")
BINS = (0, 30, 40, 50, 60, 70, 200)                 # reference-rate bins, breaths/min
SIGMAS = (1.35, 1.0, 2.0)                           # consensus error SD; the first is primary
N_DRAWS, N_BOOT = 2000, 2000
FLIP_P = 0.05                                        # a child is 'borderline' if its label flips in >= 5% of draws
THRESHOLDS = C.OUT / "selected_thresholds.csv"
# Part 4: published accuracy against the same video-expert-panel reference in the same RESPIRE population (Bangladesh),
# and pooled routine practice. (name, sensitivity, specificity, share of counts within +-2 breaths/min, source)
COMPARATORS = (
    ("trained physicians, manual count", 0.984, 0.967, 0.679, "Khan AM, PhD thesis, Univ. Edinburgh 2023 (n=184)"),
    ("community health care providers, manual count", 1.000, 0.956, 0.777, "Khan AM, PhD thesis, Univ. Edinburgh 2023 (n=103)"),
    ("ChARM automated counter", 0.958, 0.935, 0.681, "Khan AM et al., BMC Digit Health 2025;3:32 (n=257)"),
    ("routine non-physician health workers (pooled)", 0.78, 0.86, 0.39, "Khan AM et al., J Glob Health 2022;12:04037"))
# simulated counters for screen-and-defer: count = reference + N(0, sd^2), sd from the share within +-2 (normal approx.)
DEFER_COUNTERS = ("trained physicians, manual count", "routine non-physician health workers (pooled)")
DEFER_FRACTIONS = (0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50)
TPP = (0.90, 0.70)                                   # sensitivity, specificity goal (WHO triage-style target)


def adir(a) -> Path:
    return Path(a.out) / "addendum_A13"


def record_protocol(a) -> str:
    d = adir(a); d.mkdir(parents=True, exist_ok=True)
    dst, sha = d / ADDENDUM.name, C.sha256_file(ADDENDUM)
    if dst.exists():
        if C.sha256_file(dst) != sha:
            C.stop("analysis_protocol_addendum_A13.yaml differs from the copy used for earlier A13 outputs")
    else:
        shutil.copyfile(ADDENDUM, dst)
    return sha


def auroc(y, s) -> float:
    y = np.asarray(y, bool); n1 = int(y.sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def sens_spec(y, alert):
    y, alert = np.asarray(y, bool), np.asarray(alert, bool)
    se = float(alert[y].mean()) if y.any() else float("nan")
    sp = float((~alert[~y]).mean()) if (~y).any() else float("nan")
    return se, sp


# --------------------------------------------------------------------------------------------- #
def load(synthetic: bool):
    if synthetic:
        return synth()
    sysd = {}
    for name, path in SYSTEMS.items():
        d = pd.read_csv(path)
        need = {"subject_id", "video_id", "age_months", "threshold_bpm", "gt_rr_bpm", "gt_tachy", "pred_rr_bpm",
                "tachy_score"}
        if need - set(d.columns):
            C.stop(f"A13: {path.name} lacks {sorted(need - set(d.columns))}")
        sysd[name] = d
    nest = pd.read_csv(NESTED)
    meta = pd.read_stata(DTA, convert_categoricals=False)
    a, b = sysd["RespSalience primary ensemble"], sysd["PRISM clean"]
    key = ["subject_id", "video_id"]
    if len(a) != 332 or len(b) != 332 or len(nest) != 332:
        C.stop("A13: expected 332 children in every registered prediction file")
    m = a[key + ["gt_rr_bpm"]].merge(b[key + ["gt_rr_bpm"]], on=key, suffixes=("", "_p"))
    m = m.merge(nest[key + ["gt_rr_bpm"]], on=key, suffixes=("", "_n"))
    if len(m) != 332 or np.max(np.abs(m.gt_rr_bpm - m.gt_rr_bpm_p)) > 1e-9 or np.max(np.abs(m.gt_rr_bpm - m.gt_rr_bpm_n)) > 1e-9:
        C.stop("A13: the registered files do not describe the same 332 children with the same reference rates")
    if len(meta) != 332:
        C.stop("A13: expected 332 rows in the dataset metadata")
    return sysd, nest, meta


def synth():
    rng = np.random.default_rng(11); n = 332
    age = rng.integers(0, 60, n); thr = np.where(age < 2, 60.0, np.where(age < 12, 50.0, 40.0))
    gt = np.clip(rng.normal(40, 12, n), 16, 96)
    base = pd.DataFrame({"subject_id": [f"S{i}" for i in range(n)], "video_id": "v", "age_months": age, "threshold_bpm": thr,
                         "gt_rr_bpm": gt, "gt_tachy": (gt >= thr).astype(int)})
    sysd = {}
    for k, name in enumerate(SYSTEMS):
        est = 30 + 0.4 * (gt - 30) + rng.normal(0, 4, n)
        sysd[name] = base.assign(pred_rr_bpm=est, tachy_score=1 / (1 + np.exp(-(gt - thr + rng.normal(0, 6, n)) / 4)))
    ens = sysd["RespSalience primary ensemble"]
    nest = base.assign(fold=np.arange(n) % 5, age_band=band_of(age), pred_rr_bpm=ens.pred_rr_bpm,
                       tachy_score=ens.tachy_score, op_positive=(ens.tachy_score >= 0.3).astype(int))
    meta = pd.DataFrame({"cough_history": rng.choice([1, 2], n, p=[0.95, 0.05]), "cough_observed": rng.choice([1, 2], n),
                         "diff_breath_history": rng.choice([1, 2], n), "diff_breath_observed": rng.choice([1, 2], n),
                         "age": age, "respiratory_rate": gt})
    return sysd, nest, meta


def synth_thresholds(nest):
    """Pre-freeze tests only: a cut-off table under which the synthetic op_positive equals score >= cut-off."""
    rows = [{"ensemble": "full_6seed", "outer_fold": k, "age_band": b, "op_cutoff": 0.3} for k in range(5) for b in BANDS]
    return pd.DataFrame(rows)


def band_of(age):
    age = np.asarray(age)
    return np.where(age < 2, "<2mo", np.where(age < 12, "2-12mo", "12-60mo"))


# --------------------------------------------------------------------------------------------- #
def part1(meta) -> pd.DataFrame:
    yes = lambda c: meta[c] == 1
    elig = yes("cough_history") | yes("cough_observed") | yes("diff_breath_history") | yes("diff_breath_observed")
    thr = np.where(meta.age < 2, 60.0, np.where(meta.age < 12, 50.0, 40.0))
    tachy = meta.respiratory_rate >= thr
    rows = [{"group": "all", "n": len(meta), "tachypneic": int(tachy.sum())}]
    for c in ("cough_history", "cough_observed", "diff_breath_history", "diff_breath_observed"):
        rows.append({"group": c, "n": int(yes(c).sum()), "tachypneic": int((yes(c) & tachy).sum())})
    rows.append({"group": "IMCI-eligible (any cough or difficult breathing)", "n": int(elig.sum()),
                 "tachypneic": int((elig & tachy).sum())})
    rows.append({"group": "not IMCI-eligible", "n": int((~elig).sum()), "tachypneic": int((~elig & tachy).sum())})
    return pd.DataFrame(rows)


def part2(sysd, n_boot: int):
    from sklearn.isotonic import IsotonicRegression
    bins, eff = [], []
    rng = np.random.default_rng([SEED, 20])
    for name, d in sysd.items():
        band = band_of(d.age_months); err = d.pred_rr_bpm - d.gt_rr_bpm
        for b in BANDS + ("pooled",):
            sel = np.ones(len(d), bool) if b == "pooled" else band == b
            for lo, hi in zip(BINS[:-1], BINS[1:]):
                s = sel & (d.gt_rr_bpm >= lo) & (d.gt_rr_bpm < hi)
                if s.sum():
                    bins.append({"system": name, "age_band": b, "reference_bin": f"{lo}-{hi if hi < 200 else ''}",
                                 "n": int(s.sum()), "mean_reference": float(d.gt_rr_bpm[s].mean()),
                                 "mean_estimate": float(d.pred_rr_bpm[s].mean()), "bias": float(err[s].mean()),
                                 "sd_error": float(err[s].std(ddof=1)) if s.sum() > 1 else float("nan"),
                                 "mae": float(err[s].abs().mean())})
            if b == "pooled":
                continue
            x, y, thr = d.gt_rr_bpm[sel].to_numpy(), d.pred_rr_bpm[sel].to_numpy(), float(d.threshold_bpm[sel].iloc[0])

            def effective(xx, yy):
                iso = IsotonicRegression(increasing=True, out_of_bounds="clip").fit(xx, yy)
                grid = np.linspace(xx.min(), xx.max(), 2001); f = iso.predict(grid)
                hit = np.flatnonzero(f >= thr)
                return (float(grid[hit[0]]) if len(hit) else float("inf")), float(f.max())
            r_star, top = effective(x, y)
            slope, icpt = np.polyfit(x, y, 1)
            bs = []
            for _ in range(n_boot):
                i = rng.integers(0, len(x), len(x))
                bs.append(effective(x[i], y[i])[0] if len(np.unique(x[i])) > 2 else np.nan)
            bs = np.array(bs); fin = np.isfinite(bs)
            eff.append({"system": name, "age_band": b, "who_threshold": thr, "n": int(sel.sum()),
                        "n_tachypneic": int((x >= thr).sum()), "max_reference": float(x.max()),
                        "calibration_slope": float(slope), "calibration_intercept": float(icpt),
                        "highest_fitted_estimate": top, "effective_alert_threshold": r_star,
                        "share_boot_not_reached": float(np.mean(~fin)),
                        "eff_ci_low": float(np.percentile(bs[fin], 2.5)) if fin.sum() > 20 else float("nan"),
                        "eff_ci_high": float(np.percentile(bs[fin], 97.5)) if fin.sum() > 20 else float("nan"),
                        "alerts_by_construction_impossible": bool(not np.isfinite(r_star))})
    return pd.DataFrame(bins), pd.DataFrame(eff)


def part3(sysd, nest, n_draws: int):
    a = sysd["RespSalience primary ensemble"]; key = ["subject_id", "video_id"]
    d = a[key + ["age_months", "threshold_bpm", "gt_rr_bpm"]].copy()
    for name, s in sysd.items():
        s = s.set_index(key).loc[list(zip(d.subject_id, d.video_id))]
        d[f"score|{name}"] = s.tachy_score.to_numpy(); d[f"rate|{name}"] = s.pred_rr_bpm.to_numpy()
    d["op|RespSalience primary ensemble"] = nest.set_index(key).loc[list(zip(d.subject_id, d.video_id))].op_positive.to_numpy()
    band = band_of(d.age_months); thr = d.threshold_bpm.to_numpy(); gt = d.gt_rr_bpm.to_numpy()
    rows, flips = [], []
    for si, sigma in enumerate((0.0,) + SIGMAS):
        rng = np.random.default_rng([SEED, 30, si])
        E = rng.standard_normal((n_draws if sigma else 1, len(d))) * sigma
        Y = (gt[None, :] + E) >= thr[None, :]
        if sigma:
            pf = Y.mean(0); flip = np.minimum(pf, 1 - pf)
            for b in BANDS + ("pooled",):
                sel = np.ones(len(d), bool) if b == "pooled" else band == b
                flips.append({"sigma": sigma, "age_band": b, "n": int(sel.sum()),
                              "children_flipping_in_5pct_of_draws": int((flip[sel] >= FLIP_P).sum())})
        for b in BANDS + ("pooled",):
            sel = np.ones(len(d), bool) if b == "pooled" else band == b
            res = {}
            for name in sysd:
                sc, rt = d[f"score|{name}"].to_numpy()[sel], d[f"rate|{name}"].to_numpy()[sel]
                res[f"auroc|{name}"] = [auroc(y[sel], sc) for y in Y]
                ss = [sens_spec(y[sel], rt >= thr[sel]) for y in Y]
                res[f"who_rule_sens|{name}"] = [x[0] for x in ss]; res[f"who_rule_spec|{name}"] = [x[1] for x in ss]
            op = d["op|RespSalience primary ensemble"].to_numpy()[sel].astype(bool)
            ss = [sens_spec(y[sel], op) for y in Y]
            res["nested_op_sens|RespSalience primary ensemble"] = [x[0] for x in ss]
            res["nested_op_spec|RespSalience primary ensemble"] = [x[1] for x in ss]
            for k, v in res.items():
                metric, system = k.split("|")
                v = np.asarray(v, float)
                rows.append({"sigma": sigma, "age_band": b, "system": system, "metric": metric,
                             "mean": float(np.nanmean(v)), "p2_5": float(np.nanpercentile(v, 2.5)),
                             "p97_5": float(np.nanpercentile(v, 97.5)), "n_draws": int(len(v))})
    return pd.DataFrame(rows), pd.DataFrame(flips)


def counter_sd(within2: float) -> float:
    """Error SD of a count whose share within +-2 breaths/min of the reference is `within2`, if errors are normal."""
    from scipy.stats import norm
    return float(2.0 / norm.ppf((1 + within2) / 2))


def part4(nest, thresholds, n_draws: int):
    """(a) the primary score's specificity at each comparator's sensitivity, on the registered reference; the WHO rule
    and the nested operating point beside them. (b) screen-and-defer: the children closest to their fold's and band's
    nested cut-off (chosen on inner folds; no outer label is used to rank them) get a simulated manual count instead of
    the camera's decision."""
    d = nest.copy()
    t = thresholds[thresholds.ensemble == "full_6seed"][["outer_fold", "age_band", "op_cutoff"]]
    d = d.merge(t, left_on=["fold", "age_band"], right_on=["outer_fold", "age_band"], how="left")
    if d.op_cutoff.isna().any() or ((d.tachy_score >= d.op_cutoff).astype(int) != d.op_positive).any():
        C.stop("A13: the registered nested decisions are not score >= the registered cut-off")
    band, y = d.age_band.to_numpy(), d.gt_tachy.to_numpy().astype(bool)
    score, op = d.tachy_score.to_numpy(), d.op_positive.to_numpy().astype(bool)
    who = (d.pred_rr_bpm >= d.threshold_bpm).to_numpy()
    rows = []
    for b in BANDS + ("pooled",):
        sel = np.ones(len(d), bool) if b == "pooled" else band == b
        yy, ss = y[sel], score[sel]
        for name, se_c, sp_c, w2, src in COMPARATORS:
            cuts = np.sort(np.unique(ss))[::-1]
            ok = [c for c in cuts if np.mean(ss[yy] >= c) >= se_c - 1e-12]
            cut = ok[0] if ok else cuts[-1]
            se_o, sp_o = sens_spec(yy, ss >= cut)
            rows.append({"age_band": b, "comparator": name, "source": src, "comparator_sens": se_c, "comparator_spec": sp_c,
                         "camera_sens_at_matched_sens": se_o, "camera_spec_at_matched_sens": sp_o,
                         "spec_difference_camera_minus_comparator": sp_o - sp_c, "n": int(sel.sum()), "n_pos": int(yy.sum())})
        for rule, alert in (("WHO rule on the estimated rate", who[sel]), ("nested operating point", op[sel])):
            se_o, sp_o = sens_spec(yy, alert)
            rows.append({"age_band": b, "comparator": f"camera: {rule}", "source": "registered", "comparator_sens": np.nan,
                         "comparator_spec": np.nan, "camera_sens_at_matched_sens": se_o, "camera_spec_at_matched_sens": sp_o,
                         "spec_difference_camera_minus_comparator": np.nan, "n": int(sel.sum()), "n_pos": int(yy.sum())})
    A = pd.DataFrame(rows)
    # (b) screen-and-defer
    dist = np.abs(score - d.op_cutoff.to_numpy())
    order = np.lexsort((d.subject_id.to_numpy(), dist))           # nearest the cut-off first; ties by id
    gt, thr = d.gt_rr_bpm.to_numpy(), d.threshold_bpm.to_numpy()
    sds = {c[0]: counter_sd(c[3]) for c in COMPARATORS}
    out = []
    for ci, cname in enumerate(DEFER_COUNTERS):
        rng = np.random.default_rng([SEED, 40, ci])
        H = (gt[None, :] + sds[cname] * rng.standard_normal((n_draws, len(d)))) >= thr[None, :]   # simulated counts
        for f in DEFER_FRACTIONS:
            k = int(round(f * len(d))); deferred = np.zeros(len(d), bool); deferred[order[:k]] = True
            final = np.where(deferred[None, :], H, op[None, :])
            for b in BANDS + ("pooled",):
                sel = np.ones(len(d), bool) if b == "pooled" else band == b
                ss_ = np.array([sens_spec(y[sel], fr[sel]) for fr in final])
                out.append({"counter": cname, "counter_error_sd": sds[cname], "deferred_fraction": f, "age_band": b,
                            "n": int(sel.sum()), "manual_counts": int(deferred[sel].sum()),
                            "sens_mean": float(ss_[:, 0].mean()), "sens_p2_5": float(np.percentile(ss_[:, 0], 2.5)),
                            "sens_p97_5": float(np.percentile(ss_[:, 0], 97.5)), "spec_mean": float(ss_[:, 1].mean()),
                            "spec_p2_5": float(np.percentile(ss_[:, 1], 2.5)), "spec_p97_5": float(np.percentile(ss_[:, 1], 97.5)),
                            "meets_tpp_on_average": bool(ss_[:, 0].mean() >= TPP[0] and ss_[:, 1].mean() >= TPP[1])})
        Hs = np.array([sens_spec(y, h) for h in H])               # the simulated counter alone, on the same children
        out.append({"counter": cname, "counter_error_sd": sds[cname], "deferred_fraction": 1.0, "age_band": "pooled",
                    "n": len(d), "manual_counts": len(d), "sens_mean": float(Hs[:, 0].mean()),
                    "sens_p2_5": float(np.percentile(Hs[:, 0], 2.5)), "sens_p97_5": float(np.percentile(Hs[:, 0], 97.5)),
                    "spec_mean": float(Hs[:, 1].mean()), "spec_p2_5": float(np.percentile(Hs[:, 1], 2.5)),
                    "spec_p97_5": float(np.percentile(Hs[:, 1], 97.5)),
                    "meets_tpp_on_average": bool(Hs[:, 0].mean() >= TPP[0] and Hs[:, 1].mean() >= TPP[1])})
    return A, pd.DataFrame(out)


# --------------------------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(C.OUT))
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--n-draws", type=int, default=N_DRAWS)
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    a = ap.parse_args()
    real = Path(a.out).resolve() == C.OUT.resolve()
    if real and (a.synthetic or a.n_draws != N_DRAWS or a.n_boot != N_BOOT):
        C.stop("real outputs refuse every override (synthetic, n-draws, n-boot)")
    t0 = time.time()
    sha = record_protocol(a)
    sysd, nest, meta = load(a.synthetic)
    P1 = part1(meta); C.write_new_csv(adir(a) / "population_imci.csv", P1)
    B2, E2 = part2(sysd, a.n_boot)
    C.write_new_csv(adir(a) / "estimate_by_reference_bin.csv", B2)
    C.write_new_csv(adir(a) / "effective_alert_threshold.csv", E2)
    M3, F3 = part3(sysd, nest, a.n_draws)
    C.write_new_csv(adir(a) / "imperfect_reference_metrics.csv", M3)
    C.write_new_csv(adir(a) / "imperfect_reference_borderline.csv", F3)
    thr_tab = synth_thresholds(nest) if a.synthetic else pd.read_csv(THRESHOLDS)
    A4, D4 = part4(nest, thr_tab, a.n_draws)
    C.write_new_csv(adir(a) / "human_comparators_matched_sensitivity.csv", A4)
    C.write_new_csv(adir(a) / "screen_and_defer.csv", D4)
    C.write_new_json(adir(a) / "summary.json", {
        "imci_eligible": int(P1.loc[P1.group.str.startswith("IMCI"), "n"].iloc[0]), "n": int(P1.n.iloc[0]),
        "effective_alert_threshold": E2[["system", "age_band", "who_threshold", "effective_alert_threshold",
                                         "highest_fitted_estimate", "calibration_slope"]].to_dict("records"),
        "synthetic": bool(a.synthetic), "minutes": round((time.time() - t0) / 60, 1), "finished_utc": C.now_utc()})
    mf = [{"claim_id": f"A13|effective_threshold|{r.system}|{r.age_band}", "analysis": "addendum A13 effective alert threshold",
           "method": "isotonic fit of estimate on reference; bootstrap of children", "metric": "effective_alert_threshold",
           "value": r.effective_alert_threshold, "ci_low": r.eff_ci_low, "ci_high": r.eff_ci_high, "n": r.n,
           "age_band": r.age_band, "p_value": np.nan, "source_table": "addendum_A13/effective_alert_threshold.csv"}
          for r in E2.itertuples()]
    mf += [{"claim_id": f"A13|imperfect_reference|sigma{r.sigma}|{r.system}|{r.metric}|{r.age_band}",
            "analysis": "addendum A13 metrics against plausible references", "method": "mean over draws RR* ~ N(consensus, sigma^2)",
            "metric": r.metric, "value": r.mean, "ci_low": r.p2_5, "ci_high": r.p97_5, "n": np.nan, "age_band": r.age_band,
            "p_value": np.nan, "source_table": "addendum_A13/imperfect_reference_metrics.csv"} for r in M3.itertuples()]
    mf += [{"claim_id": f"A13|matched_sensitivity|{r.comparator}|{r.age_band}", "analysis": "addendum A13 human comparators",
            "method": "camera specificity at the comparator's sensitivity (registered reference)", "metric": "camera_spec_at_matched_sens",
            "value": r.camera_spec_at_matched_sens, "ci_low": np.nan, "ci_high": np.nan, "n": r.n, "age_band": r.age_band,
            "p_value": np.nan, "source_table": "addendum_A13/human_comparators_matched_sensitivity.csv"} for r in A4.itertuples()]
    mf += [{"claim_id": f"A13|screen_and_defer|{r.counter}|{r.deferred_fraction}|{r.age_band}|{m}",
            "analysis": "addendum A13 screen-and-defer (simulated counter)", "method": "nearest-to-cut-off children deferred",
            "metric": m, "value": getattr(r, f"{m}_mean"), "ci_low": getattr(r, f"{m}_p2_5"), "ci_high": getattr(r, f"{m}_p97_5"),
            "n": r.n, "age_band": r.age_band, "p_value": np.nan, "source_table": "addendum_A13/screen_and_defer.csv"}
           for r in D4.itertuples() for m in ("sens", "spec")]
    M = pd.DataFrame(mf)
    M["cohort"] = "Pediatric-RR"; M["script_commit"] = C.git_info()["commit"]; M["addendum_sha256"] = sha
    M["figure_or_table_target"] = "clinical framing (supplement)"
    C.write_new_csv(adir(a) / "results_manifest_addendum_A13.csv", M)
    print(f"[A13] done ({(time.time() - t0) / 60:.1f} min)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
