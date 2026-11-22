"""Addendum A9 analysis: linear training-group attribution on the strict inner folds (analysis_protocol_addendum_A9.yaml).

    python scripts/rerun_v2/rv2_addendum_a9.py            # after S36 (A9 proxy fits) and S15 (frozen inner fits)
    ... --out <dir> --models-root <dir> --n-boot N         (stand-ins only; the real outputs refuse every override)
Descriptive only: no p-values, nothing selected, retrained or evaluated on an outer-test child.
Writes to <out>/addendum_A9/ with the never-overwrite writer.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"   # CPU only

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import rv2_common as C            # noqa: E402
import rv2_stats as S             # noqa: E402
import rv2_train_salience as T    # noqa: E402  (fit_plan only: id sets, no file is read)
import rv2_train_a9 as A9         # noqa: E402  (groups, deterministic design)

ADDENDUM = HERE / "analysis_protocol_addendum_A9.yaml"
OUTCOMES = ("auroc", "ba", "neg_mae")
SEED = A9.SEED
CV_REPEATS, CV_FOLDS = 5, 10
RULE_RHO, TOL_SELF = 0.3, 1e-3
MANIFEST: list = []


def adir(a) -> Path:
    return Path(a.out) / "addendum_A9"


def record_protocol(a) -> str:
    d = adir(a); d.mkdir(parents=True, exist_ok=True)
    dst, sha = d / ADDENDUM.name, C.sha256_file(ADDENDUM)
    if dst.exists():
        if C.sha256_file(dst) != sha:
            C.stop("analysis_protocol_addendum_A9.yaml differs from the copy used for earlier A9 outputs")
    else:
        shutil.copyfile(ADDENDUM, dst)
    return sha


def read_preds(f: Path, ids) -> pd.DataFrame:
    if not f.is_file():
        C.stop(f"A9: missing predictions {f}")
    p = pd.read_csv(f, dtype={"subject_id": str}).sort_values("subject_id").reset_index(drop=True)
    if p["subject_id"].tolist() != list(ids):
        C.stop(f"A9: {f} does not hold exactly the inner-validation children")
    return p


def load_scope(mr: Path, k: int, j: int, plan: dict, d: dict) -> dict:
    scope = plan["scope"]; sd = mr / "a9" / scope
    ids = list(plan["pred"])
    des = pd.read_csv(sd / "design.csv")
    if des.shape[0] != A9.M_RUNS or np.abs(des[[g for g, _, _ in A9.GROUPS]].to_numpy() - d["Pi"]).max() > 1e-12:
        C.stop(f"A9 {scope}: design.csv differs from the deterministic design")
    Sc, R = [], []
    for run in range(A9.M_RUNS):
        rd = sd / f"run{run:02d}"
        done = json.loads((rd / "DONE.json").read_text(encoding="utf-8")) if (rd / "DONE.json").is_file() else None
        if done is None:
            C.stop(f"A9 {scope}: run{run:02d} has no DONE.json")
        if np.abs(np.asarray(done["mix"]) - d["Pi"][run]).max() > 1e-12:
            C.stop(f"A9 {scope}: run{run:02d} was trained on a different mix")
        p = read_preds(rd / "predictions.csv", ids)
        Sc.append(p["tachy_score"].to_numpy(float)); R.append(p["pred_rr_bpm"].to_numpy(float))
    base = read_preds(sd / "run00" / "predictions.csv", ids)
    nat = read_preds(sd / "natural_check" / "predictions.csv", ids)
    fz0 = read_preds(mr / "inner" / scope / "seed0" / "predictions.csv", ids)
    worst = max(float((nat["tachy_score"] - fz0["tachy_score"]).abs().max()),
                float((nat["pred_rr_bpm"] - fz0["pred_rr_bpm"]).abs().max()))
    y = base["gt_tachy"].to_numpy(int)
    fz_auc = [S.auroc(y, read_preds(mr / "inner" / scope / f"seed{s}" / "predictions.csv", ids)["tachy_score"].to_numpy(float))
              for s in range(6)]
    Sc, R = np.asarray(Sc), np.asarray(R)
    pos = y == 1
    sp, sn = Sc[:, pos][:, :, None], Sc[:, ~pos][:, None, :]
    cmp = (sp > sn).astype(float) + 0.5 * (sp == sn)
    return {"scope": scope, "k": k, "j": j, "ids": ids, "y": y, "pos": pos, "thr": base["threshold_bpm"].to_numpy(float),
            "gt": base["gt_rr_bpm"].to_numpy(float), "S": Sc, "R": R, "cmp": cmp, "worst": worst,
            "frozen_seed_auc_sd": float(np.std(fz_auc, ddof=1)), "frozen_seed_auc_mean": float(np.mean(fz_auc)),
            "p": d["p"], "Pi": d["Pi"], "cond": d["cond"]}


def outcomes(sc: dict, w: np.ndarray) -> np.ndarray:
    """(M runs, 3): weighted AUROC, WHO-rule balanced accuracy, -MAE on the scope's inner-validation children."""
    pos = sc["pos"]; wp, wn = w[pos], w[~pos]
    auc = np.einsum("rpq,p,q->r", sc["cmp"], wp, wn) / (wp.sum() * wn.sum())
    dec = sc["R"] >= sc["thr"][None, :]
    sens = (dec[:, pos] * wp).sum(1) / wp.sum(); spec = ((~dec[:, ~pos]) * wn).sum(1) / wn.sum()
    mae = (np.abs(sc["R"] - sc["gt"][None, :]) * w).sum(1) / w.sum()
    return np.stack([auc, (sens + spec) / 2, -mae], 1)


def drop_matrix(p: np.ndarray) -> np.ndarray:
    """Row g = p - p^(-g), with p^(-g) the natural mix without group g, renormalised."""
    D = []
    for g in range(len(p)):
        q = p / (1 - p[g]); q[g] = 0.0
        D.append(p - q)
    return np.asarray(D)


def attribute(Pi, Y, D):
    B = np.linalg.lstsq(Pi, Y, rcond=None)[0]           # (groups, outcomes); rows of Pi sum to 1, so no intercept
    return B - B.mean(0, keepdims=True), D @ B           # centred coefficients, contributions


def model_free(Pi, Y):
    out = np.full((Pi.shape[1], Y.shape[1]), np.nan)
    for g in range(Pi.shape[1]):
        inc, exc = Pi[:, g] > 0, Pi[:, g] == 0
        if inc.any() and exc.any():
            out[g] = Y[inc].mean(0) - Y[exc].mean(0)
    return out


def cv_fit(Pi, Y, rng):
    """5 x 10-fold CV over runs, antithetic pairs kept together: mean Spearman rho and R^2 of held-out predictions."""
    npairs = len(Pi) // 2
    rho, r2 = np.zeros((CV_REPEATS, Y.shape[1])), np.zeros((CV_REPEATS, Y.shape[1]))
    for r in range(CV_REPEATS):
        order = rng.permutation(npairs)
        pred = np.zeros_like(Y)
        for fold in np.array_split(order, CV_FOLDS):
            te = np.ravel(np.column_stack([2 * fold, 2 * fold + 1]))
            tr = np.setdiff1d(np.arange(len(Pi)), te)
            pred[te] = Pi[te] @ np.linalg.lstsq(Pi[tr], Y[tr], rcond=None)[0]
        for o in range(Y.shape[1]):
            yo = Y[:, o]
            rho[r, o] = spearmanr(pred[:, o], yo).correlation if np.std(yo) > 0 else np.nan
            r2[r, o] = 1 - ((yo - pred[:, o]) ** 2).sum() / ((yo - yo.mean()) ** 2).sum() if np.std(yo) > 0 else np.nan
    return rho.mean(0), r2.mean(0)


def run(a, cohort):
    outer = C.load_outer_folds(cohort); inner = C.load_inner_folds()
    gidx = A9.group_index(cohort)
    G = [g for g, _, _ in A9.GROUPS]; d_ = len(G)
    mr = Path(a.models_root)
    scopes = []
    for k in range(C.N_FOLDS):
        for j in range(C.N_INNER):
            plan = T.fit_plan("inner", k, j, cohort, outer, inner)
            scopes.append(load_scope(mr, k, j, plan, A9.scope_design(plan, gidx, k, j)))
    worst = max(sc["worst"] for sc in scopes)
    if worst > TOL_SELF:
        C.stop(f"A9: the natural-mix check differs from the frozen inner fits by {worst:.3g} (> {TOL_SELF}): implementation drift")
    for sc in scopes:                                    # weighted AUROC at unit weights = the frozen AUROC arithmetic
        one = outcomes(sc, np.ones(len(sc["ids"])))
        ref = np.array([S.auroc(sc["y"], s) for s in sc["S"]])
        if np.abs(one[:, 0] - ref).max() > 1e-12:
            C.stop("A9: weighted AUROC disagrees with rv2_stats.auroc at unit weights")
        sc["Y"] = one; sc["D"] = drop_matrix(sc["p"])
    # ---- point estimates, fit quality ----
    cv_rng = np.random.default_rng(SEED)
    prox, per, fit = [], [], []
    for sc in scopes:
        Bc, Cg = attribute(sc["Pi"], sc["Y"], sc["D"]); mf = model_free(sc["Pi"], sc["Y"])
        rho, r2 = cv_fit(sc["Pi"], sc["Y"], cv_rng)
        sc.update(Bc=Bc, Cg=Cg, MF=mf)
        for r in range(A9.M_RUNS):
            prox.append({"scope": sc["scope"], "outer_fold": sc["k"], "inner_fold": sc["j"], "run": f"run{r:02d}",
                         **{g: sc["Pi"][r, i] for i, g in enumerate(G)}, "auroc": sc["Y"][r, 0], "ba": sc["Y"][r, 1],
                         "mae": -sc["Y"][r, 2]})
        for o, on in enumerate(OUTCOMES):
            fit.append({"scope": sc["scope"], "outcome": on, "cv_spearman": rho[o], "cv_r2": r2[o],
                        "sd_over_runs": float(np.std(sc["Y"][:, o], ddof=1)),
                        "frozen_seed_sd": sc["frozen_seed_auc_sd"] if on == "auroc" else np.nan,
                        "natural_check_max_abs_diff": sc["worst"], "design_condition_number": sc["cond"]})
            for i, g in enumerate(G):
                per.append({"scope": sc["scope"], "outer_fold": sc["k"], "outcome": on, "group": g,
                            "coef_centred": Bc[i, o], "contribution": Cg[i, o], "model_free": mf[i, o]})
    fitdf, perdf = pd.DataFrame(fit), pd.DataFrame(per)
    stack = lambda key: np.mean([sc[key] for sc in scopes], 0)            # noqa: E731  equal-weight pooling
    point = {"coef_centred": stack("Bc"), "contribution": stack("Cg"), "model_free": np.nanmean([sc["MF"] for sc in scopes], 0)}
    # ---- bootstrap: children (cluster weights on every evaluation set) x antithetic pairs within scope ----
    rng = np.random.default_rng(SEED)
    all_ids = cohort["subject_id"].tolist(); pos_of = {s: i for i, s in enumerate(all_ids)}
    for sc in scopes:
        sc["sidx"] = np.array([pos_of[s] for s in sc["ids"]])
    nb, npairs = int(a.n_boot), A9.M_RUNS // 2
    boot = {kk: np.empty((nb, d_, len(OUTCOMES))) for kk in point}
    redraw = {"class_missing": 0, "rank_deficient": 0, "model_free_undefined": 0}
    b = 0
    while b < nb:
        cnt = np.bincount(rng.integers(0, len(all_ids), len(all_ids)), minlength=len(all_ids))
        acc = {kk: np.zeros((d_, len(OUTCOMES))) for kk in point}
        ok = True
        for sc in scopes:
            w = cnt[sc["sidx"]].astype(float)
            if w[sc["pos"]].sum() == 0 or w[~sc["pos"]].sum() == 0:
                redraw["class_missing"] += 1; ok = False; break
            pr = rng.integers(0, npairs, npairs)
            rows = np.ravel(np.column_stack([2 * pr, 2 * pr + 1]))
            P_ = sc["Pi"][rows]
            if np.linalg.matrix_rank(P_) < d_:
                redraw["rank_deficient"] += 1; ok = False; break
            Y = outcomes(sc, w)[rows]
            Bc, Cg = attribute(P_, Y, sc["D"]); mf = model_free(P_, Y)
            if np.isnan(mf).any():
                redraw["model_free_undefined"] += 1; ok = False; break
            acc["coef_centred"] += Bc; acc["contribution"] += Cg; acc["model_free"] += mf
        if not ok:
            continue
        for kk in point:
            boot[kk][b] = acc[kk] / len(scopes)
        b += 1
    # ---- pooled table, reading rule ----
    pooled_fit = fitdf.groupby("outcome")[["cv_spearman", "cv_r2", "sd_over_runs"]].mean()
    rule = {}
    for on in OUTCOMES:
        rho, r2 = float(pooled_fit.at[on, "cv_spearman"]), float(pooled_fit.at[on, "cv_r2"])
        rule[on] = {"pooled_cv_spearman": rho, "pooled_cv_r2": r2, "mix_predicts_outcome": bool(rho >= RULE_RHO and r2 > 0)}
    n_cohort = np.bincount(gidx.to_numpy(), minlength=d_)
    rows = []
    for o, on in enumerate(OUTCOMES):
        for i, g in enumerate(G):
            r = {"outcome": on, "group": g, "label": A9.GROUP_LABELS[g], "n_cohort": int(n_cohort[i])}
            for kk in point:
                lo, hi = np.percentile(boot[kk][:, i, o], [2.5, 97.5])
                r[kk], r[f"{kk}_ci_low"], r[f"{kk}_ci_high"] = float(point[kk][i, o]), float(lo), float(hi)
            for k in range(C.N_FOLDS):
                r[f"contribution_outer{k}"] = float(perdf[(perdf.outcome == on) & (perdf.group == g) & (perdf.outer_fold == k)]
                                                    ["contribution"].mean())
            if not rule[on]["mix_predicts_outcome"]:
                r["statement"] = "not interpreted: the training mix does not predict this outcome beyond noise"
            elif r["contribution_ci_low"] > 0:
                r["statement"] = "including this group raised the inner-fold outcome"
            elif r["contribution_ci_high"] < 0:
                r["statement"] = "including this group lowered the inner-fold outcome"
            else:
                r["statement"] = "no attributable effect"
            rows.append(r)
    pooled = pd.DataFrame(rows)
    summ = {"rule": rule, "rule_text": f"interpreted only if pooled CV Spearman rho >= {RULE_RHO} and pooled CV R^2 > 0",
            "n_boot": nb, "bootstrap_redraws": redraw, "natural_check_max_abs_diff": worst,
            "n_scopes": len(scopes), "m_runs": A9.M_RUNS, "groups": {g: A9.GROUP_LABELS[g] for g in G},
            "frozen_inner_seed_auc_sd_mean": float(np.mean([sc["frozen_seed_auc_sd"] for sc in scopes])),
            "design_condition_numbers": [sc["cond"] for sc in scopes], "outcome_note": "neg_mae = -MAE: contributions are MAE reductions (breaths/min)",
            "finished_utc": C.now_utc()}
    o_dir = adir(a)
    C.write_new_csv(o_dir / "proxy_outcomes.csv", pd.DataFrame(prox))
    C.write_new_csv(o_dir / "attribution_per_scope.csv", perdf)
    C.write_new_csv(o_dir / "surrogate_fit.csv", fitdf)
    C.write_new_csv(o_dir / "attribution_pooled.csv", pooled)
    C.write_new_json(o_dir / "summary.json", summ)
    for r in rows:
        MANIFEST.append({"claim_id": f"A9.{r['outcome']}.{r['group']}", "analysis": "addendum A9 training-group attribution (inner folds)",
                         "method": "LinMix vertex design + linear surrogate; contribution = f(natural mix) - f(mix without the group)",
                         "metric": f"contribution_{r['outcome']}", "value": r["contribution"], "ci_low": r["contribution_ci_low"],
                         "ci_high": r["contribution_ci_high"], "n": r["n_cohort"], "age_band": r["label"], "p_value": np.nan,
                         "source_table": "addendum_A9/attribution_pooled.csv", "statement": r["statement"]})
    for on in OUTCOMES:
        MANIFEST.append({"claim_id": f"A9.fit.{on}", "analysis": "addendum A9 surrogate fit quality", "method": "5 x 10-fold CV over runs",
                         "metric": "pooled_cv_spearman", "value": rule[on]["pooled_cv_spearman"], "ci_low": np.nan, "ci_high": np.nan,
                         "n": len(scopes), "age_band": "pooled", "p_value": np.nan, "source_table": "addendum_A9/surrogate_fit.csv",
                         "statement": "mix predicts outcome" if rule[on]["mix_predicts_outcome"] else "mix does not predict outcome"})
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(pooled[["outcome", "group", "label", "contribution", "contribution_ci_low", "contribution_ci_high", "statement"]]
              .to_string(index=False))
    print(json.dumps({"rule": rule, "redraws": redraw, "natural_check_max_abs_diff": worst}, indent=1))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(C.OUT))
    ap.add_argument("--models-root", default=str(C.OUT / "models"))
    ap.add_argument("--n-boot", type=int, default=S.N_BOOT)
    a = ap.parse_args()
    real = Path(a.out).resolve() == C.OUT.resolve()
    if real and (a.n_boot != S.N_BOOT or Path(a.models_root).resolve() != (C.OUT / "models").resolve()):
        C.stop("real outputs refuse every override")
    sha = record_protocol(a)
    run(a, C.load_cohort())
    mf = pd.DataFrame(MANIFEST); mf["script_commit"] = C.git_info()["commit"]; mf["addendum_sha256"] = sha
    mf["figure_or_table_target"] = ""
    C.write_new_csv(adir(a) / "results_manifest_addendum_A9.csv", mf)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
