"""Addendum A10 analysis: leave-one-group-out contributions at the natural mix (analysis_protocol_addendum_A10.yaml).

    python scripts/rerun_v2/rv2_addendum_a10.py power      # BEFORE the freeze: planning noise and power from the six
                                                           # frozen natural-mix inner fits (S15); fixes K_SEEDS by rule
    python scripts/rerun_v2/rv2_addendum_a10.py analyze    # after S38 (A10 fits): contributions, intervals, tests
    ... --out <dir> --models-root <dir> --n-boot N         (stand-ins only; the real outputs refuse every override)
Inner folds only: no outer-test child is used to train, evaluate or choose anything; nothing is selected or retrained
from A10. Writes to <out>/addendum_A10/ with the never-overwrite writer.

Statistic (per group g and outcome): Delta_g = mean over the 5 outer folds of the mean over seeds s of
M(natural, s) - M(without g, s), where M is computed on the pooled out-of-fold predictions of the outer fold's four
inner scopes (each outer-training child exactly once, ~265 children). Positive = including group g at its natural
share raises the outcome (for neg_mae: lowers the rate error).
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import shutil
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"   # CPU only

import numpy as np
import pandas as pd
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import rv2_common as C            # noqa: E402
import rv2_stats as S             # noqa: E402
import rv2_train_salience as T    # noqa: E402  (fit_plan only: id sets)
import rv2_train_a9 as A9         # noqa: E402  (frozen groups)
import rv2_train_a10 as TR        # noqa: E402  (conditions, mixes, K_SEEDS)

ADDENDUM = HERE / "analysis_protocol_addendum_A10.yaml"
OUTCOMES = ("auroc", "ba", "neg_mae")
MARGIN = {"auroc": 0.01, "ba": 0.02, "neg_mae": 0.25}      # equivalence margins (set before any planning number)
VERB = {"auroc": ("raised AUROC", "lowered AUROC"), "ba": ("raised balanced accuracy", "lowered balanced accuracy"),
        "neg_mae": ("reduced the rate error", "increased the rate error")}
SEED = TR.SEED
TOL_SELF = 1e-3
Z_MDE = float(norm.ppf(0.975) + norm.ppf(0.80))           # 2.8016, as A2
# planning (power stage)
K_CANDIDATES = (6, 9, 12)
K_CONTEXT = (3, 18)
POWER_TARGET = 0.80
B_PLAN = 2000
N_MC = 20_000
PLANT_DELTAS = (0.005, 0.01, 0.015, 0.02)
FROZEN_SEEDS = tuple(range(6))
CHUNK = 250
MANIFEST: list = []


def adir(a) -> Path:
    return Path(a.out) / "addendum_A10"


def record_protocol(a) -> str:
    d = adir(a); d.mkdir(parents=True, exist_ok=True)
    dst, sha = d / ADDENDUM.name, C.sha256_file(ADDENDUM)
    if dst.exists():
        if C.sha256_file(dst) != sha:
            C.stop("analysis_protocol_addendum_A10.yaml differs from the copy used for earlier A10 outputs")
    else:
        shutil.copyfile(ADDENDUM, dst)
    return sha


def read_preds(f: Path, ids) -> pd.DataFrame:
    if not f.is_file():
        C.stop(f"A10: missing predictions {f}")
    p = pd.read_csv(f, dtype={"subject_id": str}).sort_values("subject_id").reset_index(drop=True)
    if p["subject_id"].tolist() != list(ids):
        C.stop(f"A10: {f} does not hold exactly the inner-validation children")
    return p


def outer_layout(cohort, outer, inner, gidx):
    """Per outer fold: the four inner scopes' plans and the pooled out-of-fold child order (scopes in order j)."""
    lay = []
    for k in range(C.N_FOLDS):
        plans = [T.fit_plan("inner", k, j, cohort, outer, inner) for j in range(C.N_INNER)]
        ids = [s for pl in plans for s in pl["pred"]]
        if len(set(ids)) != len(ids) or set(ids) != set(outer[k]["outer_train"]):
            C.stop(f"A10 outer{k}: the inner-validation sets do not partition the outer-training population")
        lay.append({"k": k, "plans": plans, "ids": ids, "g": gidx.loc[ids].to_numpy()})
    return lay


def fold_arrays(lay_k, cohort, S_, R_):
    coh = cohort.set_index("subject_id").loc[lay_k["ids"]]
    return {"y": coh["gt_tachy"].to_numpy(int), "thr": coh["threshold_bpm"].to_numpy(float),
            "gt": coh["gt_rr_bpm"].to_numpy(float), "S": S_, "R": R_, "g": lay_k["g"], "ids": lay_k["ids"]}


def metrics(d, S_, R_, W):
    """S_, R_: (m, n) arms; W: (b, n) child weights -> (m, b, 3) weighted AUROC, WHO-rule balanced accuracy, -MAE."""
    pos = d["y"] == 1
    sp, sn = S_[:, pos][:, :, None], S_[:, ~pos][:, None, :]
    cmp = (sp > sn).astype(float) + 0.5 * (sp == sn)
    Wp, Wn = W[:, pos], W[:, ~pos]
    with np.errstate(invalid="ignore", divide="ignore"):
        auc = np.einsum("mpb,bp->mb", np.einsum("mpq,bq->mpb", cmp, Wn), Wp) / (Wp.sum(1) * Wn.sum(1))[None, :]
        dec = (R_ >= d["thr"][None, :]).astype(float)
        sens = (dec[:, pos] @ Wp.T) / Wp.sum(1)[None, :]
        spec = ((1.0 - dec[:, ~pos]) @ Wn.T) / Wn.sum(1)[None, :]
        mae = (np.abs(R_ - d["gt"][None, :]) @ W.T) / W.sum(1)[None, :]
    return np.stack([auc, (sens + spec) / 2, -mae], 2)


def child_counts(rng, n_children: int, b: int) -> np.ndarray:
    draws = rng.integers(0, n_children, size=(b, n_children))
    return np.stack([np.bincount(r, minlength=n_children) for r in draws]).astype(float)


def check_unit_auroc(d, S_):
    one = metrics(d, S_, np.zeros_like(S_), np.ones((1, S_.shape[1])))[:, 0, 0]
    ref = np.array([S.auroc(d["y"], s) for s in S_])
    if np.abs(one - ref).max() > 1e-12:
        C.stop("A10: weighted AUROC disagrees with rv2_stats.auroc at unit weights")


# --------------------------------------------------------------------------------------------- #
# power stage (pre-registration planning)
# --------------------------------------------------------------------------------------------- #
def bh_power(shift: float, g: int, rng) -> float:
    """P(BH at q = 0.05 over 7 two-sided tests rejects test g with the right sign), test g shifted, six null."""
    if not np.isfinite(shift):
        return float("nan")
    Z = rng.standard_normal((N_MC, 7)); Z[:, g] += shift
    p = 2 * norm.sf(np.abs(Z))
    srt = np.sort(p, 1); ok = srt <= 0.05 * np.arange(1, 8) / 7
    kmax = np.where(ok.any(1), 7 - np.argmax(ok[:, ::-1], 1), 0)
    cut = np.where(kmax > 0, srt[np.arange(N_MC), np.maximum(kmax - 1, 0)], -1.0)
    return float(np.mean((p[:, g] <= cut) & (Z[:, g] > 0)))


def stage_power(a, cohort):
    outer = C.load_outer_folds(cohort); inner = C.load_inner_folds(); gidx = A9.group_index(cohort)
    lay = outer_layout(cohort, outer, inner, gidx)
    mr = Path(a.models_root); shas, folds = [], []
    for L in lay:
        Ss, Rs = [], []
        for s in FROZEN_SEEDS:
            fr = []
            for pl in L["plans"]:
                f = mr / "inner" / pl["scope"] / f"seed{s}" / "predictions.csv"
                fr.append(read_preds(f, pl["pred"])); shas.append(C.sha256_file(f))
            a_ = pd.concat(fr, ignore_index=True)
            Ss.append(a_["tachy_score"].to_numpy(float)); Rs.append(a_["pred_rr_bpm"].to_numpy(float))
        d = fold_arrays(L, cohort, np.asarray(Ss), np.asarray(Rs)); check_unit_auroc(d, d["S"]); folds.append(d)
    all_ids = cohort["subject_id"].tolist(); pos_of = {s: i for i, s in enumerate(all_ids)}
    for d in folds:
        d["sidx"] = np.array([pos_of[s] for s in d["ids"]])
    # seed part: per-fold variance over the six frozen seeds of the pooled out-of-fold metric
    M = np.stack([metrics(d, d["S"], d["R"], np.ones((1, len(d["ids"]))))[:, 0, :] for d in folds])   # (5, 6, 3)
    v_seed1 = 2 * M.var(1, ddof=1).mean(0) / C.N_FOLDS
    # child part: children resampled (multiplicities on every fold), one seed per arm, averaged over the 15 seed pairs
    rng = np.random.default_rng(SEED)
    cnt = child_counts(rng, len(all_ids), B_PLAN)
    Mb = np.stack([metrics(d, d["S"], d["R"], cnt[:, d["sidx"]]) for d in folds])                     # (5, 6, B, 3)
    pairs = list(itertools.combinations(FROZEN_SEEDS, 2))
    v_child1 = np.mean([(Mb[:, x] - Mb[:, y]).mean(0).var(0, ddof=1) for x, y in pairs], 0)
    # planted group-concentrated AUROC loss: group-g scores of the six-seed mean shrunk toward the fold mean
    ens = [d["S"].mean(0) for d in folds]

    def plant(lam, g):
        out = []
        for d, e in zip(folds, ens):
            e2 = e.copy(); m = d["g"] == g; e2[m] = (1 - lam) * e[m] + lam * e.mean(); out.append(e2)
        return out

    def loss(lam, g):
        return float(np.mean([S.auroc(d["y"], e) - S.auroc(d["y"], e2) for d, e, e2 in zip(folds, ens, plant(lam, g))]))

    prow = []
    for gi, gname in enumerate(TR.GROUPS):
        n_pos = int(cohort.loc[(gidx.loc[cohort["subject_id"]].to_numpy() == gi), "gt_tachy"].sum())
        ceiling = loss(1.0, gi)
        for delta in PLANT_DELTAS:
            r = {"group": gname, "label": A9.GROUP_LABELS[gname], "tachypneic_in_cohort": n_pos, "delta_auroc": delta,
                 "max_plantable_loss": ceiling, "feasible": bool(ceiling >= delta), "lambda": np.nan, "sd_systematic": np.nan}
            if r["feasible"]:
                lo, hi = 0.0, 1.0
                for _ in range(40):
                    lam = (lo + hi) / 2
                    lo, hi = (lam, hi) if loss(lam, gi) < delta else (lo, lam)
                bd = np.mean([metrics(d, np.stack([e, e2]), np.stack([d["R"][0], d["R"][0]]), cnt[:, d["sidx"]])[:, :, 0]
                              for d, e, e2 in zip(folds, ens, plant(lam, gi))], 0)
                r["lambda"], r["sd_systematic"] = lam, float(np.std(bd[0] - bd[1], ddof=1))
            prow.append(r)
    planted = pd.DataFrame(prow)
    mc = np.random.default_rng([SEED, 1])
    rows = []
    for K in sorted(K_CANDIDATES + K_CONTEXT):
        for o, on in enumerate(OUTCOMES):
            se0 = float(np.sqrt((v_seed1[o] + v_child1[o]) / K))
            r = {"k_seeds": K, "candidate": K in K_CANDIDATES, "outcome": on, "margin": MARGIN[on], "se_null": se0,
                 "mde80_single_test": Z_MDE * se0,
                 "tost_power_at_zero": float(max(0.0, 2 * norm.cdf(MARGIN[on] / se0 - norm.ppf(0.95)) - 1))}
            for gi, gname in enumerate(TR.GROUPS):
                vs = 0.0
                if on == "auroc":
                    q = planted[(planted.group == gname) & np.isclose(planted.delta_auroc, MARGIN[on])]
                    vs = float(q["sd_systematic"].iloc[0]) ** 2 if bool(q["feasible"].iloc[0]) else np.nan
                r[f"bh_power_{gname}"] = bh_power(MARGIN[on] / np.sqrt(se0 ** 2 + vs), gi, mc)
            rows.append(r)
    pw = pd.DataFrame(rows)
    ok = {K: bool((pw[(pw.k_seeds == K)]["tost_power_at_zero"] >= POWER_TARGET).all()) for K in K_CANDIDATES}
    chosen = next((K for K in K_CANDIDATES if ok[K]), max(K_CANDIDATES))
    o_dir = adir(a); o_dir.mkdir(parents=True, exist_ok=True)
    C.write_new_csv(o_dir / "power_simulation.csv", pw)
    C.write_new_csv(o_dir / "power_planted_auroc.csv", planted)
    summ = {"stage": "power (pre-registration planning; reads only the frozen natural-mix inner fits of S15)",
            "rule": f"K_SEEDS = the smallest of {list(K_CANDIDATES)} whose TOST power at a true contribution of 0 is >= "
                    f"{POWER_TARGET} for all three outcomes at the margins {MARGIN}; {max(K_CANDIDATES)} if none",
            "rule_met": {str(K): v for K, v in ok.items()}, "k_seeds_chosen": chosen,
            "k_seeds_in_trainer": TR.K_SEEDS, "margins": MARGIN,
            "var_components_one_seed_per_arm": {on: {"seed": float(v_seed1[o]), "child": float(v_child1[o])}
                                               for o, on in enumerate(OUTCOMES)},
            "per_fold_seed_sd_pooled_oof": {on: [float(x) for x in np.sqrt(M.var(1, ddof=1))[:, o]] for o, on in enumerate(OUTCOMES)},
            "assumptions": ["arms of independent seeds (no credit for the common random numbers of A10): conservative",
                            "variance of the seed-averaged contrast scales as 1/K under the null",
                            "outer folds independent in the seed part",
                            "AUROC BH power adds the child-sampling variance of a planted group-concentrated loss; "
                            "BA and MAE powers use the null SE only"],
            "n_child_draws": B_PLAN, "n_monte_carlo": N_MC, "seed": SEED,
            "inputs_sha256_of_sorted_file_hashes": hashlib.sha256("".join(sorted(shas)).encode()).hexdigest(),
            "n_input_files": len(shas), "protocol_sha256_at_run": C.sha256_file(ADDENDUM) if ADDENDUM.exists() else None,
            "script_sha256": C.sha256_file(Path(__file__)), "git": C.git_info(), "finished_utc": C.now_utc()}
    C.write_new_json(o_dir / "power_simulation.json", summ)
    with pd.option_context("display.width", 220, "display.max_columns", 20, "display.float_format", "{:.4f}".format):
        print(pw.to_string(index=False)); print(planted.to_string(index=False))
    print(f"rule met: {ok}; K_SEEDS chosen = {chosen} (trainer constant {TR.K_SEEDS})")


# --------------------------------------------------------------------------------------------- #
# analyze stage
# --------------------------------------------------------------------------------------------- #
def load_fold(mr: Path, L: dict, cohort, gidx, K: int):
    Sx = np.empty((len(TR.CONDITIONS), K, len(L["ids"]))); Rx = np.empty_like(Sx); worst = 0.0
    for j, pl in enumerate(L["plans"]):
        d = TR.scope_prior(pl, gidx)
        off = sum(len(q["pred"]) for q in L["plans"][:j]); sl = slice(off, off + len(pl["pred"]))
        for ci, cond in enumerate(TR.CONDITIONS):
            want = TR.condition_mix(d["p"], ci)
            for s in range(K):
                fd = mr / "a10" / pl["scope"] / cond / f"seed{s}"
                done = json.loads((fd / "DONE.json").read_text(encoding="utf-8")) if (fd / "DONE.json").is_file() else None
                if done is None:
                    C.stop(f"A10 {pl['scope']} {cond} seed{s}: no DONE.json")
                if int(done["seed"]) != s or np.abs(np.asarray(done["mix"]) - want).max() > 1e-12:
                    C.stop(f"A10 {pl['scope']} {cond} seed{s}: trained with a different seed or mix")
                p = read_preds(fd / "predictions.csv", pl["pred"])
                Sx[ci, s, sl] = p["tachy_score"].to_numpy(float); Rx[ci, s, sl] = p["pred_rr_bpm"].to_numpy(float)
                if ci == 0 and s in FROZEN_SEEDS:
                    fz = read_preds(mr / "inner" / pl["scope"] / f"seed{s}" / "predictions.csv", pl["pred"])
                    worst = max(worst, float((p["tachy_score"] - fz["tachy_score"]).abs().max()),
                                float((p["pred_rr_bpm"] - fz["pred_rr_bpm"]).abs().max()))
    return Sx, Rx, worst


def stage_analyze(a, cohort):
    sha = record_protocol(a)
    pj = adir(a) / "power_simulation.json"
    if not pj.is_file():
        C.stop("A10: power_simulation.json (the pre-registered planning record) is missing")
    plan_rec = json.loads(pj.read_text(encoding="utf-8"))
    K = int(TR.K_SEEDS)
    if int(plan_rec["k_seeds_chosen"]) != K:
        C.stop(f"A10: the trainer ran K_SEEDS = {K}, but the pre-registered power rule chose {plan_rec['k_seeds_chosen']}")
    outer = C.load_outer_folds(cohort); inner = C.load_inner_folds(); gidx = A9.group_index(cohort)
    lay = outer_layout(cohort, outer, inner, gidx)
    mr = Path(a.models_root); folds, worst = [], 0.0
    for L in lay:
        Sx, Rx, w = load_fold(mr, L, cohort, gidx, K); worst = max(worst, w)
        d = fold_arrays(L, cohort, Sx, Rx); check_unit_auroc(d, Sx.reshape(-1, Sx.shape[-1])); folds.append(d)
    if worst > TOL_SELF:
        C.stop(f"A10: natural-mix fits differ from the frozen inner fits by {worst:.3g} (> {TOL_SELF}): implementation drift")
    nC, nG, nO = len(TR.CONDITIONS), len(TR.GROUPS), len(OUTCOMES)
    all_ids = cohort["subject_id"].tolist(); pos_of = {s: i for i, s in enumerate(all_ids)}
    for d in folds:
        d["sidx"] = np.array([pos_of[s] for s in d["ids"]])
    # ---- point estimates ----
    Mu = [metrics(d, d["S"].reshape(nC * K, -1), d["R"].reshape(nC * K, -1), np.ones((1, len(d["ids"]))))[:, 0, :]
          .reshape(nC, K, nO) for d in folds]                                                              # 5 x (8, K, 3)
    out_rows = [{"outer_fold": k, "condition": TR.CONDITIONS[c], "seed": s, "auroc": Mu[k][c, s, 0], "ba": Mu[k][c, s, 1],
                 "mae": -Mu[k][c, s, 2], "n_children": len(folds[k]["ids"]), "n_tachypneic": int(folds[k]["y"].sum())}
                for k in range(len(folds)) for c in range(nC) for s in range(K)]
    dk = np.stack([(m[0][None] - m[1:]).mean(1) for m in Mu])                                              # (5, 7, 3)
    point = dk.mean(0)
    # ---- two-level bootstrap: children (multiplicities on every fold), then seeds within each outer fold ----
    rng = np.random.default_rng(SEED)
    nb = int(a.n_boot); boot = np.empty((nb, nG, nO)); n_nan = 0
    for lo in range(0, nb, CHUNK):
        b = min(CHUNK, nb - lo)
        cnt = child_counts(rng, len(all_ids), b)
        sdraw = rng.integers(0, K, size=(b, len(folds), K))
        acc = np.zeros((b, nG, nO))
        for k, d in enumerate(folds):
            ms = np.stack([np.bincount(r, minlength=K) for r in sdraw[:, k]]).astype(float)                 # (b, K)
            Mb = metrics(d, d["S"].reshape(nC * K, -1), d["R"].reshape(nC * K, -1), cnt[:, d["sidx"]]).reshape(nC, K, b, nO)
            Mbar = np.einsum("bs,csbo->cbo", ms, Mb) / K                                                    # (8, b, 3)
            acc += np.transpose(Mbar[0][None] - Mbar[1:], (1, 0, 2))
        boot[lo:lo + b] = acc / len(folds)
    n_nan = int(np.isnan(boot).any((1, 2)).sum())
    # ---- table, tests, statements ----
    a9 = pd.read_csv(Path(a.out) / "addendum_A9" / "attribution_pooled.csv") if (Path(a.out) / "addendum_A9" / "attribution_pooled.csv").is_file() else None
    n_cohort = np.bincount(gidx.to_numpy(), minlength=nG)
    rows = []
    for o, on in enumerate(OUTCOMES):
        for gi, g in enumerate(TR.GROUPS):
            x = boot[:, gi, o]; x = x[np.isfinite(x)]
            lo95, hi95 = np.percentile(x, [2.5, 97.5]); lo90, hi90 = np.percentile(x, [5, 95])
            p = min(1.0, 2 * min((np.sum(x <= 0) + 1) / (len(x) + 1), (np.sum(x >= 0) + 1) / (len(x) + 1)))
            se = float(np.std(x, ddof=1))
            r = {"outcome": on, "group": g, "label": A9.GROUP_LABELS[g], "n_cohort": int(n_cohort[gi]),
                 "tachypneic_in_cohort": int(cohort.loc[gidx.loc[cohort["subject_id"]].to_numpy() == gi, "gt_tachy"].sum()),
                 "contribution": float(point[gi, o]), "ci95_low": float(lo95), "ci95_high": float(hi95),
                 "ci90_low": float(lo90), "ci90_high": float(hi90), "se_boot": se, "p_value": float(p),
                 "mde80": Z_MDE * se, "margin": MARGIN[on],
                 **{f"contribution_outer{k}": float(dk[k, gi, o]) for k in range(len(folds))}}
            if a9 is not None:
                q = a9[(a9.outcome == on) & (a9.group == g)]
                if len(q) == 1:
                    r.update(a9_surrogate_contribution=float(q.contribution.iloc[0]),
                             a9_ci_low=float(q.contribution_ci_low.iloc[0]), a9_ci_high=float(q.contribution_ci_high.iloc[0]))
            rows.append(r)
    tab = pd.DataFrame(rows)
    tab["q_value"] = np.nan
    for on in OUTCOMES:
        m = tab.outcome == on
        tab.loc[m, "q_value"] = S.bh(tab.loc[m, "p_value"].to_numpy())
    st = []
    for r in tab.itertuples():
        neg = (r.ci90_low > -r.margin) and (r.ci90_high < r.margin)
        if r.q_value < 0.05:
            st.append(f"including this group {VERB[r.outcome][0 if r.contribution > 0 else 1]} on the inner folds"
                      + (f" (by less than {r.margin:g}: negligible)" if neg else ""))
        elif neg:
            st.append(f"negligible: contribution within +/-{r.margin:g}")
        else:
            st.append("inconclusive")
    tab["statement"] = st
    # ---- descriptive: own-group and other-groups children (point estimates; folds where the subset has both classes) ----
    desc = []
    for gi, g in enumerate(TR.GROUPS):
        for part in ("own_group", "other_groups"):
            vals = {on: [] for on in OUTCOMES}
            for k, d in enumerate(folds):
                m = (d["g"] == gi) if part == "own_group" else (d["g"] != gi)
                if m.sum() == 0:
                    continue
                sub = {"y": d["y"][m], "thr": d["thr"][m], "gt": d["gt"][m]}
                arms = np.concatenate([d["S"][0], d["S"][gi + 1]])[:, m], np.concatenate([d["R"][0], d["R"][gi + 1]])[:, m]
                mm = metrics(sub, arms[0], arms[1], np.ones((1, int(m.sum()))))[:, 0, :]
                diff = mm[:K].mean(0) - mm[K:].mean(0)
                for o, on in enumerate(OUTCOMES):
                    if np.isfinite(diff[o]):
                        vals[on].append(diff[o])
            for on in OUTCOMES:
                desc.append({"group": g, "label": A9.GROUP_LABELS[g], "children": part, "outcome": on,
                             "contribution_mean_over_folds": float(np.mean(vals[on])) if vals[on] else np.nan,
                             "n_folds_defined": len(vals[on])})
    descdf = pd.DataFrame(desc)
    o_dir = adir(a)
    C.write_new_csv(o_dir / "logo_outcomes.csv", pd.DataFrame(out_rows))
    C.write_new_csv(o_dir / "contributions.csv", tab)
    C.write_new_csv(o_dir / "contributions_own_vs_other.csv", descdf)
    summ = {"k_seeds": K, "n_conditions": nC, "n_fits": len(folds) * C.N_INNER * nC * K, "n_boot": nb,
            "bootstrap_replicates_with_undefined_metric": n_nan, "natural_vs_frozen_max_abs_diff": worst,
            "margins": MARGIN, "groups": {g: A9.GROUP_LABELS[g] for g in TR.GROUPS},
            "statements_by_outcome": {on: tab[tab.outcome == on]["statement"].value_counts().to_dict() for on in OUTCOMES},
            "outcome_note": "neg_mae = -MAE: contributions are MAE reductions (breaths/min)",
            "power_record_sha256": C.sha256_file(pj), "finished_utc": C.now_utc()}
    C.write_new_json(o_dir / "summary.json", summ)
    for r in tab.itertuples():
        MANIFEST.append({"claim_id": f"A10.{r.outcome}.{r.group}", "analysis": "addendum A10 leave-one-group-out contribution (inner folds)",
                         "method": f"natural mix vs mix without the group, {K} paired seeds x 20 inner folds, pooled out-of-fold "
                                   "per outer fold; two-level bootstrap (children, seeds); BH per outcome; TOST at the margin",
                         "metric": f"contribution_{r.outcome}", "value": r.contribution, "ci_low": r.ci95_low, "ci_high": r.ci95_high,
                         "n": r.n_cohort, "age_band": r.label, "p_value": r.p_value, "q_value": r.q_value, "mde80": r.mde80,
                         "source_table": "addendum_A10/contributions.csv", "statement": r.statement})
    with pd.option_context("display.width", 220, "display.max_columns", 30, "display.float_format", "{:.4f}".format):
        print(tab[["outcome", "group", "label", "contribution", "ci95_low", "ci95_high", "ci90_low", "ci90_high", "p_value",
                   "q_value", "statement"]].to_string(index=False))
    print(json.dumps({"natural_vs_frozen_max_abs_diff": worst, "undefined_replicates": n_nan}, indent=1))
    return sha


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("power", "analyze"))
    ap.add_argument("--out", default=str(C.OUT))
    ap.add_argument("--models-root", default=str(C.OUT / "models"))
    ap.add_argument("--n-boot", type=int, default=S.N_BOOT)
    a = ap.parse_args()
    real = Path(a.out).resolve() == C.OUT.resolve()
    if real and (a.n_boot != S.N_BOOT or Path(a.models_root).resolve() != (C.OUT / "models").resolve()):
        C.stop("real outputs refuse every override")
    cohort = C.load_cohort()
    if a.stage == "power":
        stage_power(a, cohort)
        return 0
    sha = stage_analyze(a, cohort)
    mf = pd.DataFrame(MANIFEST); mf["script_commit"] = C.git_info()["commit"]; mf["addendum_sha256"] = sha
    mf["figure_or_table_target"] = ""
    C.write_new_csv(adir(a) / "results_manifest_addendum_A10.csv", mf)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
